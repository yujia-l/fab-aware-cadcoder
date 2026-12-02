"""Shared QLoRA trainer for B1 / M1 / M1' (SFT) and M2 (DPO), starting from B0 (released CAD-Coder).

Everything except the data file and --mode is fixed, so the models differ only in their data:
  base model   gudo7208/CAD-Coder (Qwen2.5-7B), 4-bit NF4, fp16 compute (T4 has no bf16)
  adapter      LoRA r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down
  batch        effective 16 sequences/pairs per step (per-device batch x grad accumulation)
  schedule     cosine, 3% warm-up, paged 8-bit AdamW, gradient checkpointing, seed 0
  prompt       the exact ChatML template run_inference.py uses at test time; loss on the response only
  SFT lr 2e-4; DPO lr 2e-5, beta 0.1, reference = B0 (the same model with the adapter switched off)

Data files (jsonl, one example per line):
  SFT  {"prompt": <user message>, "completion": <assistant response>}
       CAD-Coder's own {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]} also works.
  DPO  {"prompt": <user message>, "chosen": <response>, "rejected": <response>}
`prompt` is the raw user message (no template); the script adds the ChatML wrapper and <|im_end|>.
Other keys (e.g. "meta") are ignored.

  python qlora_train.py --mode sft --data m1_sft.jsonl --name M1 --max_steps 20     # timing run
  python qlora_train.py --mode dpo --data m2_dpo_pairs.jsonl --name M2 --max_steps 120

Run with plain `python` (not torchrun): on Kaggle T4 x2 the 4-bit model is split across both GPUs
(device_map="auto"), which is what lets DPO's chosen+rejected sequences fit.
Outputs in <out>/<name>/: the LoRA adapter (PEFT format, applied on top of B0), checkpoints,
train_log.jsonl, run_config.json (data hash, sizes, dropped examples, timing).
"""
import argparse
import hashlib
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)

# Same template as common.build_prompt / the official CAD-Coder inference script.
def build_prompt(user_content):
    return (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n")


END = "<|im_end|>"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sft", "dpo"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True, help="B1 | M1 | M1prime | M2")
    p.add_argument("--out", default="adapters")
    p.add_argument("--model", default="gudo7208/CAD-Coder")
    p.add_argument("--max_steps", type=int, default=-1, help="optimizer steps; -1 = use --epochs")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None, help="default: 2e-4 (sft), 2e-5 (dpo)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--effective_batch", type=int, default=16)
    p.add_argument("--per_device_batch", type=int, default=None, help="default: 1 (sft), 1 pair (dpo)")
    p.add_argument("--max_len", type=int, default=3072, help="prompt+response tokens; longer examples are dropped")
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="use only the first N examples (debugging)")
    p.add_argument("--no_4bit", action="store_true", help="CPU / debugging only")
    return p.parse_args()


# ----------------------------------------------------------------------------- data
def load_examples(path, mode):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for r in rows:
        if "messages" in r and "prompt" not in r:
            r = {"prompt": r["messages"][0]["content"], "completion": r["messages"][1]["content"]}
        keys = ("prompt", "completion") if mode == "sft" else ("prompt", "chosen", "rejected")
        missing = [k for k in keys if k not in r]
        if missing:
            raise ValueError(f"{path}: {mode} example is missing {missing}; keys are {list(r)}")
        out.append({k: r[k] for k in keys})
    return out


def encode(tok, prompt, response, max_len):
    p = tok(build_prompt(prompt), add_special_tokens=False)["input_ids"]
    c = tok(response + END, add_special_tokens=False)["input_ids"]
    if len(p) + len(c) > max_len:
        return None
    return {"input_ids": p + c, "labels": [-100] * len(p) + c}


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def tokenize_all(tok, examples, mode, max_len):
    items, dropped = [], 0
    for ex in examples:
        if mode == "sft":
            e = encode(tok, ex["prompt"], ex["completion"], max_len)
            if e is None:
                dropped += 1
                continue
            items.append(e)
        else:
            c = encode(tok, ex["prompt"], ex["chosen"], max_len)
            r = encode(tok, ex["prompt"], ex["rejected"], max_len)
            if c is None or r is None:
                dropped += 1
                continue
            items.append({"chosen_input_ids": c["input_ids"], "chosen_labels": c["labels"],
                          "rejected_input_ids": r["input_ids"], "rejected_labels": r["labels"]})
    return items, dropped


def pad(seqs, value):
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs])


class Collator:
    def __init__(self, pad_id, mode):
        self.pad_id, self.mode = pad_id, mode

    def __call__(self, batch):
        if self.mode == "sft":
            ids, labels = [b["input_ids"] for b in batch], [b["labels"] for b in batch]
        else:  # chosen first, then rejected, in one padded batch
            ids = [b["chosen_input_ids"] for b in batch] + [b["rejected_input_ids"] for b in batch]
            labels = [b["chosen_labels"] for b in batch] + [b["rejected_labels"] for b in batch]
        input_ids = pad(ids, self.pad_id)
        attn = pad([[1] * len(s) for s in ids], 0)
        return {"input_ids": input_ids, "attention_mask": attn, "labels": pad(labels, -100)}


# ----------------------------------------------------------------------------- DPO
def _chunk_logps(lm_head, h, labels):
    lp = F.log_softmax(lm_head(h).float(), -1)
    return (torch.gather(lp, 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (labels != -100)).sum(-1)


def seq_logps(model, batch, chunk=256):
    """Sum of log-probs of the response tokens of every sequence in the batch.

    Same result as log_softmax over the full logits, but the 152k-vocab logits are built 256 positions
    at a time (recomputed in backward), and prompt-only chunks are skipped. The full-logits version
    ran out of memory on the longest DPO pairs (OOM on a 22 GB L4)."""
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state[:, :-1]
    head = base.get_output_embeddings()
    h = h.to(head.weight.device)
    labels = batch["labels"][:, 1:].to(h.device)
    total = torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)
    for s in range(0, h.shape[1], chunk):
        lab = labels[:, s:s + chunk]
        if (lab != -100).any():
            total = total + checkpoint(_chunk_logps, head, h[:, s:s + chunk], lab, use_reentrant=False)
    return total


class DPOTrainer(Trainer):
    """Standard DPO loss (Rafailov et al., 2023). Reference = base model with the LoRA adapter disabled,
    i.e. exactly B0, so no second copy of the 7B model is needed."""

    def __init__(self, *a, beta=0.1, **k):
        super().__init__(*a, **k)
        # Our loss is a per-pair mean, so the Trainer must divide it by gradient_accumulation_steps.
        # (transformers >= 4.46 skips that division when the model accepts loss kwargs, as Qwen2 does.)
        self.model_accepts_loss_kwargs = False
        self.beta = beta
        self._stats = []

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        n = inputs["input_ids"].shape[0] // 2
        pol = seq_logps(model, inputs)
        with torch.no_grad():
            with self.accelerator.unwrap_model(model).disable_adapter():
                ref = seq_logps(model, inputs)
        pc, pr, rc, rr = pol[:n], pol[n:], ref[:n].to(pol.device), ref[n:].to(pol.device)
        logits = self.beta * ((pc - rc) - (pr - rr))
        loss = -F.logsigmoid(logits).mean()
        self._stats.append({
            "rewards/chosen": (self.beta * (pc - rc)).mean().item(),
            "rewards/rejected": (self.beta * (pr - rr)).mean().item(),
            "rewards/margin": (logits).mean().item(),
            "rewards/accuracy": (logits > 0).float().mean().item(),
            "logps/chosen": pc.mean().item(), "logps/rejected": pr.mean().item(),
        })
        return (loss, {"logits": logits}) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if self._stats:
            for k in self._stats[0]:
                logs[k] = round(sum(s[k] for s in self._stats) / len(self._stats), 4)
            self._stats = []
        super().log(logs, *args, **kwargs)


# ----------------------------------------------------------------------------- logging
class JsonlLog(TrainerCallback):
    def __init__(self, path, total_steps):
        self.path, self.total, self.t0 = path, total_steps, None

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or not state.global_step:
            return
        el = time.time() - self.t0
        sps = el / state.global_step
        logs = dict(logs, step=state.global_step, elapsed_min=round(el / 60, 2), sec_per_step=round(sps, 1),
                    eta_min=round(sps * (self.total - state.global_step) / 60, 1))
        with open(self.path, "a") as f:
            f.write(json.dumps(logs) + "\n")
        print(json.dumps(logs), flush=True)


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    a.lr = a.lr or (2e-4 if a.mode == "sft" else 2e-5)
    a.per_device_batch = a.per_device_batch or 1
    assert a.effective_batch % a.per_device_batch == 0
    accum = a.effective_batch // a.per_device_batch
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    cuda = torch.cuda.is_available()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = load_examples(a.data, a.mode)[:a.limit]
    items, dropped = tokenize_all(tok, examples, a.mode, a.max_len)
    if not items:
        raise SystemExit("no usable examples")
    lens = sorted(len(i.get("input_ids", i.get("chosen_input_ids"))) for i in items)
    steps_per_epoch = math.ceil(len(items) / a.effective_batch)
    total = a.max_steps if a.max_steps > 0 else math.ceil(steps_per_epoch * a.epochs)
    print(f"{a.mode.upper()} {a.name}: {len(items)} examples ({dropped} dropped > {a.max_len} tokens), "
          f"median length {lens[len(lens) // 2]} tokens, {steps_per_epoch} steps/epoch, training {total} steps "
          f"(= {total / steps_per_epoch:.2f} epochs)", flush=True)

    kw = {"torch_dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        kw["device_map"] = "auto"
    if not a.no_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not a.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.lora_dropout,
                                             target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=out_dir, max_steps=total, per_device_train_batch_size=a.per_device_batch,
        gradient_accumulation_steps=accum, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        optim="paged_adamw_8bit" if (cuda and not a.no_4bit) else "adamw_torch",
        fp16=cuda, logging_steps=1 if total <= 50 else 5, save_steps=a.save_steps, save_total_limit=2,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, report_to=[], seed=a.seed, data_seed=a.seed, dataloader_num_workers=0,
        max_grad_norm=1.0)
    cls_kw = {"beta": a.beta} if a.mode == "dpo" else {}
    Cls = DPOTrainer if a.mode == "dpo" else Trainer
    trainer = Cls(model=model, args=targs, train_dataset=ListDataset(items),
                  data_collator=Collator(tok.pad_token_id, a.mode),
                  callbacks=[JsonlLog(os.path.join(out_dir, "train_log.jsonl"), total)], **cls_kw)

    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    cfg = {k: v for k, v in vars(a).items()}
    cfg.update(grad_accum=accum, n_examples=len(items), n_dropped_too_long=dropped,
               data_sha256=hashlib.sha256(open(a.data, "rb").read()).hexdigest()[:16],
               steps=total, epochs=round(total / steps_per_epoch, 3), train_minutes=round(train_s / 60, 2),
               sec_per_step=round(train_s / max(total, 1), 1),
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
               lora_targets=LORA_TARGETS, quant="nf4-4bit" if not a.no_4bit else "none")
    json.dump(cfg, open(os.path.join(out_dir, "run_config.json"), "w"), indent=2)
    print(f"saved adapter to {out_dir} | {train_s / 60:.1f} min, {cfg['sec_per_step']} s/step "
          f"-> 100 steps ~ {cfg['sec_per_step'] * 100 / 60:.0f} min", flush=True)



# Fix cross-device loss normalization for model-parallel training.
import transformers.loss.loss_utils as loss_utils

_original_fixed_cross_entropy = loss_utils.fixed_cross_entropy

def device_safe_cross_entropy(
    source, target, num_items_in_batch=None, *args, **kwargs
):
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(source.device)

    return _original_fixed_cross_entropy(
        source, target, num_items_in_batch, *args, **kwargs
    )

loss_utils.fixed_cross_entropy = device_safe_cross_entropy

if __name__ == "__main__":
    main()
