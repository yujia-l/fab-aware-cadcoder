"""Batch inference for the CAD-Coder baseline (B0).

Defaults mirror the official repo's batch_inference.py
(https://github.com/gudo7208/CAD-Coder): system prompt "You are a helpful
assistant.", temperature=0.7, top_p=0.7, max_tokens=4096, dtype=float16.

Backends
  vllm (default)  fast; use --tp 2 on Kaggle "GPU T4 x2"
  hf              plain transformers.generate, device_map="auto"; slower fallback if vLLM won't run

Output: one JSON line per (prompt, draw):
  {"idx", "uid", "draw", "response", "code", "n_prompt_tokens", "n_gen_tokens", "finish_reason"}
Resumes automatically. <out>.meta.json records settings, wall-clock time, tokens and GPU
for every (re)start, for the compute section of the report.

Examples
  python run_inference.py --data data/cad_data_test_cot.json --out runs/b0_test1000.jsonl --n 1000 --tp 2
  python run_inference.py --data data/cad_data_train_high.json --out runs/b0_train_k8.jsonl --n 500 --k 8 --tp 2
  python run_inference.py --data data/cad_data_test_cot.json --out runs/m1_test1000.jsonl --n 1000 --tp 2 \
      --lora adapters/M1      # trained adapters: same prompts, same sampling, adapter on top of B0
"""
import argparse
import json
import os
import time

from common import build_prompt, extract_code, load_data, select_indices, to_cot_prompt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gudo7208/CAD-Coder")
    p.add_argument("--lora", default=None, help="path to a LoRA adapter (B1/M1/M1'/M2) applied on top of --model")
    p.add_argument("--max_lora_rank", type=int, default=16)
    p.add_argument("--data", required=True, help="CAD-Coder json/jsonl file")
    p.add_argument("--out", required=True, help="output .jsonl")
    p.add_argument("--n", type=int, default=None, help="random subset size (default: all)")
    p.add_argument("--seed", type=int, default=0, help="seed for subset selection and sampling")
    p.add_argument("--k", type=int, default=1, help="samples per prompt")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--dtype", default="float16", help="T4 has no bf16; float16 matches the official script")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size (2 on T4 x2)")
    p.add_argument("--gpu_mem", type=float, default=0.9)
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--enforce_eager", action="store_true", help="vLLM: skip CUDA graphs (saves memory)")
    p.add_argument("--hf_batch", type=int, default=8, help="hf backend: prompts per generate() call")
    p.add_argument("--cot_prompt", action="store_true",
                   help="rewrite train-file prompts into the test-time CoT prompt (use for M2 sampling)")
    p.add_argument("--idx_file", default=None,
                   help="json file with {\"idx\": [...]}: run exactly these test indices instead of --n/--seed")
    p.add_argument("--suffix_file", default=None,
                   help="json {idx: text} appended to each user prompt (prompt-constraint experiment)")
    p.add_argument("--chunk", type=int, default=128, help="prompts per write-out (resume granularity)")
    return p.parse_args()


class VLLMBackend:
    def __init__(self, a):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=a.model, tensor_parallel_size=a.tp, trust_remote_code=True,
                       dtype=a.dtype, gpu_memory_utilization=a.gpu_mem,
                       max_model_len=a.max_model_len, seed=a.seed,
                       enforce_eager=a.enforce_eager, disable_custom_all_reduce=a.tp > 1,
                       **({"enable_lora": True, "max_lora_rank": a.max_lora_rank} if a.lora else {}))
        self.lora = None
        if a.lora:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, os.path.abspath(a.lora))
        self.sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p,
                                 max_tokens=a.max_tokens, seed=a.seed)

    def generate(self, prompts, chunk_id):
        res = []
        for o in self.llm.generate(prompts, self.sp, lora_request=self.lora):
            res.append([(c.text, len(o.prompt_token_ids), len(c.token_ids), c.finish_reason)
                        for c in o.outputs])
        return res


class HFBackend:
    def __init__(self, a):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.a = torch, a
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=getattr(torch, a.dtype), device_map="auto").eval()
        if a.lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, a.lora).eval()
        self.eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}

    def generate(self, prompts, chunk_id):
        torch, a = self.torch, self.a
        res = []
        for b in range(0, len(prompts), a.hf_batch):
            batch = prompts[b:b + a.hf_batch]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            torch.manual_seed(a.seed * 100003 + chunk_id * 1009 + b)
            with torch.no_grad():
                out = self.model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=a.top_p,
                                          max_new_tokens=a.max_tokens, num_return_sequences=a.k,
                                          eos_token_id=list(self.eos), pad_token_id=self.tok.pad_token_id)
            plen = enc["input_ids"].shape[1]
            for j in range(len(batch)):
                n_prompt = int(enc["attention_mask"][j].sum())
                draws = []
                for d in range(a.k):
                    ids = out[j * a.k + d, plen:].tolist()
                    stop = next((t for t, x in enumerate(ids) if x in self.eos), None)
                    gen = ids[:stop] if stop is not None else ids
                    draws.append((self.tok.decode(gen, skip_special_tokens=True), n_prompt, len(gen),
                                  "stop" if stop is not None else "length"))
                res.append(draws)
        return res


def main():
    a = parse_args()
    data = load_data(a.data)
    idxs = select_indices(len(data), a.n, a.seed)
    if a.idx_file:
        idxs = sorted(json.load(open(a.idx_file))["idx"])
    suffix = json.load(open(a.suffix_file)) if a.suffix_file else {}

    done = set()
    if os.path.exists(a.out):  # resume
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["idx"])
                except Exception:
                    pass
    todo = [i for i in idxs if i not in done]
    print(f"{len(data)} samples in file, {len(idxs)} selected, {len(done)} already done, {len(todo)} to run",
          flush=True)
    if not todo:
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t_load = time.time()
    backend = VLLMBackend(a) if a.backend == "vllm" else HFBackend(a)
    load_s = time.time() - t_load

    t0 = time.time()
    n_gen = 0
    with open(a.out, "a", encoding="utf-8") as fout:
        for s in range(0, len(todo), a.chunk):
            chunk = todo[s:s + a.chunk]
            users = [data[i]["messages"][0]["content"] for i in chunk]
            if a.cot_prompt:
                users = [to_cot_prompt(u) for u in users]
            users = [u + suffix.get(str(i), "") for i, u in zip(chunk, users)]
            prompts = [build_prompt(u) for u in users]
            for i, user, draws in zip(chunk, users, backend.generate(prompts, s)):
                uid = os.path.basename(data[i].get("model_path", f"sample_{i}")).replace(".pth", "")
                for d, (text, n_prompt, n_tok, fin) in enumerate(draws):
                    n_gen += n_tok
                    fout.write(json.dumps({
                        "idx": i, "uid": uid, "draw": d, "response": text, "code": extract_code(text),
                        "n_prompt_tokens": n_prompt, "n_gen_tokens": n_tok, "finish_reason": fin,
                        **({"prompt": user} if (a.cot_prompt or suffix) else {}),
                    }, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.time() - t0
            left = len(todo) - s - len(chunk)
            eta = el / (s + len(chunk)) * left
            print(f"[{s + len(chunk)}/{len(todo)}] {el / 60:.1f} min elapsed, {n_gen / el:.0f} gen tok/s, "
                  f"ETA {eta / 60:.1f} min", flush=True)

    run = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_load)),
           "model_load_seconds": load_s, "generation_seconds": time.time() - t0,
           "generated_tokens": n_gen, "n_prompts_run": len(todo)}
    try:
        import torch
        run["gpu"] = [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())]
    except Exception:
        pass
    meta_p = a.out + ".meta.json"
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {"settings": vars(a), "runs": []}
    meta["runs"].append(run)
    meta["total_generation_hours"] = sum(r["generation_seconds"] for r in meta["runs"]) / 3600
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
