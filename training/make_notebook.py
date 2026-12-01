"""Build qlora_train_kaggle.ipynb from qlora_train.py so the notebook's inlined trainer never drifts.

  python training/make_notebook.py      -> training/qlora_train_kaggle.ipynb
Re-run it after every edit to qlora_train.py and commit both files.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def train_nb():
    src = open(os.path.join(HERE, "qlora_train.py")).read()
    cells = [md('''
# Shared QLoRA trainer: B1 / M1 / M1′ (SFT) and M2 (DPO)

One notebook for every model. **Only `MODE`, `NAME` and `DATA_FILE` change between runs**; everything
else (4-bit base, LoRA r = 16 on attention + MLP, effective batch 16, schedule, seed) is fixed in
`qlora_train.py` and written to `adapters/<NAME>/run_config.json`. Every model starts from B0
(`gudo7208/CAD-Coder`).

### Settings (right panel)
1. **Accelerator → GPU T4 x2.** The 4-bit model is split across both GPUs (`device_map="auto"`).
2. **Internet → On.**
3. **Add Input → your data file** (upload it as a Kaggle Dataset), then set `DATA_FILE`.

### Data format (jsonl, one example per line)
| `MODE` | line | used for |
|---|---|---|
| `"sft"` | `{"prompt": <raw user message>, "completion": <response>}` (CAD-Coder `{"messages": [...]}` rows also work) | B1, M1, M1′ |
| `"dpo"` | `{"prompt": <raw user message>, "chosen": <response>, "rejected": <response>}` | M2 |

`prompt` has no chat template: the script adds the same ChatML template that inference uses and
appends `<|im_end|>`. Loss is on the response only. Extra keys are ignored; examples > 3,072 tokens
are dropped (count logged).

### Plan
1. **Timing run:** `MAX_STEPS = 20`, Run All. The last cell prints `sec_per_step` and the time for 100 steps.
2. **Real run:** set the agreed `MAX_STEPS` (**identical for B1 and M1**), then **Save & Run All (Commit)**.
   The adapter, checkpoints (every 50 steps) and logs land in the Output tab under `adapters/<NAME>/`.
3. **Eval:** generate on the same 1,000 test prompts (seed 0) with the adapter applied on top of B0.
'''), code('''
# ======================= CONFIG =======================
MODE = "sft"            # "sft" (B1, M1, M1prime) | "dpo" (M2)
NAME = "M1"             # B1 | M1 | M1prime | M2  -> /kaggle/working/adapters/<NAME>
DATA_FILE = "/kaggle/input/<your-dataset>/m1_sft.jsonl"
MAX_STEPS = 20          # 20 = timing run; then the agreed number (same for B1 and M1)
EXTRA_ARGS = ""         # leave empty for the real runs (e.g. "--limit 64" for a quick test)
# ======================================================
import os, glob, json
WORKING = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
if not os.path.exists(DATA_FILE):
    print("DATA_FILE not found. Files under /kaggle/input:")
    for f in glob.glob("/kaggle/input/**/*.jsonl", recursive=True):
        print("  ", f)
    raise FileNotFoundError(DATA_FILE)
n = sum(1 for _ in open(DATA_FILE))
first = json.loads(open(DATA_FILE).readline())
print(f"{DATA_FILE}: {n} lines, keys {list(first)}")
need = {"sft": [["prompt", "completion"], ["messages"]], "dpo": [["prompt", "chosen", "rejected"]]}[MODE]
assert any(all(k in first for k in ks) for ks in need), f"MODE={MODE} needs one of {need}"
'''), code('!pip install -q "transformers==4.51.3" "peft==0.15.2" "accelerate==1.6.0" "bitsandbytes==0.48.0"'),
             code("%%writefile qlora_train.py\n" + src), code('''
!nvidia-smi --query-gpu=name,memory.total --format=csv
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python qlora_train.py --mode {MODE} --data {DATA_FILE} --name {NAME} --max_steps {MAX_STEPS} --out {WORKING}/adapters {EXTRA_ARGS}
'''), code('''
d = f"{WORKING}/adapters/{NAME}"
cfg = json.load(open(f"{d}/run_config.json"))
print({k: cfg[k] for k in ("mode", "name", "n_examples", "n_dropped_too_long", "steps", "epochs",
                           "train_minutes", "sec_per_step", "data_sha256", "gpus")})
log = [json.loads(l) for l in open(f"{d}/train_log.jsonl")]
log = [r for r in log if "loss" in r]   # drop the end-of-training summary line (it has train_loss, no loss)
keys = [k for k in ("loss", "rewards/accuracy", "rewards/margin", "learning_rate", "grad_norm") if k in log[-1]]
rows = log[:: max(1, len(log) // 10)]
if rows[-1] is not log[-1]:
    rows.append(log[-1])
for row in rows:
    print(row["step"], {k: row.get(k) for k in keys})
print(f"\\n100 steps ~ {cfg['sec_per_step'] * 100 / 60:.0f} min on this hardware")
''')]
    return {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = os.path.join(HERE, "qlora_train_kaggle.ipynb")
    json.dump(train_nb(), open(out, "w"), indent=1)
    print("wrote", out)
