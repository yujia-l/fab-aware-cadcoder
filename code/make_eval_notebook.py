"""Build lora_eval_colab.ipynb: generate test outputs for a trained adapter (B1 / M1 / M2 / M2_repair) on
Colab, with exactly B0's settings (same 1,000 test prompts, seed 0, T=0.7, top_p=0.7, 4096 tokens, vLLM).

  python code/make_eval_notebook.py      -> code/lora_eval_colab.ipynb
Generation only (GPU). Scoring (execute.py + evaluate.py --fab) runs on CPU afterwards, same as B0.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def writefile(name):
    return code(f"%%writefile {{CODE_DIR}}/{name}\n" + open(os.path.join(HERE, name)).read())


cells = [
    md("""
# Test-set generation for a trained adapter (Colab)

Generates outputs on the **same 1,000 test prompts as B0** (seed 0) with **B0's sampling settings**
(T = 0.7, top_p = 0.7, max 4,096 tokens, vLLM, fp16), with the LoRA adapter applied on top of CAD-Coder.
Scoring happens afterwards on CPU (`execute.py` + `evaluate.py --fab`), exactly as for B0.

1. **Runtime → Change runtime type → L4** (or A100). One GPU is enough.
2. Set `NAME` and `LORA_DIR` in the config cell (the adapter folder in your Drive: it must contain
   `adapter_config.json` and `adapter_model.safetensors`).
3. **Runtime → Run all**, allow Drive access. Keep the tab open.
4. Output: `MyDrive/cadcoder_eval/<name>_test1000.jsonl` (+ `.meta.json`). It is written every 128 prompts,
   so if Colab disconnects, just Run all again: it **resumes** where it stopped.
"""),
    code('''
# ======================= CONFIG =======================
NAME = "M2_repair"                                               # B1 | M1 | M2_repair | ...
LORA_DIR = "/content/drive/MyDrive/m2_repair/adapters/M2_repair"  # adapter folder in Drive
N = 1000          # test prompts (same subset as B0: seed 0)
SEED = 0
SMOKE = False     # True = only 20 prompts (quick check; the full run later resumes from them)
# ======================================================
import os, json
from google.colab import drive
drive.mount("/content/drive")
OUT_DIR = "/content/drive/MyDrive/cadcoder_eval"
CODE_DIR = "/content/eval_code"
DATA_DIR = "/content/cadcoder_data"
for d in (OUT_DIR, CODE_DIR, DATA_DIR):
    os.makedirs(d, exist_ok=True)
for f in ("adapter_config.json", "adapter_model.safetensors"):
    assert os.path.exists(f"{LORA_DIR}/{f}"), f"missing {LORA_DIR}/{f}"
cfg = json.load(open(f"{LORA_DIR}/adapter_config.json"))
print("adapter:", LORA_DIR, "| rank", cfg.get("r"), "| modules", cfg.get("target_modules"))
PREDS = f"{OUT_DIR}/{NAME.lower()}_test{N}.jsonl"
print("output:", PREDS)
'''),
    code('!pip install -q vllm huggingface_hub'),
    writefile("common.py"),
    writefile("run_inference.py"),
    code('''
import time
from huggingface_hub import hf_hub_download, snapshot_download
TEST = f"{DATA_DIR}/cad_data_test_cot.json"
if not os.path.exists(TEST):
    hf_hub_download("gudo7208/CAD-Coder", "cad_data_test_cot.json", repo_type="dataset", local_dir=DATA_DIR)
t = time.time()
MODEL_PATH = snapshot_download("gudo7208/CAD-Coder", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
print(f"test file {os.path.getsize(TEST)/1e6:.1f} MB | model ready in {(time.time()-t)/60:.1f} min")
'''),
    code('''
n_run = 20 if SMOKE else N
!cd {CODE_DIR} && python run_inference.py --model {MODEL_PATH} --data {TEST} --out "{PREDS}" --n {n_run} --seed {SEED} --tp 1 --lora "{LORA_DIR}"
'''),
    code('''
from collections import Counter
meta = json.load(open(PREDS + ".meta.json"))
rows = [json.loads(l) for l in open(PREDS)]
gen_s = sum(r["generation_seconds"] for r in meta["runs"])
print(f"{len(rows)} / {N} prompts done | {gen_s/60:.1f} min generation | {gen_s/max(len(rows),1):.1f} s/prompt")
print("finish reasons:", Counter(r["finish_reason"] for r in rows))
print("mean generated tokens:", round(sum(r["n_gen_tokens"] for r in rows) / len(rows)))
print("settings:", {k: meta["settings"][k] for k in ("n", "seed", "temperature", "top_p", "max_tokens", "lora")})
print("\\n----- first response (truncated) -----\\n", rows[0]["response"][:1500])
'''),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}}
out = os.path.join(HERE, "lora_eval_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
