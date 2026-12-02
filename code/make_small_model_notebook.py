"""Build code/small_model_check_kaggle.ipynb: untrained check of the Text-to-CadQuery models on 200 test prompts.

  python code/make_small_model_notebook.py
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


CELLS = [
    md("""
# Quick check: Text-to-CadQuery models on our test prompts (Kaggle, GPU)

Question: are the released `ricemonster/Text-to-CadQuery-Qwen2.5-*` models less printable than CAD-Coder (B0)?
No training. Generates on the first `N` prompts of our fixed test subset (seed 0, nested inside B0's 1,000).

1. Settings → **Accelerator: GPU T4 x2** (one GPU is used), **Internet: On**. No dataset needs attaching.
2. **Save Version → Save & Run All (Commit)**.
3. Output tab: `runs/t2cq_<size>_test<N>.jsonl` per model, and `runs/leakage.json`. Score on CPU with
   `execute.py` + `evaluate.py --fab`.

**Leakage:** the models were trained on Text2CAD shapes. The notebook finds which of our prompts' shape IDs or
exact descriptions appear in their training file; drop those when comparing models.
"""),
    code('''
# ======================= CONFIG =======================
SIZES = ["0.5B", "3B"]   # also available: "1.5B", "7B" (7B may not fit on one T4 in fp16)
N = 200                  # 1000 = the full B0 test subset
SEED = 0
# ======================================================
import os
OUT_DIR, CODE_DIR, DATA_DIR = "/kaggle/working/runs", "/kaggle/working/eval_code", "/tmp/cadcoder_data"
for d in (OUT_DIR, CODE_DIR, DATA_DIR):
    os.makedirs(d, exist_ok=True)
'''),
    code("!pip install -q vllm huggingface_hub"),
    writefile("common.py"),
    writefile("run_t2cq.py"),
    code('''
import json, re, sys
from huggingface_hub import hf_hub_download
sys.path.insert(0, CODE_DIR)
from common import load_data, select_indices
from run_t2cq import description
TEST = hf_hub_download("gudo7208/CAD-Coder", "cad_data_test_cot.json", repo_type="dataset", local_dir=DATA_DIR)
data = load_data(TEST)
idxs = select_indices(len(data), N, SEED)
norm = lambda s: " ".join(s.split()).lower()
uid = {i: os.path.basename(data[i]["model_path"]).replace(".pth", "") for i in idxs}
desc = {i: norm(description(data[i]["messages"][0]["content"])) for i in idxs}
leak = {}
for split in ("train", "val", "test"):
    path = hf_hub_download("ricemonster/Text-to-CadQuery", f"data/data_{split}.jsonl", repo_type="dataset", local_dir=DATA_DIR)
    ids, texts = set(), set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.update(re.findall(r"/(\\d{8})\\.stl", r["output"]))
            texts.add(norm(r["input"]))
    assert ids, f"no shape IDs parsed from the {split} split"
    leak[split] = {"same_shape": [i for i in idxs if uid[i] in ids], "same_text": [i for i in idxs if desc[i] in texts]}
    print(f"{split}: {len(ids)} shapes | our prompts with the same shape: {len(leak[split]['same_shape'])} / {N}, "
          f"same text: {len(leak[split]['same_text'])} / {N}")
json.dump(leak, open(f"{OUT_DIR}/leakage.json", "w"))
'''),
    code('''
for s in SIZES:
    !cd {CODE_DIR} && CUDA_VISIBLE_DEVICES=0 python run_t2cq.py --model ricemonster/Text-to-CadQuery-Qwen2.5-{s} --data {TEST} --out {OUT_DIR}/t2cq_{s}_test{N}.jsonl --n {N} --seed {SEED}
'''),
    code('''
from collections import Counter
for s in SIZES:
    p = f"{OUT_DIR}/t2cq_{s}_test{N}.jsonl"
    assert os.path.exists(p), f"{s}: no output, see the error above"
    rows = [json.loads(l) for l in open(p)]
    print(f"== {s}: {len(rows)} rows | finish {Counter(r['finish_reason'] for r in rows)} | "
          f"has result: {sum('r = result' in r['code'] for r in rows)} | "
          f"mean tokens {sum(r['n_gen_tokens'] for r in rows) / len(rows):.0f}")
    print(rows[0]["code"][:900], "\\n")
'''),
]
META = {"kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}
out = os.path.join(HERE, "small_model_check_kaggle.ipynb")
json.dump({"cells": CELLS, "nbformat": 4, "nbformat_minor": 5, "metadata": META}, open(out, "w"), indent=1)
print("wrote", out)
