"""Build m2_sampling_kaggle.ipynb from the code/ files so the notebook's inlined code never drifts.

  python code/make_sampling_notebook.py      -> code/m2_sampling_kaggle.ipynb
Re-run it after editing any inlined .py file (common, run_inference, cad_worker, execute, fab,
evaluate, build_dpo_pairs) and commit both. The QLoRA trainer notebook is built by
training/make_notebook.py.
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


def writefile(name):
    return code(f"%%writefile {{CODE_DIR}}/{name}\n" + open(os.path.join(HERE, name)).read())


def nb(cells):
    return {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}


SH = '''
import json, subprocess, sys, shutil, glob, time
T_START = time.time()

def sh(cmd, check=True):
    """Run a shell command and stream its output (works in interactive and commit mode)."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=CODE_DIR)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed with exit code {p.returncode}: {cmd}")
    return p.returncode

sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || echo 'no GPU'", check=False)
sh("nproc; free -g | head -2; df -h /kaggle/working | tail -1", check=False)
'''


# ============================================================================ M2 sampling
def sampling_nb():
    cells = [md('''
# M2 sampling: k = 8 samples per training prompt from B0

Draws **k = 8** samples from the released CAD-Coder checkpoint (B0) for **N = 1,000** prompts of
`cad_data_train_high.json` (fixed random subset, seed 0; the test split is never used). Prompt and
sampling match the B0 test run exactly (CoT prompt, T = 0.7, top-p = 0.7, 4,096 tokens, fp16, no
quantization). `--cot_prompt` swaps the train file's short code-only header for the test-time CoT
header, so the DPO pairs come from the prompt format we evaluate on.

### Settings (right panel)
1. **Accelerator → GPU T4 x2** (7B fp16 is split across the two T4s, `TP = 2`).
2. **Internet → On**.

### Run
| Step | `STAGE` | How | Time |
|---|---|---|---|
| 1. Smoke | `"smoke"` | **Run All** interactively: 16 prompts × 8; prints throughput and the ETA for N | ~20 min |
| 2. Full | `"infer"` | **Save Version → Save & Run All (Commit)**; you can close the tab | see ETA (expect ~2–4 h) |
| 3. Label + pairs | — | **Locally** (18 cores, much faster than Kaggle's 4): see the last cell | ~1 h |

Generation resumes from `runs/m2_train_k8.jsonl` and nests subsets, so the smoke prompts are reused and
raising `N` later only samples the new prompts. Labelling uses **checker v2** (inlined `fab.py`).
`STAGE = "label"` does step 3 on Kaggle instead (CPU session, add step 2's output as input).

**Output** (`/kaggle/working`): `runs/m2_train_k8.jsonl` + `.meta.json` (timing for the compute section).
'''), code('''
# ======================= CONFIG =======================
STAGE = "smoke"          # "smoke" | "infer" | "label"
N = 1000                 # training prompts
K = 8                    # samples per prompt
SEED = 0
BACKEND = "vllm"         # "vllm" | "hf" (fallback if vLLM fails on T4)
TP = 2
DELTA = 1.0              # STAGE="label": CD margin (x1e3), chosen CD <= rejected CD + DELTA
MAX_PAIRS = 2            # STAGE="label": DPO pairs per prompt
PREDS_IN = None          # STAGE="label": e.g. "/kaggle/input/<this-notebook>/runs/m2_train_k8.jsonl"
# ======================================================
import os
WORKING = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
CODE_DIR = f"{WORKING}/cadcoder_code"
RUNS = f"{WORKING}/runs"
OUT = f"{WORKING}/data_files"
DATA_DIR = "/tmp/cadcoder_data"
EXEC_DIR = "/tmp/cadcoder_work"
for d in (CODE_DIR, RUNS, OUT, DATA_DIR, EXEC_DIR):
    os.makedirs(d, exist_ok=True)
assert STAGE in ("smoke", "infer", "label"), STAGE
print("STAGE =", STAGE)
'''), md("## Pipeline code (same files as the repo; no need to edit)")]
    for f in ["common.py", "run_inference.py", "cad_worker.py", "execute.py", "fab.py", "evaluate.py",
              "build_dpo_pairs.py"]:
        cells.append(writefile(f))
    cells += [md("## Helpers"), code(SH), md("## Install + download"), code('''
GEN_DEPS = "vllm huggingface_hub" if BACKEND == "vllm" else "transformers accelerate huggingface_hub"
EVAL_DEPS = "cadquery 'trimesh>=4.0' scipy pandas tqdm rtree"
sh(f"pip install -q {GEN_DEPS if STAGE != 'label' else EVAL_DEPS + ' huggingface_hub'}")

from huggingface_hub import hf_hub_download, snapshot_download
TRAIN = f"{DATA_DIR}/cad_data_train_high.json"
if not os.path.exists(TRAIN):
    hf_hub_download("gudo7208/CAD-Coder", "cad_data_train_high.json", repo_type="dataset", local_dir=DATA_DIR)
print("train file:", TRAIN, f"{os.path.getsize(TRAIN)/1e6:.1f} MB")
if STAGE != "label":
    t = time.time()
    MODEL_PATH = snapshot_download("gudo7208/CAD-Coder", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"model at {MODEL_PATH} ({(time.time()-t)/60:.1f} min)")
'''), md("## Generate k samples per prompt (resumes)"), code('''
PREDS = f"{RUNS}/m2_train_k{K}.jsonl"
if STAGE in ("smoke", "infer"):
    n_run = 16 if STAGE == "smoke" else N
    sh(f"python run_inference.py --model {MODEL_PATH} --data {TRAIN} --out {PREDS} "
       f"--n {n_run} --k {K} --seed {SEED} --backend {BACKEND} --tp {TP} --chunk 64 --cot_prompt")
    meta = json.load(open(PREDS + ".meta.json"))
    rows = [json.loads(l) for l in open(PREDS)]
    n_p = len({r["idx"] for r in rows})
    gen_s = sum(r["generation_seconds"] for r in meta["runs"])
    print(f"done: {n_p} prompts x {K} = {len(rows)} samples | {gen_s/60:.1f} min | {gen_s/max(n_p,1):.1f} s/prompt")
    print(f"ETA for N={N}: ~{gen_s/max(n_p,1) * (N - n_p) / 3600:.2f} h more")
    from collections import Counter
    print("finish reasons:", Counter(r["finish_reason"] for r in rows))
    print("prompt is CoT:", all(r["prompt"].startswith("Please create a CadQuery Python code") for r in rows))
    print("distinct codes per prompt (mean):",
          sum(len({r["code"] for r in rows if r["idx"] == i}) for i in {r["idx"] for r in rows}) / max(n_p, 1))
    print("\\n----- one response -----\\n", rows[0]["response"][:2000])
'''), md('''
## Label + build pairs
Locally (recommended; from `code/`, in the `cadcoder-eval` env, after downloading `runs/m2_train_k8.jsonl`):
```bash
python execute.py --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --gt_work work/m2_gt
python build_dpo_pairs.py label --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --gt_work work/m2_gt
python build_dpo_pairs.py pairs --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --out data_files
```
The cell below does the same on Kaggle when `STAGE = "label"`.
'''), code('''
if STAGE == "label":
    preds = PREDS_IN or PREDS
    work, gt = f"{EXEC_DIR}/m2", f"{EXEC_DIR}/m2_gt"
    common = f"--data {TRAIN} --preds {preds} --work {work} --gt_work {gt}"
    sh(f"python execute.py {common}")
    sh(f"python build_dpo_pairs.py label {common} --fab_tag v2")
    sh(f"python build_dpo_pairs.py pairs {common} --fab_tag v2 --out {OUT} --delta {DELTA} --max_pairs {MAX_PAIRS}")
    shutil.copy(f"{work}/labels_v2.jsonl", OUT)
''')]
    return nb(cells)


if __name__ == "__main__":
    out = os.path.join(HERE, "m2_sampling_kaggle.ipynb")
    json.dump(sampling_nb(), open(out, "w"), indent=1)
    print("wrote", out)
