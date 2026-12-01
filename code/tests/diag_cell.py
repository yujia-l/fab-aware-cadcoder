# ===== DIAGNOSTIC: why is CD so high? Self-contained: CPU only, works in a fresh session =====
import os, sys, json, glob, subprocess

CODE_DIR = globals().get("CODE_DIR", "/kaggle/working/cadcoder_baseline")
TEST = globals().get("TEST", "/tmp/cadcoder_data/cad_data_test_cot.json")
EXEC_DIR = globals().get("EXEC_DIR", "/tmp/cadcoder_work")

if not os.path.exists(f"{CODE_DIR}/evaluate.py"):
    raise SystemExit("Pipeline code is missing: run the CONFIG cell and all the %%writefile cells first, then this cell.")

# find predictions: this session, or a previous run's Output added via "Add Input -> Notebook Output"
cands = [globals().get("PREDS_IN"), globals().get("PREDS"), "/kaggle/working/runs/b0_test1000.jsonl"]
cands += sorted(glob.glob("/kaggle/input/**/b0_test*.jsonl", recursive=True))
PRED_FILE = next((p for p in cands if p and os.path.exists(p)), None)
if PRED_FILE is None:
    raise SystemExit("No predictions found. Either rerun the smoke test (STAGE='smoke', Run All), or add the "
                     "Output of your committed 'infer' run via Add Input -> Notebook Output, then rerun this cell.")
print("predictions:", PRED_FILE)

def run(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=CODE_DIR)

try:
    import cadquery, trimesh, scipy, pandas  # noqa: F401
except ImportError:
    run("pip install -q cadquery 'trimesh>=4.0' scipy pandas tqdm rtree")
if not os.path.exists(TEST):
    run("pip install -q huggingface_hub")
    from huggingface_hub import hf_hub_download
    hf_hub_download("gudo7208/CAD-Coder", "cad_data_test_cot.json", repo_type="dataset",
                    local_dir=os.path.dirname(TEST))

# take the first 20 prompts and (re)execute them if their outputs are missing (skips existing ones)
rows = [json.loads(l) for l in open(PRED_FILE)]
rows = [r for r in rows if r["draw"] == 0][:20]
sub = "/tmp/diag_preds.jsonl"
with open(sub, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
run(f"python execute.py --data {TEST} --preds {sub} --work {EXEC_DIR}/b0 --gt_work {EXEC_DIR}/gt > /tmp/diag_exec.log 2>&1")

import numpy as np
sys.path.insert(0, CODE_DIR)
from evaluate import normalize_pc, chamfer_dist, sample
from fab import load_mesh
from common import load_data

data = load_data(TEST)
print("\nRAW GT FORMAT (first 600 chars of messages[1]):\n", data[rows[0]["idx"]]["messages"][1]["content"][:600], "\n")

def centered(x):
    x = x - x.mean(0)
    return x / np.abs(x.max() - x.min())

res = []
for r in rows:
    gp = f"{EXEC_DIR}/gt/out/gt_{r['uid']}"
    pp = f"{EXEC_DIR}/b0/out/pred_{r['uid']}_d{r['draw']}"
    if not (os.path.exists(gp + ".stl") and os.path.exists(pp + ".stl")):
        continue
    g, p = load_mesh(gp + ".stl"), load_mesh(pp + ".stl")
    G, P = sample(g, 0), sample(p, 1)
    s = np.abs(G.max() - G.min())
    res.append(dict(
        uid=r["uid"], idx=r["idx"],
        cd_t2c=chamfer_dist(normalize_pc(G), normalize_pc(P)) * 1000,   # protocol we report
        cd_centered=chamfer_dist(centered(G), centered(P)) * 1000,      # translation removed
        cd_gt_scale=chamfer_dist(G / s, P / s) * 1000,                  # both divided by GT range
        gt_min=g.bounds[0].round(3).tolist(), gt_max=g.bounds[1].round(3).tolist(),
        pr_min=p.bounds[0].round(3).tolist(), pr_max=p.bounds[1].round(3).tolist(),
        vol_ratio=round(float(p.volume / g.volume), 3) if g.volume else None))

res.sort(key=lambda d: -d["cd_t2c"])
print(f"{'uid':>10} {'cd_t2c':>9} {'cd_cent':>9} {'cd_gtsc':>9} {'vol_r':>6}  gt_bbox -> pred_bbox")
for d in res:
    print(f"{d['uid']:>10} {d['cd_t2c']:9.3f} {d['cd_centered']:9.3f} {d['cd_gt_scale']:9.3f} {d['vol_ratio']!s:>6}  "
          f"{d['gt_min']}..{d['gt_max']} -> {d['pr_min']}..{d['pr_max']}")
print("\nmedian cd_t2c =", np.median([d["cd_t2c"] for d in res]),
      "| median cd_centered =", np.median([d["cd_centered"] for d in res]))

for d in res[:3]:  # three worst cases: description tail, GT code, predicted code
    item = data[d["idx"]]
    pred = next(r for r in rows if r["uid"] == d["uid"])
    print("\n" + "=" * 100 + f"\nuid {d['uid']}  cd_t2c={d['cd_t2c']:.2f}")
    print("--- description (tail) ---\n", item["messages"][0]["content"][-900:])
    print("--- GT code ---\n", item["messages"][1]["content"][:1800])
    print("--- predicted code ---\n", pred["code"][:1800])
