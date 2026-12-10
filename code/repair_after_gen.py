"""M5: rule repair after generation (no training).

Take B0's test outputs. Every output that executes and fails checker v2 *only* because of thin walls
(`pred_fab_reasons == "thin_wall"`, GT executes) gets the same rule repair used to build the M2_repair
DPO pairs (build_repair_pairs.repair_one): change one length/radius literal or shrink one hole loop,
target 0.6 mm at the 50 mm print scale, at most 8 candidates; keep the first candidate that
re-executes with the same number of solids, passes checker v2 without supports, and stays within
CD <= 1.0 (x1e3) of the original shape. Outputs that already pass, and failures for other reasons,
are left as they are.

  python repair_after_gen.py --per_sample results/B0/per_sample_B0_v2.csv \
      --preds results/B0/b0_test1000.jsonl --work work/m5 --out_dir results/M5_repair_after_gen

Writes <out_dir>/attempts.jsonl (one line per repair attempt, resumable via <work>/attempts.jsonl),
fixed_idx.json (test indices whose output was repaired) and summary_M5.json.
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import pandas as pd

from build_repair_pairs import repair_one
from common import load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_sample", required=True, help="evaluate.py per-sample CSV of B0 (checker v2)")
    p.add_argument("--preds", required=True, help="B0 run_inference.py jsonl (k=1)")
    p.add_argument("--work", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--target_mm", type=float, default=0.6)
    p.add_argument("--cd_max", type=float, default=1.0)
    p.add_argument("--max_cands", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cfg = SimpleNamespace(target_mm=a.target_mm, cd_max=a.cd_max, max_cands=a.max_cands)

    B = pd.read_csv(a.per_sample)
    code = {r["idx"]: r["code"] for r in load_jsonl(a.preds) if r.get("draw", 0) == 0}
    rows = B[(B.gt_status == "ok") & (B.pred_status == "ok") & (B.pred_fab_reasons == "thin_wall")]
    jobs = [(str(int(r.idx)), code[int(r.idx)], float(r.pred_wall_p05_mm), a.work, cfg) for _, r in rows.iterrows()]
    print(len(jobs), "thin-wall-only failures")

    os.makedirs(a.work, exist_ok=True)
    cache_p = os.path.join(a.work, "attempts.jsonl")
    done = {json.loads(l)["key"] for l in open(cache_p)} if os.path.exists(cache_p) else set()
    with open(cache_p, "a") as f, ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(repair_one, j) for j in jobs if j[0] not in done]
        for k, fu in enumerate(as_completed(futs)):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(k, r["key"], r["ok"], r.get("edit", r.get("why")), flush=True)

    att = [json.loads(l) for l in open(cache_p)]
    fixed = sorted(int(r["key"]) for r in att if r["ok"])
    scored = B[B.gt_status == "ok"]
    valid = scored[scored.pred_status == "ok"]
    n_pass = int(valid.pred_fab_ok_nosupport.astype(bool).sum())
    summary = {
        "name": "M5", "base": "B0", "n_scored": len(scored), "n_valid": len(valid),
        "n_thin_wall_only": len(jobs), "n_repaired": len(fixed),
        "edits": {"shrink_loop": sum(1 for r in att if r["ok"] and r["edit"].startswith("shrink")),
                  "one_number": sum(1 for r in att if r["ok"] and not r["edit"].startswith("shrink"))},
        "fab_rate_nosupport_given_valid_B0": 100 * n_pass / len(valid),
        "fab_rate_nosupport_given_valid": 100 * (n_pass + len(fixed)) / len(valid),
        "fab_rate_nosupport_all": 100 * (n_pass + len(fixed)) / len(scored),
        "ir": 100 * (1 - len(valid) / len(scored)),
        "note": "IR and shape are B0's; each repair moves the shape by CD <= cd_max (x1e3) from B0's output",
        "config": vars(cfg),
    }
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.abspath(cache_p) != os.path.abspath(os.path.join(a.out_dir, "attempts.jsonl")):
        shutil.copy(cache_p, os.path.join(a.out_dir, "attempts.jsonl"))
    json.dump(fixed, open(os.path.join(a.out_dir, "fixed_idx.json"), "w"))
    json.dump(summary, open(os.path.join(a.out_dir, "summary_M5.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
