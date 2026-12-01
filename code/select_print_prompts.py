"""Pre-register the 8 test prompts for the 32-print study (8 prompts x B0/B1/M1/M2).

Selection uses only B0 outputs and checker v2 labels, and is fixed before any new model is
evaluated, so it cannot favour a method. Rule:
  candidates: B0 output executes, GT executes, not one of the 8 pilot-print prompts
  strata:     GT complexity tertile (by CadQuery op count) x B0 checker-v2 label (no supports)
  quota:      low: 1 fail + 2 pass, mid: 1 fail + 1 pass, high: 2 fail + 1 pass  (4 fail, 4 pass)
  draw:       uniformly at random within each cell, seed 0

  python select_print_prompts.py --per_sample work/eval_v2/per_sample_B0_v2.csv \
      --data data/cad_data_test_cot.json --out print_study/print_prompts.csv
"""
import argparse
import json
import os

import pandas as pd

PILOT_UIDS = {"00553728", "00569626", "00844974", "00533990", "00191053", "00114389", "00213209", "00119203"}
QUOTA = {("low", False): 1, ("low", True): 2, ("mid", False): 1, ("mid", True): 1,
         ("high", False): 2, ("high", True): 1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_sample", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    df = pd.read_csv(a.per_sample, dtype={"uid": str})
    df = df[(df.gt_status == "ok") & (df.pred_status == "ok") & ~df.uid.isin(PILOT_UIDS)].copy()
    df["tertile"] = pd.qcut(df.gt_n_ops_total, 3, labels=["low", "mid", "high"], duplicates="drop").astype(str)
    df["b0_pass"] = df.pred_fab_ok_nosupport.fillna(False).astype(bool)
    data = json.load(open(a.data))

    picks = []
    for (tert, ok), n in QUOTA.items():
        pool = df[(df.tertile == tert) & (df.b0_pass == ok)]
        if len(pool) < n:
            raise SystemExit(f"not enough candidates for {tert}/{'pass' if ok else 'fail'}: {len(pool)}")
        picks.append(pool.sample(n=n, random_state=a.seed))
    sel = pd.concat(picks).sort_values(["tertile", "b0_pass"])
    sel["print_id"] = [f"P{i + 1}" for i in range(len(sel))]
    sel["description"] = [data[int(i)]["messages"][0]["content"].split("description:")[-1].strip()[:500] for i in sel.idx]
    cols = ["print_id", "idx", "uid", "tertile", "gt_n_ops_total", "b0_pass", "pred_fab_reasons",
            "pred_wall_p05_mm", "pred_overhang_max_width_mm", "pred_floating_bodies", "cd", "description"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sel[cols].to_csv(a.out, index=False)
    print(sel[cols[:-1]].to_string(index=False))


if __name__ == "__main__":
    main()
