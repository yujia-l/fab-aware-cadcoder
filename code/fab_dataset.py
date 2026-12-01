"""Filter-yield pilot: printability + complexity of GROUND-TRUTH training/test shapes.

  python execute.py --data data/cad_data_train_high.json --gt_only --n 2000 --work work/train_high_gt
  python fab_dataset.py --data data/cad_data_train_high.json --work work/train_high_gt --n 2000

Outputs <work>/fab_dataset.csv and fab_dataset_summary.json: how many GT shapes pass each
check, and the complexity distribution of passing vs. failing shapes (the selection-bias
check the graders asked for).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import load_data, select_indices
from evaluate import code_complexity
from execute import gt_name
from fab import FabConfig, check_mesh, config_dict, find_slicer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_mm", type=float, default=50.0)
    a = p.parse_args()

    data = load_data(a.data)
    cfg = FabConfig(target_mm=a.target_mm, slicer=find_slicer(), seed=a.seed)
    rows = []
    for i in tqdm(select_indices(len(data), a.n, a.seed)):
        uid = os.path.basename(data[i].get("model_path", f"sample_{i}")).replace(".pth", "")
        base = os.path.join(a.work, "out", gt_name(uid))
        if not os.path.exists(base + ".json"):
            continue
        g = json.load(open(base + ".json"))
        row = {"idx": i, "uid": uid, "status": g["status"], "n_faces": g.get("n_faces"),
               "n_solids": g.get("n_solids"), **code_complexity(data[i]["messages"][1]["content"])}
        if g["status"] == "ok":
            row.update(check_mesh(base + ".stl", cfg, g.get("n_solids")))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.work, "fab_dataset.csv"), index=False)

    ok = df[df.status == "ok"].copy()
    for c in ("fab_ok_support", "fab_ok_nosupport"):
        ok[c] = ok[c].fillna(False).astype(bool)
    reasons = ok.fab_reasons.fillna("").str.split(";").explode()
    s = {
        "n": int(len(df)), "gt_exec_ok_pct": float((df.status == "ok").mean() * 100),
        "pass_support_pct": float(ok.fab_ok_support.mean() * 100),
        "pass_nosupport_pct": float(ok.fab_ok_nosupport.mean() * 100),
        "fail_reason_pct": (reasons[reasons != ""].value_counts() / len(ok) * 100).round(2).to_dict(),
        "complexity_pass_vs_fail": {
            col: {"pass_mean": float(ok.loc[ok.fab_ok_nosupport, col].mean()),
                  "fail_mean": float(ok.loc[~ok.fab_ok_nosupport, col].mean())}
            for col in ("n_ops_total", "n_faces", "code_chars")},
        "fab_config": config_dict(cfg),
    }
    with open(os.path.join(a.work, "fab_dataset_summary.json"), "w") as f:
        json.dump(s, f, indent=2, default=str)
    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
