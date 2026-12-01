"""Export one model's outputs for the 8 pre-registered print prompts as ready-to-slice STLs.

Every model goes through the same steps, so the four plates are comparable:
  longest side scaled to 50 mm, rotated to checker v2's chosen orientation, centered on the bed
  at z=0. Each file is named <print_id>_<model>_<uid>.stl. Prompts whose output is invalid get no
  STL and are listed as "no_output" (score 0 on the scoring sheet).

  python export_print_stls.py --prompts print_study/print_prompts.csv --model B0 \
      --work work/b0 --out print_study/stl/B0
  # for a trained model, after execute.py + evaluate.py:
  python export_print_stls.py --prompts print_study/print_prompts.csv --model M1 \
      --work work/m1 --out print_study/stl/M1
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from trimesh.geometry import align_vectors

from fab import FabConfig, check_mesh, load_mesh, rescale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--work", required=True, help="execute.py work dir of this model (has out/)")
    p.add_argument("--out", required=True)
    p.add_argument("--draw", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = FabConfig()
    rows = []
    for r in pd.read_csv(a.prompts, dtype={"uid": str}).itertuples():
        base = os.path.join(a.work, "out", f"pred_{r.uid}_d{a.draw}")
        st = json.load(open(base + ".json"))["status"] if os.path.exists(base + ".json") else "missing"
        row = {"print_id": r.print_id, "model": a.model, "uid": r.uid, "status": st, "file": ""}
        if st == "ok":
            chk = check_mesh(base + ".stl", cfg)
            m = rescale(load_mesh(base + ".stl"), cfg.target_mm)
            o = chk["best_orientation_down"]
            d = np.zeros(3)
            d["xyz".index(o[1])] = 1 if o[0] == "+" else -1
            m.apply_transform(align_vectors(d, [0, 0, -1]))
            m.apply_translation([-m.bounds[:, 0].mean(), -m.bounds[:, 1].mean(), -m.bounds[0, 2]])
            name = f"{r.print_id}_{a.model}_{r.uid}.stl"
            m.export(os.path.join(a.out, name))
            row.update(file=name, checker_nosupport=chk["fab_ok_nosupport"], checker_reasons=chk["fab_reasons"],
                       single_part=chk["single_part"], size_mm="x".join(f"{e:.1f}" for e in m.extents))
        else:
            row.update(status="no_output" if st != "missing" else "missing")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"export_{a.model}.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
