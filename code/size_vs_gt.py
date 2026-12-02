"""Size accuracy against the GT shape (no text parsing), and "usable part" = size ok AND printable w/o supports.

Size ok: mean relative error of the sorted bounding-box sides (CAD units, before the 50 mm rescale) < 5%.
Each model needs its execute.py work dir (out/pred_<uid>_d0.json holds the bbox) and its per_sample csv:

  python code/size_vs_gt.py --gt_work work/gt --out results/size_vs_gt \\
      --model B0 results/B0/per_sample_B0_v2.csv work/b0 \\
      --model B1 results/B1/per_sample_B1.csv work/b1 ...

Run execute.py on the *_lenient / reextract_lenient.py output for B1 and M1. The first --model defines the
scored prompts (GT executes). Writes size_per_sample.csv and size_summary.md.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def flag(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def bbox(path):
    try:
        j = json.load(open(path))
    except (OSError, ValueError):
        return None
    return j.get("bbox") if j.get("status") == "ok" else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", nargs=3, action="append", required=True, metavar=("NAME", "CSV", "WORK"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = pd.read_csv(a.model[0][1], dtype={"uid": str}).set_index("idx")
    base = base[base.gt_status == "ok"]
    uid = base.uid.str.zfill(8)
    gt = {i: bbox(f"{a.gt_work}/out/gt_{u}.json") for i, u in uid.items()}
    assert all(v is not None for v in gt.values()), "GT bbox missing for a scored prompt"

    out = pd.DataFrame({"uid": uid, "gt_bbox": [json.dumps(gt[i]) for i in base.index]}, index=base.index)
    rows, size, use = [], {}, {}
    for name, csv, work in a.model:
        d = pd.read_csv(csv).set_index("idx").loc[base.index]
        err, raw, prop = [], [], []
        boxes = []
        for i, u in uid.items():
            q = bbox(f"{work}/out/pred_{u}_d0.json")
            boxes.append(json.dumps(q) if q else "")
            if q is None:
                err.append(np.nan), raw.append(np.nan), prop.append(np.nan)
                continue
            g, x, y = np.array(gt[i]), np.sort(q), np.sort(gt[i])
            err.append(np.mean(abs(x - y) / y))
            raw.append(np.mean(abs(np.array(q) - g) / g))
            prop.append(np.max(abs(x / x[2] - y / y[2])))
        err, raw, prop = (pd.Series(v, base.index) for v in (err, raw, prop))
        fab = flag(d.pred_fab_ok_nosupport) & (d.pred_status == "ok")
        size[name], use[name] = err < .05, (err < .05) & fab
        out[f"{name}_bbox"], out[f"{name}_size_err"], out[f"{name}_usable"] = boxes, err, use[name]
        rows.append((name, size[name].mean(), (raw < .05).mean(), (prop < .05).mean(), fab.mean(), use[name].mean()))

    L = [f"{len(base)} prompts whose GT executes; invalid outputs count as failures.", "",
         "| Model | Size within 5% of GT | same, sides not sorted | Proportions match GT | Printable w/o supports | **Usable part** |",
         "|---|---|---|---|---|---|"]
    L += ["| " + r[0] + " | " + " | ".join(f"{100*v:.1f}%" for v in r[1:]) + " |" for r in rows]
    L += ["", f"GT itself is printable without supports on {100*flag(base.gt_fab_ok_nosupport).mean():.1f}%.", "",
          "Paired exact McNemar tests (fail -> pass / pass -> fail):", "",
          "| Comparison | Size | Usable part |", "|---|---|---|"]
    names = [m[0] for m in a.model]
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            c = []
            for t in (size, use):
                g, l = int((~t[x] & t[y]).sum()), int((t[x] & ~t[y]).sum())
                c.append(f"{g} / {l}, p = {binomtest(g, g + l).pvalue if g + l else 1:.2g}")
            L.append(f"| {x} -> {y} | {c[0]} | {c[1]} |")
    open(f"{a.out}/size_summary.md", "w").write("\n".join(L) + "\n")
    out.to_csv(f"{a.out}/size_per_sample.csv")
    print("\n".join(L))


if __name__ == "__main__":
    main()
