"""Pre-register the held-out checker-validation prints (V01-V16) and the repair before/after pairs (R1-R6).

Why: B0, M1 and M2_repair produce almost the same geometry on the 8 print-study prompts, so printing
the same shape once per model adds little. The prints are used instead to test checker v2 on shapes it
was NOT calibrated on (v2's thresholds came from the 8 pilot prints), with each prediction written down
before printing, and to test physically whether the thin-wall repair used for M2_repair makes a part
printable.

V (16 parts): B0 test-set outputs that execute, excluding the 8 pilot prompts and the 8 print-study
prompts, drawn at random (seed) within strata of checker v2's verdict (printable without supports):
  pass_clear    pass, thinnest wall (p05) >= 0.8 mm, widest overhang <= 2 mm             3
  pass_border   pass, wall p05 in [0.45, 0.65) mm or overhang width in [3, 5] mm          3
  thin_severe   fail only for thin walls, wall p05 < 0.30 mm                              2
  thin_border   fail only for thin walls, wall p05 in [0.30, 0.45) mm                     3
  floating      fail only for a floating body                                             3
  overhang      fail only for an overhang wider than 5 mm                                 2
R (6 pairs): M2_repair training pairs (type "repair"), distinct prompts, drawn at random: 4 single-number
edits + 2 hole-loop shrinks. Each pair = the original B0 sample (checker: fails, thin wall) and its
repaired version (checker: passes). Both are printed.

Every STL gets the same export as the print study: longest side 50 mm, rotated to checker v2's
orientation, centered on the bed at z = 0.

  python select_validation_prints.py --per_sample work/eval_v2/per_sample_B0_v2.csv --work work/b0 \
      --pairs m2_repair_dpo_pairs.jsonl --repair_work work/m2_repair_pairs --out print_study/validation
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from trimesh.geometry import align_vectors

from fab import FabConfig, check_mesh, load_mesh, rescale

PILOT_UIDS = {"00553728", "00569626", "00844974", "00533990", "00191053", "00114389", "00213209", "00119203"}
QUOTA = [("pass_clear", 3), ("pass_border", 3), ("thin_severe", 2), ("thin_border", 3), ("floating", 3),
         ("overhang", 2)]


def export(src, dst, cfg):
    chk = check_mesh(src, cfg)
    m = rescale(load_mesh(src), cfg.target_mm)
    o = chk["best_orientation_down"]
    d = np.zeros(3)
    d["xyz".index(o[1])] = 1 if o[0] == "+" else -1
    m.apply_transform(align_vectors(d, [0, 0, -1]))
    m.apply_translation([-m.bounds[:, 0].mean(), -m.bounds[:, 1].mean(), -m.bounds[0, 2]])
    m.export(dst)
    return chk, "x".join(f"{e:.1f}" for e in m.extents)


def stratum(r):
    ok = str(r.pred_fab_ok_nosupport) == "True"
    w, ow = r.pred_wall_p05_mm, (r.pred_overhang_max_width_mm if pd.notna(r.pred_overhang_max_width_mm) else 0)
    reasons = r.pred_fab_reasons if isinstance(r.pred_fab_reasons, str) else ""
    if ok:
        if w >= 0.8 and ow <= 2:
            return "pass_clear"
        if 0.45 <= w < 0.65 or 3 <= ow <= 5:
            return "pass_border"
        return None
    if reasons == "thin_wall":
        return "thin_severe" if w < 0.30 else "thin_border" if w < 0.45 else None
    if reasons == "floating_body":
        return "floating"
    if reasons == "overhang":
        return "overhang"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_sample", required=True)
    p.add_argument("--work", required=True, help="execute.py work dir of B0 (has out/)")
    p.add_argument("--print_prompts", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--repair_work", required=True, help="build_repair_pairs.py --work dir (has runs/ and attempts.jsonl)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cfg = FabConfig()
    os.makedirs(os.path.join(a.out, "stl"), exist_ok=True)

    # ---------------- V: held-out checker validation
    df = pd.read_csv(a.per_sample, dtype={"uid": str})
    used = PILOT_UIDS | set(pd.read_csv(a.print_prompts, dtype={"uid": str}).uid)
    df = df[(df.gt_status == "ok") & (df.pred_status == "ok") & ~df.uid.isin(used)].copy()
    df["stratum"] = [stratum(r) for r in df.itertuples()]
    rows, k = [], 0
    for s, n in QUOTA:
        pool = df[df.stratum == s]
        for r in pool.sample(n=n, random_state=a.seed).sort_values("uid").itertuples():
            k += 1
            vid = f"V{k:02d}"
            name = f"{vid}_B0_{r.uid}.stl"
            chk, size = export(os.path.join(a.work, "out", f"pred_{r.uid}_d0.stl"), os.path.join(a.out, "stl", name), cfg)
            assert chk["fab_ok_nosupport"] == (str(r.pred_fab_ok_nosupport) == "True")
            rows.append({"print_id": vid, "stratum": s, "pool_size": len(pool), "uid": r.uid, "file": name,
                         "predicted_printable_nosupport": chk["fab_ok_nosupport"],
                         "predicted_reasons": chk["fab_reasons"], "wall_p05_mm": round(chk["wall_p05_mm"], 3),
                         "overhang_max_width_mm": round(chk["overhang_max_width_mm"], 2),
                         "floating_bodies": chk["floating_bodies"], "size_mm": size})
    V = pd.DataFrame(rows)

    # ---------------- R: repair before / after
    att = {}
    for l in open(os.path.join(a.repair_work, "attempts.jsonl")):
        x = json.loads(l)
        att[x["key"]] = x
    pairs = [json.loads(l) for l in open(a.pairs)]
    rep = pd.DataFrame([dict(p["meta"], key=f"{p['meta']['idx']}_d{p['meta']['draw']}") for p in pairs
                        if p["meta"]["type"] == "repair"])
    rep = rep[rep.key.map(lambda k: k in att and att[k]["ok"])].drop_duplicates("idx")
    rep["kind"] = np.where(rep.edit.str.contains("loop"), "loop", "literal")
    pick = pd.concat([rep[rep.kind == "literal"].sample(n=4, random_state=a.seed),
                      rep[rep.kind == "loop"].sample(n=2, random_state=a.seed)])
    prow = []
    for i, r in enumerate(pick.itertuples(), 1):
        run = os.path.join(a.repair_work, "runs", r.key)
        for side, src in (("orig", "orig.stl"), ("repaired", f"c{att[r.key]['n_tried']}.stl")):
            name = f"R{i}_{side}_{r.idx}.stl"
            chk, size = export(os.path.join(run, src), os.path.join(a.out, "stl", name), cfg)
            prow.append({"print_id": f"R{i}", "side": side, "train_idx": r.idx, "uid": r.uid, "edit": r.edit,
                         "file": name, "predicted_printable_nosupport": chk["fab_ok_nosupport"],
                         "predicted_reasons": chk["fab_reasons"], "wall_p05_mm": round(chk["wall_p05_mm"], 3),
                         "cd_repaired_vs_orig": round(r.cd_to_orig, 4), "size_mm": size})
    R = pd.DataFrame(prow)

    V.to_csv(os.path.join(a.out, "validation_prints.csv"), index=False)
    R.to_csv(os.path.join(a.out, "repair_pair_prints.csv"), index=False)
    sheet = pd.concat([V[["print_id", "file", "predicted_printable_nosupport", "predicted_reasons"]],
                       R[["print_id", "file", "predicted_printable_nosupport", "predicted_reasons"]]])
    for c in ("printed_ok_yes_no", "score_0to3", "single_piece_yes_no", "failure_observed", "print_time_min",
              "photo", "notes"):
        sheet[c] = ""
    sheet.to_csv(os.path.join(a.out, "scoring_sheet_validation.csv"), index=False)
    print(V.drop(columns=["file"]).to_string(index=False))
    print(R.drop(columns=["file"]).to_string(index=False))


if __name__ == "__main__":
    main()
