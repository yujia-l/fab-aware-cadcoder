"""Checker v2 validation. Run from code/:  python tests/test_checker_v2.py [pilot_stl_dir]

1) Physical ground truth: the 8 pilot prints (Bambu Lab X1 Carbon, PLA, 0.2 mm, no supports).
   Only part 06 (0.38 mm walls) failed. v2 thresholds were set using these parts, so 8/8 is
   in-sample; the 32-print study is the out-of-sample test.
2) Synthetic shapes with known answers, including ones that must fail.
"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fab import FabConfig, check_mesh  # noqa: E402

PRINTED_OK = {"01": True, "02": True, "03": True, "04": True, "05": True, "06": False, "07": True, "08": True}


def pilot(stl_dir, cfg):
    files = sorted(glob.glob(os.path.join(stl_dir, "*.stl")))
    if not files:
        print(f"(no pilot STLs in {stl_dir}; skipping)")
        return True
    agree = 0
    for f in files:
        k = os.path.basename(f)[:2]
        r = check_mesh(f, cfg)
        ok = r["fab_ok_nosupport"] == PRINTED_OK[k]
        agree += ok
        print(f"pilot {k}: checker={r['fab_ok_nosupport']} printed_ok={PRINTED_OK[k]} "
              f"reasons=[{r['fab_reasons']}] warnings=[{r['fab_warnings']}] {'ok' if ok else 'MISMATCH'}")
    print(f"pilot agreement: {agree}/{len(files)}")
    return agree == len(files)


def synthetic(cfg):
    import cadquery as cq
    cases = {
        "sphere": (cq.Workplane().sphere(10), False, True),
        "floating_boxes": (cq.Workplane().box(5, 5, 5).union(
            cq.Workplane().box(5, 5, 5).translate((20, 20, 20))), False, True),
        "shell_0.3mm": (cq.Workplane().box(50, 50, 20).faces(">Z").shell(-0.3), False, False),
        "solid_block": (cq.Workplane().box(40, 30, 10), True, True),
        "plate_0.6mm": (cq.Workplane().box(50, 30, 0.6), True, True),
    }
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, (shape, exp_nosup, exp_sup) in cases.items():
            p = os.path.join(tmp, name + ".stl")
            cq.exporters.export(shape, p, tolerance=0.05)
            r = check_mesh(p, cfg)
            ok = r["fab_ok_nosupport"] == exp_nosup and r["fab_ok_support"] == exp_sup
            all_ok &= ok
            print(f"synthetic {name}: nosup={r['fab_ok_nosupport']} (exp {exp_nosup}) "
                  f"sup={r['fab_ok_support']} (exp {exp_sup}) reasons=[{r['fab_reasons']}] {'ok' if ok else 'FAIL'}")
    return all_ok


if __name__ == "__main__":
    cfg = FabConfig()
    stl_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "pilot_prints", "stl")
    ok = pilot(stl_dir, cfg) & synthetic(cfg)
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)
