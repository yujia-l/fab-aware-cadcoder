# Size accuracy vs the GT shape, and "usable part"

**Status: exploratory.** `docs/FINDINGS.md` section 4 proposed reporting dimension accuracy before B1/M1 were
trained, but this definition (GT size instead of stated size) and the combined "usable part" metric were
chosen on Dec 2, after seeing the test results. Printability remains the pre-planned metric
(`results/SUMMARY.md`).

- **Size ok:** mean relative error of the sorted bounding-box sides vs the GT shape < 5%, in CAD units
  (before the 50 mm rescale). No text parsing, so it covers all 985 GT-valid prompts.
- **Usable part:** size ok AND printable without supports (checker v2, at 50 mm). Invalid output = fail.
- **B0_scalefix:** B0's code with every literal `*scale*` variable set to 1.0 (`code/scale_fix.py`); no training.

Results and paired tests: `size_summary.md`.

| File | What it is |
|---|---|
| `size_summary.md` | table + paired McNemar tests (printed by `code/size_vs_gt.py`) |
| `size_per_sample.csv` | GT and model bounding boxes, size error and usable flag per prompt |
| `per_sample_B0fix.csv`, `summary_B0fix.json` | `evaluate.py --fab` (checker v2) on the scale-fixed B0 code |

## Reading
- B0's main fabrication problem is size, not printability: usable 4.7%.
- The scale fix reaches 71.8% without training and beats B1 (56.9%) and M1 (49.2%).
- The printability filter does not help: B1 -> M1 is 66 fail -> pass, 141 pass -> fail.

## Caveats
- The scale fix was designed after studying B0's outputs on these same test prompts. Confirm on new prompts.
- Some GT code is inexact, so a model that follows the text can be marked wrong.
- Sorting the sides ignores orientation; the unsorted column is stricter and lower for every model.
- Bounding-box size is not full shape accuracy; report CD next to it.
- The print-study STLs are rescaled to 50 mm, so they do not show B0's size error.

## Reproduce
```
python code/scale_fix.py results/B0/b0_test1000.jsonl work/b0_scalefix.jsonl
python code/reextract_lenient.py results/M1/m1_test1000.jsonl work/m1_lenient.jsonl   # B1: b1_test1000_lenient.jsonl
python code/execute.py  --data <test json> --preds <jsonl> --work work/<model> --gt_work work/gt
python code/evaluate.py --data <test json> --preds work/b0_scalefix.jsonl --work work/b0fix --gt_work work/gt --name B0fix --fab --out results/size_vs_gt
python code/size_vs_gt.py ...   # see its docstring
```
GT shapes need `--timeout 300` (8 GT scripts time out at 30 s on a laptop).
