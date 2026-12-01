# Checker v2: what changed, how it was validated, new B0 numbers

## Changes (code/fab.py; FabConfig.version = "v2")
| | v1 | v2 | Why (pilot prints, X1 Carbon, PLA, no supports) |
|---|---|---|---|
| Min wall | 0.8 mm | **0.45 mm** (~one line width) | 0.73 mm walls printed fine; 0.38 mm walls were silently dropped by the slicer |
| Overhang | total area fraction > 2% | **any unsupported region wider than 5 mm** (width = 2·area/perimeter) | a ring with 74 mm² of narrow (~1–2 mm) flat ceiling bridged fine |
| Not watertight | fail | **warning only** | slicer repaired it and it printed fine |
| Multi-body | fail | **reported as `single_part`**; a body floating above the bed in the best orientation still fails the no-support check (`floating_body`) | two bodies resting on the bed printed fine (as 2 pieces) |

New output fields: `single_part`, `floating_bodies`, `overhang_max_width_mm`, `overhang_area_mm2`,
`fab_warnings`, `thin_frac_v1_0p8mm`, `checker_version`.

## Validation (`python code/tests/test_checker_v2.py code/tests/pilot_stl`)
- 8 pilot prints: v2 agrees with the physical outcome on **8/8** (v1: 4/8). The thresholds were set
  using these same parts, so this is in-sample. The 32-print study is the out-of-sample test.
- Synthetic known answers: sphere → overhang fail; boxes floating in every orientation → floating
  fail; 0.3 mm shell → thin-wall fail; solid block and 0.6 mm plate → pass. All correct.

## B0 under v2 (same 1000 test prompts, 985 scored; results/B0/)
| | v1 (midway) | v2 |
|---|---|---|
| Printable with supports | 83.2% | **93.3%** |
| Printable without supports | 75.8% | **89.1%** |
| No-support by complexity (low/mid/high) | 86.9 / 81.0 / 57.0 | **92.8 / 93.3 / 79.9** |
| Fail reasons (% of valid) | thin 11.8, multi-body 8.9, not closed 6.2, overhang 4.1 | thin 5.8, floating 3.2, overhang 2.1 |
| GT code (with / without supports) | 83.7 / 73.5 | 94.4 / 87.1 |
B0 single-part rate (valid outputs): 91.1%. CD / IR are unchanged by the checker.

## For the training sets
Relabel the train_high shapes with v2, then rebuild M1 (passes v2 without supports) and B1
(complexity-matched). With cached STLs this is CPU-only:
`python code/fab_dataset.py --data <train json> --work <gt work dir> --n 2000`
Expect a much higher pass rate than v1's 59.5%. Thin walls and floating bodies are the main
remaining failures.

## 32-print study
See print_study/README.md. The 8 prompts are pre-registered (`code/select_print_prompts.py`, seed 0).
The B0 STLs are ready. Other models use `code/export_print_stls.py` after their eval.
