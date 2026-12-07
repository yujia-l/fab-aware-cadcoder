# Analyses behind the poster takeaways

Scripts in `code/analysis/`. Inputs: `work/m2/labels_v2.jsonl` (checker-v2 labels of B0's k=8 training
samples, from `build_dpo_pairs.py label`), `runs/m2_train_k8.jsonl`, and `results/B0/per_sample_B0_v2.csv`.

## Printability is set by the prompt (`prompt_determinism.py`)
For 1,000 train_high prompts × 8 B0 samples: 743 prompts are printable 8/8, 228 are 0/8, only 24 are mixed
(22 of the 986 prompts where all 8 samples execute). Samples differ in code (6.1 distinct programs per
prompt on average), but not in printability. Per-prompt counts: `train_k8_per_prompt.csv`.

## Print size and supports (`scale_sweep.py`)
Checker v2's limits re-applied at other print sizes (walls and overhang widths scale linearly).
B0 test outputs (991 valid):

| Print size | Thin | Overhang | Floating | Printable w/o supports |
|---|---|---|---|---|
| 50 mm | 6.1 | 2.0 | 3.1 | 89.8 |
| 100 mm | 3.1 | 4.6 | 3.1 | 91.0 |

At 100 mm about half the thin-wall failures would pass (60 -> 31), but overhang failures rise, so the net
gain is small. With supports allowed (thin walls only), 50 mm -> 100 mm is 93.9% -> 96.9%.

## Thin walls that the description asks for (`plate_check.py`)
Of thin-wall training samples whose prompt states one length/width/height triple, 33% are plates whose
thinnest wall equals the smallest stated dimension, i.e. the description itself specifies the thin part.
