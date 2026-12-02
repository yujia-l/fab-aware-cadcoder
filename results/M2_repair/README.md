# M2_repair: test-set results

DPO on Yujia's rule-repaired pairs (`code/build_repair_pairs.py`; see `code/README.md`, "Step 2b").
The trainer used 373 of 378 pairs (5 were longer than 3,072 tokens). Training: 48 steps, one Colab L4,
101 min.

## Files
- `m2_repair_test1000.jsonl` (+ `.meta.json`): generations on the **same 1,000 test prompts as B0**
  (seed 0, T = 0.7, top_p = 0.7, 4,096 tokens, vLLM fp16) with **the same hardware as B0** (Kaggle 2×T4,
  tensor-parallel 2). Made with `code/lora_eval_kaggle.ipynb`.
- `per_sample_M2_repair.csv`, `summary_M2_repair.json`, `replication_M2_repair.md`: `execute.py` +
  `evaluate.py --fab` (checker v2), with the same columns as `results/B0/`.
- The adapter is not in git (161 MB). It is in Samatva's Google Drive (`m2_repair/adapters/M2_repair/`)
  and in the private Kaggle dataset `m2-repair-adapter`.

## Result: no measurable change from B0

| Metric (985 prompts whose GT executes) | B0 | M2_repair |
|---|---|---|
| IR % | 0.91 | 0.71 |
| Printable without supports % (all) | 89.1 | 89.4 |
| Printable with supports % (all) | 93.3 | 93.4 |
| Thin-wall failures, % of valid | 5.84 | 5.93 |
| Floating-body failures, % of valid | 3.18 | 2.97 |
| Overhang failures, % of valid | 2.05 | 2.04 |
| Mean CD ×10³ | 106.38 | 106.38 |
| Median CD ×10³ | 6.95 | 8.31 |
| Printable without supports %, low / mid / high complexity | 92.8 / 93.3 / 79.9 | 93.4 / 93.8 / 79.5 |

Paired, prompt by prompt (same prompts and seed):
- **Printable without supports:** 16 prompts went from fail to pass and 13 from pass to fail (exact
  McNemar p = 0.71).
- **Thin-wall failures:** 57 → 58 (5 fixed, 6 new; p = 1.0).
- **CD:** on the 973 prompts valid for both models, the median paired difference is 0.000 (Wilcoxon
  p = 0.18), so the higher median CD in the table is not significant.
- **Overlap with B0:** 188 of 1,000 generated programs are identical to B0's (94 identical full
  responses).

Training itself worked: on the training pairs, `rewards/accuracy` was about 0.85–0.9 and the margin about
1.0. The preference did not carry over to the test set. This is consistent with the M2 sampling finding:
B0's printability failures follow from what the prompt specifies, and B0 is already as printable as
the GT (89.1% vs 87.1%).

## Scoring note
The GT shapes come from `score_B0fix/work/repl_gt`. That cache had 8 GT scripts that had timed out on a
laptop. They were re-executed with a 300 s timeout (all succeeded), so M2_repair is scored on exactly
the same 985 GT-valid prompts as B0 (15 GT errors are excluded in both).
