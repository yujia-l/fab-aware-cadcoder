# B1: SFT on complexity-matched random data (control for M1)

Trained and evaluated by Zhuoyang (merged from PR #4; files moved here from `results/B1_final/`,
`results/B1_eval_final/` and `runs/` so every model has the same layout).

B0 (`gudo7208/CAD-Coder`) fine-tuned with QLoRA on `b1_train_1000.jsonl`: 1,000 `train_high` examples drawn
without the printability filter, matched to M1 on operation-count x face-count strata (79% printable vs
M1's 100%; see `results/train_high_v2/`). Same trainer and settings as M1: 100 steps (1.59 epochs),
lr 2e-4, effective batch 16, LoRA r = 16, seed 0, Kaggle 2×T4, 73.8 min (`run_config.json`,
`data_sha256` 6e5ff46d30cb4080 = `b1_train_1000.jsonl`). The final loss (0.059) is the same as M1's (0.061).

| File | What it is |
|---|---|
| `run_config.json`, `train_log.jsonl` | training run (100 steps) |
| `b1_test1000.jsonl` (+ `.meta.json`) | generations on the same 1,000 test prompts as B0 (seed 0, T = 0.7, top_p = 0.7, vLLM, 2×T4) |
| `b1_test1000_lenient.jsonl` | same, code re-extracted with `code/reextract_lenient.py` (as for M1; identical on B0) |
| `per_sample_B1.csv`, `summary_B1.json`, `replication_B1.md` | `execute.py` + `evaluate.py --fab` (checker v2), same 985 GT-valid prompts |
| `print_study/stl/B1/` | print-study STLs |

The 20-step timing run is in `results/B1_timing/`. The adapter is not in git.

## Result
See `results/SUMMARY.md` for all four models. Paired against M1 (same prompts, both valid, n = 893):
printable without supports 90.6% (B1) vs 89.8% (M1); 12 fail -> pass, 19 pass -> fail (exact McNemar
p = 0.28). **Filtering the SFT data for printability does not change printability.** B1 also fixes most
of B0's double-scaling error (stated dimensions within 5%: 67% of single-part prompts vs 3.5% for B0),
so that gain comes from SFT on GT code, not from the filter. B1 keeps the CoT format much better than
M1 (1 vs 66 responses without code, IR 1.7% vs 8.2%) despite identical data format and loss; with one
run each we cannot say why.
