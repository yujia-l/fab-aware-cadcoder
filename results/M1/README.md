# M1: SFT on fabrication-filtered data

B0 (`gudo7208/CAD-Coder`) fine-tuned with QLoRA on 1,000 `train_high` examples whose GT passes checker v2
without supports. Control: B1 (same complexity histogram, no filtering). Same trainer and settings as B1;
only the data file differs.

| File | What it is |
|---|---|
| `m1_train_1000.jsonl` | the exact training file (sha256 prefix `66572e373ffbaa7c` = `data_sha256` of the run) |
| `qlora_train_kaggle_M1.ipynb` | the executed Kaggle notebook (shared trainer, `MODE="sft"`, `NAME="M1"`, `MAX_STEPS=100`) |
| `kaggle_log.txt` | full Kaggle log |
| `train_log_parsed.jsonl` | loss / lr / grad-norm every 5 steps, parsed from the log |
| `run_summary.json` | run summary printed by the notebook |

Selection, manifest and B1/M1 matching stats: `results/train_high_v2/` (`m1_manifest.csv`, `matching_summary.json`).

**Adapter** (not in git, `*.safetensors` is ignored): Google Drive, `[10x23]Generative AI - Project Documants/Final-M1/adapter/`
(https://drive.google.com/drive/folders/1DYFJVo3YpP6ctRyAkPd17teZ9qyGaCA-), downloaded from the Kaggle Output `adapters/M1/`.

## Run (Kaggle, Dec 1)
- GPU T4 x2, 4-bit NF4 base, fp16 compute; LoRA r=16/alpha=32/dropout 0.05 on q,k,v,o,gate,up,down (40.4M trainable, 0.53%)
- effective batch 16, lr 2e-4 cosine, 3% warm-up, paged AdamW 8-bit, seed 0
- 100 steps = 1.59 epochs (63 steps/epoch), 1,000 examples, 0 dropped, median 539 tokens
- 82.3 min training (49.4 s/step)
- loss 0.465 (step 5) -> 0.061 (step 100), mean 0.118. Low loss is expected: CAD-Coder was trained on `train_high`.

Training prompts use the train file's code-only format; evaluation uses the test-time CoT prompt (same for B1).
Check IR and the `<think>` rate after eval.

## Test-set results

Generations: `m1_test1000.jsonl` (+ `.meta.json`), same 1,000 test prompts as B0 (seed 0, T = 0.7, top_p = 0.7,
4,096 tokens, vLLM fp16, Kaggle 2×T4, tensor-parallel 2), made with `code/lora_eval_kaggle.ipynb`
(57 min generation, 612 tokens/response on average vs 577 for B0).
Scoring: `execute.py` + `evaluate.py --fab` (checker v2) on the same 985 GT-valid prompts as B0 and M2_repair:
`per_sample_M1.csv`, `summary_M1.json`, `replication_M1.md`. Print-study STLs: `print_study/stl/M1/`.

**Code extraction.** 934 of 1,000 M1 responses open a ```` ```python ```` block and end (EOS) without the closing
fence, which is how the `train_high` SFT targets end. `common.extract_code` needs the closing fence, so
the code was re-extracted with `code/reextract_lenient.py` (text after the opening fence). It returns
exactly the same code as `extract_code` on all 1,000 B0 responses, so B0 is unaffected. The other 66
responses stop after `</think>`-less reasoning with no code at all; they count as invalid.

| Metric (985 prompts whose GT executes) | B0 | M1 | M2_repair |
|---|---|---|---|
| IR % | 0.91 | **8.22** | 0.71 |
| Printable without supports %, all prompts | 89.1 | 82.1 | 89.4 |
| Printable without supports %, of valid outputs | 90.0 | 89.5 | |
| Printable with supports %, all prompts | 93.3 | 86.1 | 93.4 |
| Thin-wall / floating / overhang failures, % of valid | 5.84 / 3.18 / 2.05 | 6.19 / 3.54 / 1.88 | 5.93 / 2.97 / 2.04 |
| Median CD ×10³ [95% CI] | 6.95 [3.6, 14.6] | 4.68 [1.9, 9.8] | 8.31 |
| Median centered CD ×10³ | 4.06 | 1.81 | |
| Stated dimensions within 5% (single-part prompts valid for both, n = 427) | 13 (3.0%) | **257 (60.2%)** | |
| Printable w/o supports %, low / mid / high complexity | 92.8 / 93.3 / 79.9 | 87.5 / 86.3 / 71.0 | 93.4 / 93.8 / 79.5 |

Paired, prompt by prompt:
- **Printability does not change when M1 produces code.** On the 897 prompts valid for both, 15 went
  fail -> pass and 19 pass -> fail (exact McNemar p = 0.61); thin-wall failures 57 (B0) vs 56 (M1).
  The lower all-prompt rate (82.1%) comes entirely from the higher IR (pass -> fail 89 vs 20 when invalid
  outputs count as failures; p < 1e-10).
- **CD:** paired median difference 0.000 (Wilcoxon p = 0.09); no generated program is identical to B0's.
- **Dimensions improve a lot:** B0 applies the sketch scale twice (parts ~0.75x the stated size; median
  dimension error 0.25). M1 matches the stated dimensions within 5% on 60% of single-part prompts
  (median error 0.0002). B1 shows the same gain (67%), so it comes from SFT on GT code, not from the
  printability filter.
- **Print study:** checker verdicts on the 8 pre-registered prompts are the same as B0's
  (P1, P2, P4, P7 fail; P3, P5, P6, P8 pass), consistent with printability being fixed by the prompt.

Summary: filtering the SFT data for printability does not make outputs more printable (as the M2
sampling finding predicts; vs B1 on 893 jointly valid prompts: 12 fail -> pass, 19 pass -> fail, p = 0.28). SFT on code-only targets costs format robustness under the CoT prompt
(IR 0.9% -> 8.2%) but fixes most of B0's double-scaling error.
