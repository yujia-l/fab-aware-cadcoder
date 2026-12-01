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

## Next
`code/lora_eval_kaggle.ipynb` (adapter uploaded as a Kaggle Dataset) -> `M1_test1000.jsonl` (same 1,000 test prompts, seed 0),
then execute + checker v2 + print STLs on CPU; results go in this folder.
