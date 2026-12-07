# M4: SFT with printing rules (SFTc)

QLoRA SFT on top of B0 that teaches the model to follow a print constraint written in the prompt, then
evaluated **with** the numeric constraint in every test prompt (same prompts as M3).
Poster name: **M4 · SFT with printing rules**.

## Training data (`sftc_train.jsonl`, 836 examples)
Built by `code/build_sftc.py` from B0's k=8 training samples (`runs/m2_train_k8.jsonl`), the M2_repair
pairs (`results/M2_repair/m2_repair_dpo_pairs.jsonl`) and `plan.json` (which samples go in each part).
All responses are B0's own CoT outputs, so the output format does not change.

| Part | Prompt | Response | n |
|---|---|---|---|
| A | description + constraint, B0 sample fails (thin wall) | rule-repaired response | 278 |
| B | description + constraint, B0 sample already printable | original response | 278 |
| C | description only | original response (141 failing + 139 passing) | 280 |

The constraint is `generic` or `numeric` (50/50; numeric uses the longest dimension stated in the
description, `code/desc_dims.py`). Constrained examples get one extra reasoning step before `</think>`
("7. Print constraint check": what was thickened, or that nothing needed changing).

```bash
python code/build_sftc.py --k8 runs/m2_train_k8.jsonl --pairs results/M2_repair/m2_repair_dpo_pairs.jsonl \
    --plan results/M4_sftc/plan.json --out sftc_train.jsonl     # byte-identical to the file here
```

## Training
`training/sftc_train_kaggle.ipynb`: the shared trainer (`training/qlora_train.py`), `MODE = "sft"`, same
settings as B1/M1: 100 steps (1.92 epochs), lr 2e-4, LoRA r 16 / alpha 32, effective batch 16, max length
3,072 (825 examples used, 11 dropped as too long), NF4 4-bit, 147.6 min on Kaggle 2×T4.
Loss 0.27 -> 0.06. `run_config.json`, `train_log.jsonl` are the trainer's own outputs.
The adapter is not in git; it is the output of the Kaggle notebook `yujialiu6/sft-constraint` (`adapters/SFTc/`).

## Evaluation
`code/full_constraint_kaggle.ipynb` with `NAME = "SFTc"`, `LORA_DIR = "auto"`: same 1,000 prompts and
sampling as B0, each with the numeric constraint. Files: `m4_test1000.jsonl` (+ `.meta.json`),
`per_sample_M4.csv`, `summary_M4.json`, `replication_M4.md`.

## Result (985 prompts whose GT executes)

| | B0 | M3 | M4 |
|---|---|---|---|
| IR % | 0.91 | 1.83 | 1.02 |
| Printable w/o supports %, valid outputs | 90.0 | 90.7 | 91.1 |
| Printable w/o supports %, all prompts | 89.1 | 89.0 | 90.2 |
| Printable with supports %, all prompts | 93.3 | 92.5 | 94.8 |
| Thin wall / floating / overhang, % of valid | 5.84 / 3.18 / 2.05 | 5.79 / 2.69 / 1.96 | 4.21 / 3.28 / 2.67 |
| Median CD ×10³ | 6.95 | 7.86 | 8.78 |

Paired vs B0 (prompts valid for both, n = 970): 27 fail -> pass, 17 pass -> fail (exact McNemar p = 0.17).
Thin-wall failures drop by about a quarter; floating bodies and overhangs do not, since training only
contained thin-wall repairs.
