# Shared QLoRA training (SFT + DPO)

Put the shared notebook / `qlora_train.py` here. One config for all models; only the data file changes.

Data files (jsonl, one example per line):
- SFT: `{"prompt": <user message>, "completion": <assistant response>}`
  (CAD-Coder's own `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` also works)
- DPO: `{"prompt": <user message>, "chosen": <response>, "rejected": <response>}`

`prompt` is the raw user message (no template); the script adds the ChatML wrapper and `<|im_end|>`.
Other keys (e.g. `"meta"`) are ignored.

B1/M1 files: `code/build_training_sets.py` -> `data/matched_v2/{b1,m1}_train_1000.jsonl`.
M2_repair pairs: `code/build_repair_pairs.py` -> `m2_repair_dpo_pairs.jsonl` (378 pairs; train with
`MODE="dpo"`, `NAME="M2_repair"`, `MAX_STEPS=48`). The original sampled M2 pairs
(`code/build_dpo_pairs.py pairs` -> `m2_dpo_pairs.jsonl`) are only 32 pairs; see `code/README.md`.

## Files
- `qlora_train.py`: the trainer (SFT and DPO). All shared settings are fixed here: 4-bit NF4 base
  (B0 = `gudo7208/CAD-Coder`), LoRA r=16 / alpha=32 on q,k,v,o,gate,up,down, effective batch 16,
  cosine schedule, seed 0. SFT lr 2e-4; DPO lr 2e-5, beta=0.1, reference = B0 (adapter disabled).
- `qlora_train_kaggle.ipynb`: Kaggle notebook (GPU T4 x2) with the trainer inlined. Set `MODE`,
  `NAME`, `DATA_FILE`, `MAX_STEPS` and run. Generated, do not edit by hand.
- `make_notebook.py`: rebuilds the notebook from `qlora_train.py`. Run `python training/make_notebook.py`
  after every change to the trainer and commit both.

## Run
1. Timing: `MAX_STEPS = 20`, Run All; the last cell prints seconds/step.
2. Real run: same `MAX_STEPS` for B1 and M1 (1,000 examples / batch 16 = 63 steps per epoch),
   Save & Run All (Commit). Adapter + checkpoints + `train_log.jsonl` + `run_config.json` land in
   `/kaggle/working/adapters/<NAME>/`.

Outside Kaggle: `python training/qlora_train.py --mode sft --data m1_sft.jsonl --name M1 --max_steps 63`
(plain `python`, not torchrun).
