# Shared QLoRA training (SFT + DPO)

Put the shared notebook / `qlora_train.py` here. One config for all models; only the data file changes.

Data files (jsonl, one example per line):
- SFT: `{"prompt": <user message>, "completion": <assistant response>}`
  (CAD-Coder's own `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` also works)
- DPO: `{"prompt": <user message>, "chosen": <response>, "rejected": <response>}`

`prompt` is the raw user message (no template); the script adds the ChatML wrapper and `<|im_end|>`.
Other keys (e.g. `"meta"`) are ignored.
