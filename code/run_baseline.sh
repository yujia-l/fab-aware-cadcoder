#!/usr/bin/env bash
# B0 replication: CAD-Coder released checkpoint on a fixed random subset of the official test set.
# Usage: bash run_baseline.sh [N]      (N = number of test prompts, default 1000; use 8046 for full set)
set -euo pipefail
N=${1:-1000}
DATA=data/cad_data_test_cot.json
RUN=runs/b0_test${N}.jsonl
WORK=work/test${N}/b0

# 0) data (only the test file, ~tens of MB)
[ -f "$DATA" ] || huggingface-cli download gudo7208/CAD-Coder cad_data_test_cot.json \
    --repo-type dataset --local-dir data

# 1) GPU: generation with the official sampling settings (T=0.7, top_p=0.7, 4096 tokens)
conda run -n cadcoder-gen python run_inference.py --data "$DATA" --out "$RUN" --n "$N" --seed 0

# 2) CPU: execute GT + predictions (30 s timeout, 4 GB cap per script)
conda run -n cadcoder-eval python execute.py --data "$DATA" --preds "$RUN" --work "$WORK"

# 3) CPU: CD / IR / IoU (Text2CAD protocol) + printability checks
conda run -n cadcoder-eval python evaluate.py --data "$DATA" --preds "$RUN" --work "$WORK" \
    --name B0 --fab --fab_gt

echo "replication table: $WORK/eval/replication_B0.md"
