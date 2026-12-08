#!/usr/bin/env bash
set -euo pipefail

# Run from the SAM40 project root in WSL.
PROJECT_ROOT="/mnt/c/Users/zhang/Desktop/SAM40"
RUNNER="$PROJECT_ROOT/supplementary_experiments/trial_nested_validation/train_pairwise_protocol_comparison.py"

cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/.day6_venv/bin/activate"

echo "===== 1/3: FROZEN SPLIT PREFLIGHT ====="
python "$RUNNER" --mode preflight

echo "===== 2/3: 18-CONFIGURATION SMOKE TRAINING ====="
python "$RUNNER" --mode smoke

echo "===== 3/3: RESUMABLE FULL TRAINING ====="
python "$RUNNER" --mode full

echo "===== ALL TRAINING COMPLETE ====="
