#!/usr/bin/env bash
# Wait for the isolated smoke run, verify resume semantics, then run the 20-draw pilot.
set -euo pipefail
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$BASE_DIR/../.." && pwd)"
PY="$PROJECT_DIR/.day6_venv/bin/python"
STATUS="$BASE_DIR/PAIRWISE_PERMUTATION/permutations/P0001/status.json"
until [[ -f "$STATUS" ]] && [[ $("$PY" -c "import json; print(json.load(open('$STATUS'))['status'])") == COMPLETE ]]; do
  sleep 30
done
# This must print SKIP: it is the explicit completed-result/resume verification.
"$PY" "$BASE_DIR/run_pairwise_rating_permutations.py" --start 1 --end 1 --target 999
"$PY" "$BASE_DIR/run_pairwise_rating_permutations.py" --start 2 --end 21 --target 999
"$PY" "$BASE_DIR/analyze_pairwise_rating_permutations.py"
