#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"; n=0
for s in $(seq 1 40); do for r in time frequency time_frequency; do for x in 'svm raw' 'svm pca64' 'rf raw'; do
 n=$((n+1)); read -r c q <<< "$x"; echo "[$(printf '%03d' "$n")/360] S$(printf '%02d' "$s") $r $c $q START"
 ./.day6_venv/bin/python src/run_day7_full_loso.py --outer-subject "$s" --representation "$r" --classifier "$c" --setting "$q" --resume || { echo "FAILED: $n"; exit 1; }
 echo "[$(printf '%03d' "$n")/360] COMPLETE"
done; done; done
./.day6_venv/bin/python src/merge_day7_results.py
