#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
n=0
for s in 1 20 40; do for r in time frequency time_frequency; do for spec in 'svm raw' 'svm pca64' 'rf raw'; do
  n=$((n+1)); read -r c q <<< "$spec"; echo "[$n/27] S$(printf '%02d' "$s") $r $c $q START"
  ./.day6_venv/bin/python src/run_day6_dryrun.py --outer-subject "$s" --representation "$r" --classifier "$c" --setting "$q" --resume || { echo "[$n/27] FAILED"; exit 1; }
  echo "[$n/27] COMPLETE"
done; done; done
./.day6_venv/bin/python src/merge_day6_results.py
