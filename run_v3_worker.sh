#!/usr/bin/env bash

set -u

START=$1
END=$2
NAME=$3

ROOT="/home/administrator/projects/SAM40"
cd "$ROOT"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

LOG="classification_outputs/day7_trial_inner_loso/logs"

for sid in $(seq "$START" "$END"); do
    for rep in time frequency time_frequency; do
        for setting in raw pca64; do

            echo "START S${sid}_${rep}_${setting}"

            if python src/run_day7_trial_inner_loso.py \
                --outer-subject "$sid" \
                --representation "$rep" \
                --setting "$setting" \
                --resume; then

                echo "FINISHED S${sid}_${rep}_${setting}"
            else
                echo "FAILED S${sid}_${rep}_${setting}" \
                    | tee -a "$LOG/${NAME}_failures.log"
            fi

        done
    done
done

echo "WORKER $NAME FINISHED"
