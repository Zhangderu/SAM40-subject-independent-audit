#!/usr/bin/env bash
set -u

cd /home/administrator/projects/SAM40 || exit 1
source .venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

WORKER="$1"
START="$2"
END="$3"

SCRIPT="src/run_day7_full_loso_c_sensitivity_v2.py"
OUT="classification_outputs/day7_full_loso_c_sensitivity_v2/partials"

echo "WORKER $WORKER START: S$START-S$END"

for sid in $(seq "$START" "$END"); do
    for rep in time frequency time_frequency; do

        tag=$(printf "S%02d_%s_svm_raw" "$sid" "$rep")
        status="$OUT/${tag}_status.json"

        if [[ -f "$status" ]]; then
            state=$(python -c \
              'import json,sys; print(json.load(open(sys.argv[1])).get("status","ERROR"))' \
              "$status" 2>/dev/null || echo ERROR)

            if [[ "$state" == "COMPLETE" ]]; then
                echo "SKIP $tag: already complete"
                continue
            fi
        fi

        echo "START $tag"

        if python "$SCRIPT" \
            --outer-subject "$sid" \
            --representation "$rep" \
            --resume; then
            echo "COMPLETE $tag"
        else
            rc=$?
            echo "FAILED $tag exit=$rc"
            exit "$rc"
        fi

    done
done

echo "WORKER $WORKER FINISHED"
