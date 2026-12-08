import os
for k in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
):
    os.environ.setdefault(k, "1")

import sys
import csv
import json
import argparse
import traceback
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from run_day7_full_loso import PATHS, DIMS, predict, metric
from prediction_aggregation import aggregate_window_predictions_to_trial

META_PATH = ROOT / "pipeline_outputs/SAM40_WINDOW_METADATA.csv"
OUT_ROOT = ROOT / "supplementary_experiments/trial_nested_validation/full_loso"

SEED = 42
C_VALUES = [0.01, 0.1, 1.0, 10.0]
N_SPLITS = 5


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_window_rows(indices, predictions, scores, metadata):
    rows = []
    for idx, pred, score in zip(indices, predictions, scores):
        m = metadata[idx]
        rows.append({
            "subject_id": int(m["subject_id"]),
            "task": m["task"],
            "trial": int(m["trial"]),
            "trial_id": m["trial_id"],
            "true_label": int(m["task_label"]),
            "predicted_label": int(pred),
            "decision_score": float(score),
            "probability": ""
        })
    return rows


def validate_trial_rows(rows):
    groups = {}
    for r in rows:
        key = (r["subject_id"], r["task"], r["trial"])
        groups.setdefault(key, []).append(r)

    for key, items in groups.items():
        if len(items) != 11:
            raise ValueError(f"{key}: expected 11 windows, got {len(items)}")
        if len({x["true_label"] for x in items}) != 1:
            raise ValueError(f"Inconsistent labels within trial: {key}")

    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-subject", type=int, default=1)
    parser.add_argument(
        "--representation",
        choices=["time", "frequency", "time_frequency"],
        default="time"
    )
    parser.add_argument(
        "--setting", choices=["raw", "pca64"], default="raw"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.outer_subject <= 40:
        parser.error("outer subject must be between 1 and 40")

    tag = (
        f"S{args.outer_subject:02d}_"
        f"{args.representation}_svm_{args.setting}"
    )
    out = OUT_ROOT / tag

    if out.exists() and any(out.iterdir()) and not args.overwrite:
        parser.error(
            f"Output already exists: {out}. "
            "Use --overwrite only if you intend to replace it."
        )

    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"

    status_path.write_text(json.dumps({
        "status": "RUNNING",
        "experiment": tag
    }, indent=2))

    try:
        print("========== LOAD DATA ==========", flush=True)

        with META_PATH.open(encoding="utf-8") as f:
            metadata = list(csv.DictReader(f))

        groups = np.array([
            int(r["subject_id"]) for r in metadata
        ])
        y = np.array([
            int(r["task_label"]) for r in metadata
        ])

        with np.load(PATHS[args.representation]) as z:
            X = z["X"]
            window_ids = z["window_id"].tolist()

        assert X.shape == (
            5280, DIMS[args.representation]
        )
        assert window_ids == [r["window_id"] for r in metadata]
        assert len(set(groups)) == 40

        test_mask = groups == args.outer_subject
        train_mask = ~test_mask

        X_train = X[train_mask]
        y_train = y[train_mask]
        g_train = groups[train_mask]

        X_test = X[test_mask]
        y_test = y[test_mask]

        test_indices = np.flatnonzero(test_mask)

        assert len(test_indices) == 132
        assert len(set(g_train)) == 39
        assert args.outer_subject not in set(g_train)

        print(
            f"Outer test: S{args.outer_subject:02d}; "
            f"training subjects: {len(set(g_train))}",
            flush=True
        )

        print("========== TRIAL-LEVEL INNER CV ==========")

        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED
        )

        fold_records = []
        candidate_records = []
        all_validation_trials = {}

        for C in C_VALUES:
            print(f"\nTesting C={C}", flush=True)

            fold_scores = []
            fold_window_scores = []
            candidate_trials = []

            for fold, (tr, va) in enumerate(
                splitter.split(X_train, y_train, g_train), 1
            ):
                train_subjects = set(g_train[tr])
                val_subjects = set(g_train[va])

                assert not train_subjects & val_subjects
                assert args.outer_subject not in train_subjects
                assert args.outer_subject not in val_subjects

                q, scores, _, _, _ = predict(
                    "svm",
                    args.setting,
                    C,
                    X_train[tr],
                    y_train[tr],
                    X_train[va]
                )

                val_indices = np.flatnonzero(train_mask)[va]

                window_rows = make_window_rows(
                    val_indices, q, scores, metadata
                )

                validate_trial_rows(window_rows)

                trial_rows = aggregate_window_predictions_to_trial(
                    window_rows
                )

                assert len(trial_rows) == len(
                    set(g_train[va])
                ) * 12

                # Equal-weight subject-level Trial Macro-F1.
                subject_f1_values = []

                for sid in sorted({
                    int(r["subject_id"]) for r in trial_rows
                }):
                    subject_trials = [
                        r for r in trial_rows
                        if int(r["subject_id"]) == sid
                    ]

                    assert len(subject_trials) == 12

                    ys = np.array([
                        int(r["true_label"])
                        for r in subject_trials
                    ])
                    ps = np.array([
                        int(r["predicted_label"])
                        for r in subject_trials
                    ])

                    score = f1_score(
                        ys, ps,
                        average="macro",
                        labels=[0, 1],
                        zero_division=0
                    )
                    subject_f1_values.append(float(score))

                assert len(subject_f1_values) == len(val_subjects)

                fold_subject_mean_f1 = float(
                    np.mean(subject_f1_values)
                )

                window_f1 = f1_score(
                    y_train[va], q,
                    average="macro", zero_division=0
                )

                fold_scores.append(fold_subject_mean_f1)
                fold_window_scores.append(float(window_f1))

                fold_records.append({
                    "C": C,
                    "fold": fold,
                    "train_subjects": len(train_subjects),
                    "validation_subjects": len(val_subjects),
                    "validation_trials": len(trial_rows),
                    "window_macro_f1": window_f1,
                    "subject_mean_trial_macro_f1": fold_subject_mean_f1,
                    "subject_overlap": len(
                        train_subjects & val_subjects
                    ),
                    "outer_test_in_inner": False,
                    "status": "PASS"
                })

                for r in trial_rows:
                    key = (
                        r["subject_id"], r["task"], r["trial"]
                    )
                    if key in all_validation_trials.setdefault(C, {}):
                        raise ValueError(
                            f"Duplicate OOF trial: {key}"
                        )
                    all_validation_trials[C][key] = r

                print(
                    f"C={C:<5} Fold={fold} "
                    f"Subjects={len(val_subjects)} "
                    f"Trials={len(trial_rows)} "
                    f"Window-F1={window_f1:.4f} "
                    f"Subject-mean Trial-F1={fold_subject_mean_f1:.4f}",
                    flush=True
                )

            pooled = list(all_validation_trials[C].values())

            # Each validation subject has exactly 12 out-of-fold trials.
            subject_oof_scores = []

            for sid in sorted({
                int(r["subject_id"]) for r in pooled
            }):
                subject_trials = [
                    r for r in pooled
                    if int(r["subject_id"]) == sid
                ]

                assert len(subject_trials) == 12

                ys = [
                    int(r["true_label"])
                    for r in subject_trials
                ]
                ps = [
                    int(r["predicted_label"])
                    for r in subject_trials
                ]

                score = f1_score(
                    ys, ps,
                    average="macro",
                    labels=[0, 1],
                    zero_division=0
                )
                subject_oof_scores.append(float(score))

            assert len(subject_oof_scores) == 39
            assert len(pooled) == 39 * 12

            pooled_f1 = f1_score(
                [r["true_label"] for r in pooled],
                [r["predicted_label"] for r in pooled],
                average="macro",
                zero_division=0
            )

            candidate_records.append({
                "C": C,
                "subject_mean_trial_macro_f1": float(
                    np.mean(subject_oof_scores)
                ),
                "sd_subject_trial_macro_f1": float(
                    np.std(subject_oof_scores, ddof=1)
                ),
                "sd_fold_subject_mean_f1": float(
                    np.std(fold_scores, ddof=1)
                ),
                "pooled_trial_macro_f1": float(pooled_f1),
                "mean_window_macro_f1": float(
                    np.mean(fold_window_scores)
                ),
                "validation_subjects": len(subject_oof_scores),
                "validation_trials": len(pooled)
            })

        expected_oof = 39 * 12

        for C in C_VALUES:
            assert len(all_validation_trials[C]) == expected_oof

        # Primary selection: equal-weight subject-level OOF Trial Macro-F1.
        # Ties are resolved in favor of smaller C.
        selected = sorted(
            candidate_records,
            key=lambda r: (
                -r["subject_mean_trial_macro_f1"], r["C"]
            )
        )[0]

        best_C = selected["C"]

        for r in candidate_records:
            r["selected"] = r["C"] == best_C

        print("\n========== C SELECTION ==========")
        for r in candidate_records:
            print(r)

        print(f"\nSelected C = {best_C}", flush=True)

        print("\n========== OUTER TEST ==========")

        q, scores, _, _, warning = predict(
            "svm",
            args.setting,
            best_C,
            X_train,
            y_train,
            X_test
        )

        window_rows = make_window_rows(
            test_indices, q, scores, metadata
        )

        validate_trial_rows(window_rows)

        trial_rows = aggregate_window_predictions_to_trial(
            window_rows
        )

        assert len(trial_rows) == 12

        window_metrics = metric(y_test, q, scores)

        trial_metrics = metric(
            np.array([r["true_label"] for r in trial_rows]),
            np.array([r["predicted_label"] for r in trial_rows]),
            np.array([r["aggregation_value"] for r in trial_rows])
        )

        write_csv(out / "inner_cv_fold_metrics.csv", fold_records)
        write_csv(
            out / "inner_cv_candidate_summary.csv",
            candidate_records
        )
        write_csv(out / "outer_window_predictions.csv", window_rows)
        write_csv(out / "outer_trial_predictions.csv", trial_rows)

        write_csv(out / "outer_metrics.csv", [{
            "outer_subject": args.outer_subject,
            "representation": args.representation,
            "classifier": "svm",
            "setting": args.setting,
            "selected_C": best_C,
            **{
                f"window_{k}": v
                for k, v in window_metrics.items()
            },
            **{
                f"trial_{k}": v
                for k, v in trial_metrics.items()
            }
        }])

        audit = {
            "status": "PASS",
            "outer_subject": args.outer_subject,
            "training_subjects": 39,
            "outer_test_windows": len(window_rows),
            "outer_test_trials": len(trial_rows),
            "inner_splits": N_SPLITS,
            "inner_candidates": len(C_VALUES),
            "inner_fold_records": len(fold_records),
            "inner_oof_trials_per_candidate": expected_oof,
            "selected_C": best_C,
            "selection_metric": "mean_oof_subject_trial_macro_f1",
            "outer_test_used_for_selection": False,
            "train_validation_subject_overlap": False,
            "convergence_warning": warning,
            "validation": "PASS"
        }

        (out / "audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False)
        )

        status_path.write_text(json.dumps({
            "status": "COMPLETE",
            "experiment": tag
        }, indent=2))

        print("\n========== FINAL RESULT ==========")
        print("Selected C:", best_C)
        print("Window Macro-F1:", window_metrics["macro_f1"])
        print("Trial Macro-F1:", trial_metrics["macro_f1"])
        print("Output:", out)
        print("NESTED LOSO PASS", flush=True)

    except Exception as exc:
        status_path.write_text(json.dumps({
            "status": "FAILED",
            "error": repr(exc),
            "traceback": traceback.format_exc()
        }, indent=2, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
