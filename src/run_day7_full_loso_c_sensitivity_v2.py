"""SAM40: V2-compatible SVM RAW C-grid sensitivity experiment."""

import os

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[k] = "1"

import argparse
import csv
import json
import time
import traceback
import warnings
from pathlib import Path
from collections import Counter

import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning

from model_metrics import binary_metrics
from prediction_aggregation import aggregate_window_predictions_to_trial


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "classification_outputs/day7_full_loso_c_sensitivity_v2"
PART = OUT / "partials"

PATHS = {
    "time": ROOT / "representation_outputs/time_domain/SAM40_TIME_FEATURES.npz",
    "frequency": ROOT / "representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz",
    "time_frequency": ROOT / "representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz",
}

DIMS = {
    "time": 576,
    "frequency": 512,
    "time_frequency": 640,
}

C_GRID = (0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)

PROTOCOL = "V2_C_SENSITIVITY_V2"


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def metric(y, pred, score):
    result = binary_metrics(y, pred, score)
    result["auroc"] = float(roc_auc_score(y, score))
    return result


def predict(C, X, y, Z):
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)
    Z_scaled = scaler.transform(Z)

    model = LinearSVC(
        C=float(C),
        class_weight="balanced",
        max_iter=10000,
        random_state=42
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_scaled, y)

    scores = model.decision_function(Z_scaled)
    predictions = (scores >= 0).astype(int)

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    return predictions, scores, convergence_warning


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--outer-subject",
        type=int,
        required=True
    )

    parser.add_argument(
        "--representation",
        choices=list(PATHS),
        required=True
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    if not 1 <= args.outer_subject <= 40:
        parser.error("outer subject must be 1..40")

    tag = f"S{args.outer_subject:02d}_{args.representation}_svm_raw"

    status_path = PART / f"{tag}_status.json"

    required_files = [
        PART / f"{tag}_metrics.csv",
        PART / f"{tag}_window_predictions.csv",
        PART / f"{tag}_trial_predictions.csv",
        PART / f"{tag}_inner_cv_scores.csv",
        PART / f"{tag}_c_selection.csv",
        PART / f"{tag}_audit.json",
    ]

    if status_path.exists():

        if not args.resume:
            parser.error(
                "Existing status found. Use --resume."
            )

        try:
            previous = json.loads(status_path.read_text())

            if (
                previous.get("status") == "COMPLETE"
                and all(f.exists() for f in required_files)
            ):
                print(f"SKIP_ALREADY_COMPLETE {tag}", flush=True)
                return

        except Exception:
            print("Previous status invalid; restarting.", flush=True)

    PART.mkdir(parents=True, exist_ok=True)

    atomic_json(status_path, {
        "status": "RUNNING",
        "protocol_version": PROTOCOL,
        "outer_subject": args.outer_subject,
        "representation": args.representation,
        "C_grid": list(C_GRID),
        "started_at": time.time()
    })

    try:

        # ----------------------------------
        # 1. Load and validate real data
        # ----------------------------------

        metadata_path = ROOT / "pipeline_outputs/SAM40_WINDOW_METADATA.csv"

        with metadata_path.open(encoding="utf-8") as f:
            M = list(csv.DictReader(f))

        g = np.array(
            [int(r["subject_id"]) for r in M]
        )

        y = np.array(
            [int(r["task_label"]) for r in M]
        )

        test_mask = g == args.outer_subject
        train_mask = ~test_mask

        with np.load(PATHS[args.representation]) as z:

            X = z["X"]
            window_ids = z["window_id"].tolist()

            assert X.shape == (5280, DIMS[args.representation])
            assert window_ids == [r["window_id"] for r in M]

        assert len(M) == 5280
        assert test_mask.sum() == 132
        assert len(set(g[train_mask])) == 39

        X_dev = X[train_mask]
        y_dev = y[train_mask]
        g_dev = g[train_mask]

        # ----------------------------------
        # 2. Freeze the original V2 splits
        # ----------------------------------

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        splits = list(
            splitter.split(X_dev, y_dev, g_dev)
        )

        assert len(splits) == 5

        validation_coverage = Counter()
        split_records = []

        for fold, (train_idx, val_idx) in enumerate(splits, 1):

            train_subjects = sorted(
                set(g_dev[train_idx].tolist())
            )

            val_subjects = sorted(
                set(g_dev[val_idx].tolist())
            )

            assert not set(train_subjects) & set(val_subjects)
            assert args.outer_subject not in train_subjects
            assert args.outer_subject not in val_subjects

            for sid in val_subjects:
                validation_coverage[sid] += 1

            split_records.append({
                "fold": fold,
                "train_subjects": train_subjects,
                "validation_subjects": val_subjects,
                "train_windows": len(train_idx),
                "validation_windows": len(val_idx),
                "subject_overlap": 0,
                "outer_test_subject_excluded": True
            })

        expected_subjects = set(g_dev.tolist())

        assert set(validation_coverage) == expected_subjects
        assert all(v == 1 for v in validation_coverage.values())

        print(
            f"START {tag}: 39 development subjects, "
            f"5 frozen inner folds",
            flush=True
        )

        # ----------------------------------
        # 3. Seven-value C sensitivity search
        # ----------------------------------

        c_summary = []
        inner_rows = []
        audit = []

        for C in C_GRID:

            fold_scores = []

            for fold, (train_idx, val_idx) in enumerate(splits, 1):

                print(
                    f"{tag} C={C:g} fold={fold}/5 START",
                    flush=True
                )

                pred, score, convergence = predict(
                    C,
                    X_dev[train_idx],
                    y_dev[train_idx],
                    X_dev[val_idx]
                )

                result = metric(
                    y_dev[val_idx],
                    pred,
                    score
                )

                fold_f1 = float(result["macro_f1"])
                fold_scores.append(fold_f1)

                inner_rows.append({
                    "outer_subject": args.outer_subject,
                    "representation": args.representation,
                    "C": C,
                    "fold": fold,
                    "validation_macro_f1": fold_f1,
                    "validation_windows": len(val_idx),
                    "validation_subjects": ";".join(
                        map(str, sorted(set(g_dev[val_idx].tolist())))
                    ),
                    "convergence_warning": convergence
                })

                audit.append({
                    "stage": f"inner_C{C:g}_fold{fold}",
                    "pass": True,
                    "train_validation_subject_overlap": 0,
                    "outer_test_subject_in_fit": False,
                    "convergence_warning": convergence
                })

                print(
                    f"{tag} C={C:g} fold={fold}/5 "
                    f"COMPLETE macro_f1={fold_f1:.6f}",
                    flush=True
                )

            mean_f1 = float(np.mean(fold_scores))

            c_summary.append({
                "C": C,
                "mean_inner_macro_f1": mean_f1,
                "fold_scores": fold_scores
            })

            print(
                f"{tag} C={C:g} "
                f"MEAN_MACRO_F1={mean_f1:.6f}",
                flush=True
            )

        # Preserve V2 tie-breaking: prefer smaller C.
        selected = sorted(
            c_summary,
            key=lambda r: (
                -r["mean_inner_macro_f1"],
                r["C"]
            )
        )[0]

        selected_C = float(selected["C"])
        selected_mean = float(selected["mean_inner_macro_f1"])

        print(
            f"{tag} SELECTED_C={selected_C:g} "
            f"MEAN={selected_mean:.6f}",
            flush=True
        )

        # ----------------------------------
        # 4. Outer LOSO fit
        # ----------------------------------

        pred, score, convergence = predict(
            selected_C,
            X_dev,
            y_dev,
            X[test_mask]
        )

        audit.append({
            "stage": "outer_fit",
            "pass": True,
            "train_subject_count": 39,
            "test_subject_count": 1,
            "test_subject_in_fit": False,
            "scaler_test_leakage": False,
            "model_test_leakage": False,
            "convergence_warning": convergence
        })

        test_metadata = [
            row for row, keep in zip(M, test_mask)
            if keep
        ]

        W = []

        for row, prediction, value in zip(
            test_metadata, pred, score
        ):

            W.append({
                "outer_subject": f"S{args.outer_subject:02d}",
                "representation": args.representation,
                "classifier": "svm",
                "setting": "raw",
                "subject_id": row["subject_id"],
                "task": row["task"],
                "trial": row["trial"],
                "trial_id": row["trial_id"],
                "window_id": row["window_id"],
                "true_label": int(row["task_label"]),
                "predicted_label": int(prediction),
                "decision_score": float(value),
                "probability": ""
            })

        T = aggregate_window_predictions_to_trial(W)

        assert len(W) == 132
        assert len(T) == 12
        assert all(r["n_windows"] == 11 for r in T)

        wm = metric(
            y[test_mask],
            pred,
            score
        )

        trial_y = np.array([
            r["true_label"] for r in T
        ])

        trial_pred = np.array([
            r["predicted_label"] for r in T
        ])

        trial_score = np.array([
            r["aggregation_value"] for r in T
        ])

        tm = metric(
            trial_y,
            trial_pred,
            trial_score
        )

        # ----------------------------------
        # 5. Save all independent outputs
        # ----------------------------------

        metrics_row = {
            "outer_subject": f"S{args.outer_subject:02d}",
            "representation": args.representation,
            "classifier": "svm",
            "setting": "raw",
            "protocol_version": PROTOCOL,
            "selected_C": selected_C,
            "inner_selection_metric": "mean_5fold_macro_f1",
            "inner_selection_mean": selected_mean,
            "C_grid": ";".join(map(str, C_GRID)),
            "status": "COMPLETE"
        }

        metrics_row.update({
            f"window_{k}": v for k, v in wm.items()
        })

        metrics_row.update({
            f"trial_{k}": v for k, v in tm.items()
        })

        write_csv(
            PART / f"{tag}_metrics.csv",
            [metrics_row]
        )

        write_csv(
            PART / f"{tag}_window_predictions.csv",
            W
        )

        write_csv(
            PART / f"{tag}_trial_predictions.csv",
            T
        )

        write_csv(
            PART / f"{tag}_inner_cv_scores.csv",
            inner_rows
        )

        selection_rows = []

        for item in c_summary:
            selection_rows.append({
                "C": item["C"],
                "mean_inner_macro_f1": item["mean_inner_macro_f1"],
                "selected": item["C"] == selected_C
            })

        write_csv(
            PART / f"{tag}_c_selection.csv",
            selection_rows
        )

        atomic_json(
            PART / f"{tag}_audit.json",
            {
                "pass": True,
                "protocol_version": PROTOCOL,
                "outer_test_subject": args.outer_subject,
                "train_subject_count": 39,
                "test_windows": 132,
                "test_trials": 12,
                "windows_per_trial": 11,
                "inner_folds": split_records,
                "validation_subject_coverage": {
                    str(k): v
                    for k, v in validation_coverage.items()
                },
                "C_grid": list(C_GRID),
                "selected_C": selected_C,
                "inner_fit_count": len(inner_rows),
                "audits": audit
            }
        )

        atomic_json(status_path, {
            "status": "COMPLETE",
            "protocol_version": PROTOCOL,
            "outer_subject": args.outer_subject,
            "representation": args.representation,
            "selected_C": selected_C,
            "inner_fit_count": len(inner_rows),
            "completed_at": time.time()
        })

        print(
            f"COMPLETE {tag} "
            f"selected_C={selected_C:g} "
            f"trial_macro_f1={tm['macro_f1']:.6f}",
            flush=True
        )

    except Exception as exc:

        atomic_json(status_path, {
            "status": "FAILED",
            "protocol_version": PROTOCOL,
            "outer_subject": args.outer_subject,
            "representation": args.representation,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "failed_at": time.time()
        })

        raise


if __name__ == "__main__":
    main()
