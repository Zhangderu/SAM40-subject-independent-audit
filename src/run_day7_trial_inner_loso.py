"""SAM40 V3: subject-equal trial-level inner CV with outer LOSO."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
          "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import argparse
import csv
import json
import time
import warnings
import traceback
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from model_metrics import binary_metrics
from prediction_aggregation import aggregate_window_predictions_to_trial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "classification_outputs/day7_trial_inner_loso"
PART = OUT / "partials"

PATHS = {
    "time": ROOT / "representation_outputs/time_domain/SAM40_TIME_FEATURES.npz",
    "frequency": ROOT / "representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz",
    "time_frequency": ROOT / "representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz",
}
DIMS = {"time": 576, "frequency": 512, "time_frequency": 640}
C_GRID = (0.01, 0.1, 1.0, 10.0)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def metric(y, pred, scores):
    result = binary_metrics(y, pred, scores)
    result["auroc"] = float(roc_auc_score(y, scores))
    return result


def fit_predict(C, setting, X_train, y_train, X_valid):
    """Fit all transformations exclusively on the training partition."""
    scaler = StandardScaler()
    A = scaler.fit_transform(X_train)
    B = scaler.transform(X_valid)

    pca = None
    if setting == "pca64":
        pca = PCA(n_components=64, random_state=42)
        A = pca.fit_transform(A)
        B = pca.transform(B)

    model = LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=10000,
        random_state=42
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(A, y_train)

    scores = model.decision_function(B)
    n_warnings = sum(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )
    return scores, n_warnings


def make_window_rows(meta, scores, outer_subject, representation,
                     setting, C, fold=None):
    rows = []
    for m, score in zip(meta, scores):
        rows.append({
            "outer_subject": f"S{outer_subject:02d}",
            "representation": representation,
            "classifier": "svm",
            "setting": setting,
            "selected_C": C,
            "inner_fold": fold if fold is not None else "",
            "subject_id": m["subject_id"],
            "task": m["task"],
            "trial": m["trial"],
            "trial_id": m["trial_id"],
            "window_id": m["window_id"],
            "true_label": int(m["task_label"]),
            "predicted_label": int(score >= 0),
            "decision_score": float(score),
            "probability": ""
        })
    return rows


def subject_trial_scores(window_rows, expected_subjects):
    """Compute one Trial Macro-F1 per validation subject."""
    trials = aggregate_window_predictions_to_trial(window_rows)

    by_subject = defaultdict(list)
    for row in trials:
        by_subject[int(row["subject_id"])].append(row)

    expected = sorted(int(s) for s in expected_subjects)
    if sorted(by_subject) != expected:
        raise AssertionError(
            f"Validation subject coverage mismatch: "
            f"expected={expected}, observed={sorted(by_subject)}"
        )

    results = []
    for sid in expected:
        records = by_subject[sid]

        if len(records) != 12:
            raise AssertionError(
                f"Subject {sid}: expected 12 trials, got {len(records)}"
            )

        if len({r["trial_id"] for r in records}) != 12:
            raise AssertionError(f"Duplicate trial IDs for subject {sid}")

        y_true = np.asarray(
            [r["true_label"] for r in records], dtype=int
        )
        y_pred = np.asarray(
            [r["predicted_label"] for r in records], dtype=int
        )

        score = binary_metrics(y_true, y_pred)["macro_f1"]

        results.append({
            "validation_subject": f"S{sid:02d}",
            "n_windows": sum(r["n_windows"] for r in records),
            "n_trials": len(records),
            "trial_macro_f1": float(score)
        })

    return trials, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-subject", type=int, required=True)
    parser.add_argument("--representation", choices=PATHS, required=True)
    parser.add_argument("--setting", choices=["raw", "pca64"], required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.outer_subject <= 40:
        parser.error("outer subject must be 1..40")

    tag = (
        f"S{args.outer_subject:02d}_{args.representation}_svm_"
        f"{args.setting}"
    )
    status_path = PART / f"{tag}_status.json"

    if status_path.exists():
        try:
            old = json.loads(status_path.read_text())
        except Exception:
            old = {}

        if old.get("status") == "COMPLETE":
            print(f"SKIP_ALREADY_COMPLETE {tag}", flush=True)
            return

        if not args.resume:
            parser.error(
                f"Existing partial status for {tag}; use --resume"
            )

    PART.mkdir(parents=True, exist_ok=True)

    atomic_json(status_path, {
        "status": "RUNNING",
        "protocol_version": "V3",
        "started_at": time.time()
    })

    try:
        metadata_path = ROOT / "pipeline_outputs/SAM40_WINDOW_METADATA.csv"
        with metadata_path.open(encoding="utf-8") as f:
            metadata = list(csv.DictReader(f))

        if len(metadata) != 5280:
            raise AssertionError(f"Expected 5280 windows, got {len(metadata)}")

        groups = np.asarray(
            [int(r["subject_id"]) for r in metadata], dtype=int
        )
        y = np.asarray(
            [int(r["task_label"]) for r in metadata], dtype=int
        )

        with np.load(PATHS[args.representation]) as z:
            X = z["X"]
            assert X.shape == (5280, DIMS[args.representation])
            assert z["window_id"].tolist() == [
                r["window_id"] for r in metadata
            ]

        test_mask = groups == args.outer_subject
        dev_mask = ~test_mask

        if test_mask.sum() != 132:
            raise AssertionError("Outer test must contain 132 windows")

        if len(set(groups[dev_mask])) != 39:
            raise AssertionError("Outer development set must contain 39 subjects")

        X_dev, y_dev, g_dev = X[dev_mask], y[dev_mask], groups[dev_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        meta_dev = [m for m, keep in zip(metadata, dev_mask) if keep]
        meta_test = [m for m, keep in zip(metadata, test_mask) if keep]

        # Freeze identical inner splits for all four C candidates.
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42
        )
        folds = list(splitter.split(X_dev, y_dev, g_dev))

        all_dev_subjects = sorted(set(g_dev.tolist()))
        validation_coverage = Counter()
        fold_audit = []

        for fold_no, (tr, va) in enumerate(folds, 1):
            train_subjects = set(g_dev[tr].tolist())
            valid_subjects = set(g_dev[va].tolist())

            if train_subjects & valid_subjects:
                raise AssertionError("Inner subject leakage")

            if args.outer_subject in train_subjects | valid_subjects:
                raise AssertionError("Outer test subject entered inner CV")

            for sid in valid_subjects:
                validation_coverage[sid] += 1

            fold_audit.append({
                "fold": fold_no,
                "train_subject_count": len(train_subjects),
                "validation_subject_count": len(valid_subjects),
                "subject_overlap": 0
            })

        if set(validation_coverage) != set(all_dev_subjects):
            raise AssertionError("Not all 39 subjects were validated")

        if any(v != 1 for v in validation_coverage.values()):
            raise AssertionError("Each subject must be validated exactly once")

        # Inner model selection: equal weight for all 39 subjects.
        inner_rows = []
        candidate_rows = []
        convergence_total = 0

        for C in C_GRID:
            candidate_subject_scores = []

            for fold_no, (tr, va) in enumerate(folds, 1):
                print(
                    f"{tag} C={C} fold={fold_no}/5 START",
                    flush=True
                )

                scores, n_warn = fit_predict(
                    C, args.setting,
                    X_dev[tr], y_dev[tr], X_dev[va]
                )
                convergence_total += n_warn

                valid_meta = [meta_dev[i] for i in va]
                window_rows = make_window_rows(
                    valid_meta, scores,
                    args.outer_subject, args.representation,
                    args.setting, C, fold_no
                )

                # Each validation subject must have 132 windows.
                counts = Counter(
                    int(r["subject_id"]) for r in window_rows
                )
                expected_subjects = sorted(set(g_dev[va].tolist()))

                if any(counts[sid] != 132 for sid in expected_subjects):
                    raise AssertionError(
                        f"Fold {fold_no}: incorrect windows per subject"
                    )

                _, subject_results = subject_trial_scores(
                    window_rows, expected_subjects
                )

                for result in subject_results:
                    row = {
                        "outer_subject": f"S{args.outer_subject:02d}",
                        "representation": args.representation,
                        "setting": args.setting,
                        "C": C,
                        "fold": fold_no,
                        **result
                    }
                    inner_rows.append(row)
                    candidate_subject_scores.append(
                        result["trial_macro_f1"]
                    )

                print(
                    f"{tag} C={C} fold={fold_no}/5 COMPLETE "
                    f"subjects={len(expected_subjects)}",
                    flush=True
                )

            if len(candidate_subject_scores) != 39:
                raise AssertionError(
                    f"C={C}: expected 39 subject scores, "
                    f"got {len(candidate_subject_scores)}"
                )

            candidate_rows.append({
                "C": C,
                "n_validation_subjects": 39,
                "mean_subject_trial_macro_f1": float(
                    np.mean(candidate_subject_scores)
                ),
                "sd_subject_trial_macro_f1": float(
                    np.std(candidate_subject_scores, ddof=1)
                )
            })

        # Highest mean; smaller C wins an exact tie.
        selected = sorted(
            candidate_rows,
            key=lambda r: (
                -r["mean_subject_trial_macro_f1"], r["C"]
            )
        )[0]

        best_C = selected["C"]

        print(
            f"{tag} SELECTED_C={best_C} "
            f"mean_subject_trial_macro_f1="
            f"{selected['mean_subject_trial_macro_f1']:.6f}",
            flush=True
        )

        # Refit on all 39 development subjects; evaluate the unseen subject.
        outer_scores, outer_warnings = fit_predict(
            best_C, args.setting, X_dev, y_dev, X_test
        )
        convergence_total += outer_warnings

        outer_window_rows = make_window_rows(
            meta_test, outer_scores,
            args.outer_subject, args.representation,
            args.setting, best_C
        )

        outer_trials = aggregate_window_predictions_to_trial(
            outer_window_rows
        )

        if len(outer_trials) != 12:
            raise AssertionError("Outer test must contain exactly 12 trials")

        if any(r["n_windows"] != 11 for r in outer_trials):
            raise AssertionError("Outer test trial window count mismatch")

        window_metrics = metric(
            y_test,
            np.asarray([r["predicted_label"] for r in outer_window_rows]),
            outer_scores
        )

        trial_metrics = metric(
            np.asarray([r["true_label"] for r in outer_trials]),
            np.asarray([r["predicted_label"] for r in outer_trials]),
            np.asarray([r["aggregation_value"] for r in outer_trials])
        )

        outer_metric_row = {
            "outer_subject": f"S{args.outer_subject:02d}",
            "representation": args.representation,
            "classifier": "svm",
            "setting": args.setting,
            "selected_C": best_C,
            "inner_selection_metric": "subject_equal_trial_macro_f1",
            "inner_selection_mean": selected[
                "mean_subject_trial_macro_f1"
            ],
            "status": "COMPLETE",
            **{f"window_{k}": v for k, v in window_metrics.items()},
            **{f"trial_{k}": v for k, v in trial_metrics.items()}
        }

        audit = {
            "pass": True,
            "protocol_version": "V3",
            "outer_subject": f"S{args.outer_subject:02d}",
            "representation": args.representation,
            "setting": args.setting,
            "outer_train_subject_count": 39,
            "outer_test_subject_count": 1,
            "outer_test_windows": 132,
            "outer_test_trials": 12,
            "inner_folds": 5,
            "inner_C_candidates": list(C_GRID),
            "inner_validation_subjects_per_C": 39,
            "inner_validation_coverage": {
                f"S{sid:02d}": count
                for sid, count in sorted(validation_coverage.items())
            },
            "inner_fold_audit": fold_audit,
            "selected_C": best_C,
            "candidate_scores": candidate_rows,
            "inner_objective": (
                "Mean of 39 equally weighted subject-level "
                "trial Macro-F1 scores"
            ),
            "trial_aggregation": (
                "Mean of 11 window decision scores; threshold=0"
            ),
            "scaler_train_only": True,
            "pca_train_only": True,
            "outer_test_excluded_from_inner_cv": True,
            "inner_subject_overlap": 0,
            "convergence_warning_count": convergence_total,
            "outer_trial_count_pass": len(outer_trials) == 12,
            "outer_windows_per_trial_pass": all(
                r["n_windows"] == 11 for r in outer_trials
            )
        }

        # Save each artifact atomically, then mark COMPLETE last.
        write_csv(PART / f"{tag}_inner_subject_scores.csv", inner_rows)
        write_csv(PART / f"{tag}_inner_C_summary.csv", candidate_rows)
        write_csv(PART / f"{tag}_metrics.csv", [outer_metric_row])
        write_csv(
            PART / f"{tag}_window_predictions.csv", outer_window_rows
        )
        write_csv(
            PART / f"{tag}_trial_predictions.csv", outer_trials
        )
        atomic_json(PART / f"{tag}_audit.json", audit)

        atomic_json(status_path, {
            "status": "COMPLETE",
            "protocol_version": "V3",
            "selected_C": best_C,
            "completed_at": time.time()
        })

        print(f"COMPLETE {tag}", flush=True)

    except Exception as exc:
        atomic_json(status_path, {
            "status": "FAILED",
            "protocol_version": "V3",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "failed_at": time.time()
        })
        raise


if __name__ == "__main__":
    main()
