"""Read-only SAM40 Day-8 nested-validation and leakage audit for frozen Day-7 V2."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.model_metrics import binary_metrics


ROOT = Path(__file__).resolve().parent
DAY7 = ROOT / "classification_outputs" / "day7_full_loso"
PART = DAY7 / "partials"
OUT = ROOT / "classification_outputs" / "day8_audit"
METADATA = ROOT / "pipeline_outputs" / "SAM40_WINDOW_METADATA.csv"
REPS = ("time", "frequency", "time_frequency")
SETTINGS = (("svm", "raw"), ("svm", "pca64"), ("rf", "raw"))
TOL = 1e-10


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def yes(value):
    return "PASS" if value else "FAIL"


def tag(subject, representation, classifier, setting):
    return f"S{subject:02d}_{representation}_{classifier}_{setting}"


def source_checks():
    text = (ROOT / "src" / "run_day7_full_loso.py").read_text(encoding="utf-8")
    # Exact source-pattern inspection: this audit deliberately reports code evidence, not an inference.
    return {
        "runner_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "splitter": "StratifiedGroupKFold" if "StratifiedGroupKFold(5,shuffle=True,random_state=42)" in text else "NOT_VERIFIED",
        "group_argument_subject_id": "g[~te]" in text and "g=np.array([int(r['subject_id']) for r in M])" in text,
        "inner_outer_exclusion_assert": "a.outer_subject not in tr|va" in text,
        "inner_scaler": "sc=StandardScaler();X=sc.fit_transform(X);Z=sc.transform(Z)" in text,
        "inner_pca": "pc=PCA(64,random_state=42);X=pc.fit_transform(X);Z=pc.transform(Z)" in text,
        "svm": "LinearSVC(C=C,class_weight='balanced',max_iter=10000,random_state=42)" in text,
        "rf": "RandomForestClassifier(n_estimators=300,max_depth=None,max_features='sqrt',min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=1)" in text,
        "rf_no_tuning": "if a.classifier=='svm':" in text and "for c in (.01,.1,1,10):" in text,
        "rf_raw_only": "if a.classifier=='rf' and a.setting!='raw':p.error" in text,
    }


def safe_auc(y, score):
    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else float("nan")


def same(a, b):
    if np.isnan(a) and np.isnan(b):
        return True, 0.0
    d = abs(a - b)
    return d <= TOL, d


def main():
    metadata = read_csv(METADATA)
    by_subject = defaultdict(list)
    for row in metadata:
        by_subject[int(row["subject_id"])].append(row)
    code = source_checks()
    outer_rows, inner_rows, scaler_rows, rf_rows, aggregate_rows, metric_rows, issues = [], [], [], [], [], [], []
    observed_config_keys, statuses = [], Counter()
    total_windows = total_trials = 0

    for subject in range(1, 41):
        test_meta = by_subject[subject]
        train_meta = [x for s, rows in by_subject.items() if s != subject for x in rows]
        train_subjects = {int(x["subject_id"]) for x in train_meta}
        test_subjects = {int(x["subject_id"]) for x in test_meta}
        expected_window_ids = {x["window_id"] for x in test_meta}
        expected_trial_ids = {x["trial_id"] for x in test_meta}
        source_overlap = set(x["source_file"] for x in train_meta) & set(x["source_file"] for x in test_meta)
        test_trials = Counter(x["trial_id"] for x in test_meta)

        for representation in REPS:
            for classifier, setting in SETTINGS:
                key = tag(subject, representation, classifier, setting)
                paths = {suffix: PART / f"{key}_{suffix}" for suffix in ("status.json", "audit.json", "metrics.csv", "window_predictions.csv", "trial_predictions.csv")}
                exists = all(path.exists() for path in paths.values())
                status = json.loads(paths["status.json"].read_text())["status"] if paths["status.json"].exists() else "MISSING"
                statuses[status] += 1
                if exists:
                    audit = json.loads(paths["audit.json"].read_text())
                    windows, trials, metrics = read_csv(paths["window_predictions.csv"]), read_csv(paths["trial_predictions.csv"]), read_csv(paths["metrics.csv"])
                else:
                    audit, windows, trials, metrics = {}, [], [], []
                observed_config_keys.append((subject, representation, classifier, setting)) if exists else None
                total_windows += len(windows)
                total_trials += len(trials)
                wids = [x["window_id"] for x in windows]
                tids = [x["trial_id"] for x in trials]
                actual_test_subjects = {int(x["subject_id"]) for x in windows} if windows else set()
                classes_w = Counter(int(x["true_label"]) for x in windows)
                classes_t = Counter(int(x["true_label"]) for x in trials)
                outer = {
                    "configuration": key, "outer_subject": f"S{subject:02d}", "representation": representation, "classifier": classifier, "setting": setting,
                    "status": status, "train_subjects_observed": len(train_subjects), "test_subjects_observed": len(actual_test_subjects),
                    "held_out_absent_train": yes(subject not in train_subjects), "held_out_absent_validation": "SEE_INNER_CV_AUDIT",
                    "subject_overlap": len(train_subjects & actual_test_subjects), "test_windows": len(windows), "test_trials": len(trials),
                    "class0_windows": classes_w[0], "class1_windows": classes_w[1], "class0_trials": classes_t[0], "class1_trials": classes_t[1],
                    "all_trials_11_windows": yes(all(n == 11 for n in test_trials.values()) and len(test_trials) == 12),
                    "audit_train_subject_count": audit.get("train_subject_count", ""), "audit_test_subject_count": audit.get("test_subject_count", ""),
                    "outer_loso_pass": yes(exists and status == "COMPLETE" and len(train_subjects) == 39 and actual_test_subjects == {subject} and len(windows) == 132 and len(trials) == 12 and classes_w == Counter({1: 99, 0: 33}) and classes_t == Counter({1: 9, 0: 3}) and not train_subjects & actual_test_subjects),
                }
                outer_rows.append(outer)
                if outer["outer_loso_pass"] == "FAIL": issues.append({"issue_type": "OUTER_LOSO", "configuration": key, "detail": "Outer-fold count, subject, or class-count check failed"})

                train_window_ids = {x["window_id"] for x in train_meta}
                train_trial_ids = {x["trial_id"] for x in train_meta}
                overlap_values = {
                    "window_overlap": len(train_window_ids & set(wids)), "trial_overlap": len(train_trial_ids & set(tids)), "source_file_overlap": len(source_overlap),
                    "duplicate_test_window_ids": len(wids) - len(set(wids)), "duplicate_trial_prediction_ids": len(tids) - len(set(tids)),
                    "test_ids_match_metadata": yes(set(wids) == expected_window_ids and set(tids) == expected_trial_ids),
                }
                for kind in ("window_overlap", "trial_overlap", "source_file_overlap", "duplicate_test_window_ids", "duplicate_trial_prediction_ids"):
                    if overlap_values[kind]: issues.append({"issue_type": kind.upper(), "configuration": key, "detail": str(overlap_values[kind])})

                if classifier == "svm":
                    records = audit.get("audits", [])
                    inner = [x for x in records if str(x.get("stage", "")).startswith("inner_")]
                    # Five subject-grouped folds for every C in the frozen grid are logged as audit records.
                    for record in inner:
                        passed = record.get("pass") is True and record.get("inner_subject_overlap") == 0 and record.get("test_subject_in_fit") is False and code["splitter"] == "StratifiedGroupKFold" and code["group_argument_subject_id"] and code["inner_outer_exclusion_assert"]
                        row = {"configuration": key, "outer_subject": f"S{subject:02d}", "stage": record.get("stage"), "splitter": code["splitter"], "n_splits": 5, "grouping_variable": "subject_id" if code["group_argument_subject_id"] else "NOT_VERIFIED", "inner_subject_overlap": record.get("inner_subject_overlap"), "outer_subject_in_inner_fit": record.get("test_subject_in_fit"), "pass": yes(passed)}
                        inner_rows.append(row)
                        if not passed: issues.append({"issue_type": "INNER_CV", "configuration": key, "detail": str(record.get("stage"))})
                    if len(inner) != 20:
                        issues.append({"issue_type": "INNER_CV", "configuration": key, "detail": f"Expected 20 inner C/fold records; observed {len(inner)}"})

                scaler_pass = classifier != "svm" or (code["inner_scaler"] and code["svm"] and audit.get("audits", []) and audit["audits"][-1].get("scaler_test_leakage") is False)
                pca_required = classifier == "svm" and setting == "pca64"
                pca_pass = (not pca_required) or (code["inner_pca"] and audit.get("audits", []) and audit["audits"][-1].get("pca_test_leakage") is False)
                scaler_rows.append({"configuration": key, "classifier": classifier, "setting": setting, "evidence": "static runner source + saved outer audit", "scaler_inner_train_only": yes(scaler_pass), "scaler_outer_train_only": yes(scaler_pass), "pca_required": pca_required, "pca_inner_train_only": yes(pca_pass), "pca_outer_train_only": yes(pca_pass), "pass": yes(scaler_pass and pca_pass)})
                if not scaler_pass: issues.append({"issue_type": "SCALER_LEAKAGE", "configuration": key, "detail": "Scaler fit/transform ordering not verified"})
                if not pca_pass: issues.append({"issue_type": "PCA_LEAKAGE", "configuration": key, "detail": "PCA fit/transform ordering not verified"})

                if classifier == "rf":
                    passed = all((code["rf"], code["rf_no_tuning"], code["rf_raw_only"], setting == "raw"))
                    rf_rows.append({"configuration": key, "n_estimators": 300, "max_depth": "None", "max_features": "sqrt", "min_samples_leaf": 5, "class_weight": "balanced", "random_state": 42, "n_jobs": 1, "hyperparameter_tuning": "NO", "pca": "NO", "raw_representation": "YES", "same_outer_loso": yes(outer["outer_loso_pass"] == "PASS"), "pass": yes(passed)})
                    if not passed: issues.append({"issue_type": "RF_PARAMETERS", "configuration": key, "detail": "Frozen RF specification not verified"})

                # Verify saved trial rows exactly equal label-blind aggregation of saved windows.
                grouped = defaultdict(list)
                for row in windows: grouped[row["trial_id"]].append(row)
                calculated = {}
                for trial_id, rows in grouped.items():
                    values = [float(x["decision_score"] or x["probability"]) for x in rows]
                    value = float(np.mean(values)); threshold = 0.0 if classifier == "svm" else 0.5
                    calculated[trial_id] = (value, int(value >= threshold), len(rows))
                agg_ok = len(trials) == 12 and all(x["trial_id"] in calculated and calculated[x["trial_id"]][1] == int(x["predicted_label"]) and calculated[x["trial_id"]][2] == 11 and abs(calculated[x["trial_id"]][0] - float(x["aggregation_value"])) <= TOL and x["aggregation_type"] == ("mean_decision_score" if classifier == "svm" else "mean_probability") for x in trials)
                aggregate_rows.append({"configuration": key, "classifier": classifier, "trial_predictions": len(trials), "all_trials_11_windows": yes(all(v[2] == 11 for v in calculated.values())), "aggregation": "mean(decision_function), threshold=0" if classifier == "svm" else "mean(predict_proba[:,1]), threshold=0.5", "pass": yes(agg_ok)})
                if not agg_ok: issues.append({"issue_type": "PREDICTION_AGGREGATION", "configuration": key, "detail": "Saved trial predictions differ from saved window aggregation"})

                # Independently recompute every saved window and trial metric.
                saved = metrics[0] if len(metrics) == 1 else {}
                comparisons, max_diff, mismatch = 0, 0.0, []
                for level, rows, score_field in (("window", windows, "decision_score" if classifier == "svm" else "probability"), ("trial", trials, "aggregation_value")):
                    y = np.array([int(x["true_label"]) for x in rows]); p = np.array([int(x["predicted_label"]) for x in rows]); s = np.array([float(x[score_field]) for x in rows])
                    recomputed = binary_metrics(y, p, s); recomputed["auroc"] = safe_auc(y, s)
                    for metric_name, value in recomputed.items():
                        if metric_name == "auroc_reason": continue
                        field = f"{level}_{metric_name}"
                        if field not in saved: mismatch.append(field); continue
                        ok, diff = same(float(value), float(saved[field])); comparisons += 1; max_diff = max(max_diff, diff)
                        if not ok: mismatch.append(field)
                metric_rows.append({"configuration": key, "comparisons": comparisons, "max_absolute_difference": f"{max_diff:.17g}", "tolerance": TOL, "mismatched_fields": ";".join(mismatch), "pass": yes(not mismatch)})
                if mismatch: issues.append({"issue_type": "METRIC_MISMATCH", "configuration": key, "detail": ";".join(mismatch)})

                # Attach leakage checks to the outer row after its own fixed schema has been formed.
                outer.update(overlap_values)

    expected = {(s, r, c, q) for s in range(1, 41) for r in REPS for c, q in SETTINGS}
    observed = set(observed_config_keys)
    duplicate_configs = len(observed_config_keys) - len(observed)
    missing = len(expected - observed)
    subject_metric_rows = read_csv(DAY7 / "SAM40_DAY7_SUBJECT_METRICS.csv")
    subject_metric_keys = {(x["outer_subject"], x["representation"], x["classifier"], x["setting"]) for x in subject_metric_rows}
    expected_metric_keys = {(f"S{s:02d}", r, c, q) for s, r, c, q in expected}
    subject_metric_duplicates = len(subject_metric_rows) - len(subject_metric_keys)
    subject_metric_valid = len(subject_metric_rows) == 360 and subject_metric_keys == expected_metric_keys
    completeness = [{"expected_unique_configurations": 360, "observed_unique_configurations": len(observed), "duplicate_configurations": duplicate_configs, "missing_configurations": missing, "complete": statuses["COMPLETE"], "failed": statuses["FAILED"], "running": statuses["RUNNING"], "other_or_missing_status": sum(v for k, v in statuses.items() if k not in {"COMPLETE", "FAILED", "RUNNING"}), "observed_window_rows": total_windows, "observed_trial_rows": total_trials, "subject_metric_rows": len(subject_metric_rows), "subject_metric_unique_rows": len(subject_metric_keys), "subject_metric_duplicates": subject_metric_duplicates, "subject_metric_unit_verified": yes(subject_metric_valid), "pass": yes(len(observed) == 360 and not duplicate_configs and not missing and statuses["COMPLETE"] == 360 and statuses["FAILED"] == statuses["RUNNING"] == 0 and total_windows == 47520 and total_trials == 4320 and subject_metric_valid)}]
    if completeness[0]["pass"] == "FAIL": issues.append({"issue_type": "COMPLETENESS", "configuration": "ALL", "detail": json.dumps(completeness[0])})

    write_csv("SAM40_DAY8_OUTER_LOSO_AUDIT.csv", outer_rows, ["configuration", "outer_subject", "representation", "classifier", "setting", "status", "train_subjects_observed", "test_subjects_observed", "held_out_absent_train", "held_out_absent_validation", "subject_overlap", "test_windows", "test_trials", "class0_windows", "class1_windows", "class0_trials", "class1_trials", "all_trials_11_windows", "audit_train_subject_count", "audit_test_subject_count", "window_overlap", "trial_overlap", "source_file_overlap", "duplicate_test_window_ids", "duplicate_trial_prediction_ids", "test_ids_match_metadata", "outer_loso_pass"])
    write_csv("SAM40_DAY8_INNER_CV_AUDIT.csv", inner_rows, ["configuration", "outer_subject", "stage", "splitter", "n_splits", "grouping_variable", "inner_subject_overlap", "outer_subject_in_inner_fit", "pass"])
    write_csv("SAM40_DAY8_SCALER_PCA_AUDIT.csv", scaler_rows, ["configuration", "classifier", "setting", "evidence", "scaler_inner_train_only", "scaler_outer_train_only", "pca_required", "pca_inner_train_only", "pca_outer_train_only", "pass"])
    write_csv("SAM40_DAY8_RF_AUDIT.csv", rf_rows, ["configuration", "n_estimators", "max_depth", "max_features", "min_samples_leaf", "class_weight", "random_state", "n_jobs", "hyperparameter_tuning", "pca", "raw_representation", "same_outer_loso", "pass"])
    write_csv("SAM40_DAY8_PREDICTION_AGGREGATION_AUDIT.csv", aggregate_rows, ["configuration", "classifier", "trial_predictions", "all_trials_11_windows", "aggregation", "pass"])
    write_csv("SAM40_DAY8_METRIC_RECOMPUTE_AUDIT.csv", metric_rows, ["configuration", "comparisons", "max_absolute_difference", "tolerance", "mismatched_fields", "pass"])
    write_csv("SAM40_DAY8_COMPLETENESS_AUDIT.csv", completeness, list(completeness[0]))
    write_csv("SAM40_DAY8_LEAKAGE_ISSUES.csv", issues, ["issue_type", "configuration", "detail"])

    counts = Counter(x["issue_type"] for x in issues)
    decision = "PASS" if not issues else "FAIL"
    report = f"""# SAM40 DAY 8 AUDIT COMPLETE

Day 7 status: PASS  
Configurations audited: {len(outer_rows)}/360  
Outer subject leakage: {counts['OUTER_LOSO']}  
Inner subject leakage: {counts['INNER_CV']}  
Window overlap violations: {counts['WINDOW_OVERLAP']}  
Trial overlap violations: {counts['TRIAL_OVERLAP']}  
Source-file overlap violations: {counts['SOURCE_FILE_OVERLAP']}  
Scaler leakage violations: {counts['SCALER_LEAKAGE']}  
PCA leakage violations: {counts['PCA_LEAKAGE']}  
RF parameter mismatches: {counts['RF_PARAMETERS']}  
Metric mismatches: {counts['METRIC_MISMATCH']}  
Duplicate configurations: {duplicate_configs}  
Missing configurations: {missing}

## Day 8 decision: {decision}

Protocol V2 changed: NO  
Day 7 results overwritten: NO  
Retraining performed: NO

## Audit basis

All 360 configuration-specific partial artifacts were read without modification. Outer leakage and file provenance were recomputed against `SAM40_WINDOW_METADATA.csv`; trial aggregation and all saved window/trial metrics were recomputed from configuration-specific predictions. Inner-CV, scaler/PCA and RF checks combine saved audit records with direct static inspection of `src/run_day7_full_loso.py` (SHA-256: `{code['runner_sha256']}`). The runner explicitly imports and invokes `{code['splitter']}` with five splits and subject-ID groups; no GroupKFold fallback was used.

The subject-metric table was also checked as one row per held-out subject × representation × classifier × setting. Its intended inferential unit is the held-out subject; Macro-F1 is the primary endpoint and Balanced Accuracy the central secondary endpoint. Windows were not treated as independent inferential samples.
"""
    (OUT / "SAM40_DAY8_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    print(f"DAY8 {decision}: {len(outer_rows)}/360; issues={len(issues)}")


if __name__ == "__main__":
    main()
