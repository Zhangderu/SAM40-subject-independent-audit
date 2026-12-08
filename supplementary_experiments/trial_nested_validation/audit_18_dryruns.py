from pathlib import Path
import json
import pandas as pd

ROOT = Path("supplementary_experiments/trial_nested_validation")
subjects = [1, 20, 40]
representations = ["time", "frequency", "time_frequency"]
settings = ["raw", "pca64"]

def flag(x):
    return str(x).strip().lower() in ("true", "1", "yes")

results = []

for sid in subjects:
    for rep in representations:
        for setting in settings:
            name = f"S{sid:02d}_{rep}_svm_{setting}"
            folder = ROOT / name
            errors = []

            try:
                required = [
                    "status.json", "audit.json",
                    "inner_cv_fold_metrics.csv",
                    "inner_cv_candidate_summary.csv",
                    "outer_metrics.csv",
                    "outer_window_predictions.csv",
                    "outer_trial_predictions.csv"
                ]

                missing = [f for f in required if not (folder/f).is_file()]
                if missing:
                    raise ValueError(f"Missing files: {missing}")

                status = json.loads((folder/"status.json").read_text())
                audit = json.loads((folder/"audit.json").read_text())

                folds = pd.read_csv(folder/"inner_cv_fold_metrics.csv")
                candidates = pd.read_csv(folder/"inner_cv_candidate_summary.csv")
                outer = pd.read_csv(folder/"outer_metrics.csv")
                windows = pd.read_csv(folder/"outer_window_predictions.csv")
                trials = pd.read_csv(folder/"outer_trial_predictions.csv")

                # 1. Status and audit
                if status.get("status") != "COMPLETE":
                    errors.append("status.json is not COMPLETE")

                if audit.get("status") != "PASS":
                    errors.append("audit.status is not PASS")

                if audit.get("validation") != "PASS":
                    errors.append("audit.validation is not PASS")

                if audit.get("outer_subject") != sid:
                    errors.append("Outer subject mismatch")

                if audit.get("training_subjects") != 39:
                    errors.append("Training subjects != 39")

                if audit.get("outer_test_windows") != 132:
                    errors.append("Outer test windows != 132")

                if audit.get("outer_test_trials") != 12:
                    errors.append("Outer test trials != 12")

                if audit.get("inner_splits") != 5:
                    errors.append("Inner splits != 5")

                if audit.get("inner_candidates") != 4:
                    errors.append("Inner candidates != 4")

                if audit.get("inner_fold_records") != 20:
                    errors.append("Inner fold records != 20")

                if audit.get("inner_oof_trials_per_candidate") != 468:
                    errors.append("OOF trials per candidate != 468")

                if audit.get("outer_test_used_for_selection") is not False:
                    errors.append("Outer test used for selection")

                if audit.get("train_validation_subject_overlap") is not False:
                    errors.append("Train-validation subject overlap")

                if audit.get("convergence_warning") is not False:
                    errors.append("Convergence warning")

                if audit.get("selection_metric") != "mean_oof_subject_trial_macro_f1":
                    errors.append("Unexpected selection metric")

                # 2. Inner CV fold records
                if len(folds) != 20:
                    errors.append(f"Fold rows={len(folds)}, expected 20")

                if folds["C"].nunique() != 4:
                    errors.append("Inner CV does not contain 4 C values")

                if folds.groupby("C")["fold"].nunique().ne(5).any():
                    errors.append("Not every C has 5 folds")

                if "status" in folds:
                    if not folds["status"].astype(str).str.upper().eq("PASS").all():
                        errors.append("Some inner folds did not PASS")

                if folds["subject_overlap"].apply(flag).any():
                    errors.append("Subject overlap detected")

                if folds["outer_test_in_inner"].apply(flag).any():
                    errors.append("Outer test entered inner CV")

                if not (
                    pd.to_numeric(folds["train_subjects"]) +
                    pd.to_numeric(folds["validation_subjects"]) == 39
                ).all():
                    errors.append("Inner train/validation subject counts incorrect")

                if not (
                    folds.groupby("C")["validation_trials"].sum() == 468
                ).all():
                    errors.append("OOF trial count per C is not 468")

                # 3. Candidate selection
                if len(candidates) != 4:
                    errors.append("Candidate summary does not contain 4 rows")

                if candidates["validation_subjects"].ne(39).any():
                    errors.append("Candidate validation subjects != 39")

                if candidates["validation_trials"].ne(468).any():
                    errors.append("Candidate validation trials != 468")

                selected = candidates["selected"].apply(flag)

                if selected.sum() != 1:
                    errors.append("Selected candidate count != 1")
                else:
                    selected_c = float(candidates.loc[selected, "C"].iloc[0])

                    if abs(selected_c - float(audit["selected_C"])) > 1e-9:
                        errors.append("Selected C mismatch in audit")

                    if abs(selected_c - float(outer["selected_C"].iloc[0])) > 1e-9:
                        errors.append("Selected C mismatch in outer metrics")

                # 4. Outer test predictions
                if len(outer) != 1:
                    errors.append("Outer metrics should contain 1 row")

                if len(windows) != 132:
                    errors.append("Outer windows != 132")

                if len(trials) != 12:
                    errors.append("Outer trials != 12")

                if pd.to_numeric(windows["subject_id"]).ne(sid).any():
                    errors.append("Window subject ID mismatch")

                if pd.to_numeric(trials["subject_id"]).ne(sid).any():
                    errors.append("Trial subject ID mismatch")

                if trials["trial_id"].nunique() != 12:
                    errors.append("Trial IDs not unique")

                if trials["n_windows"].ne(11).any():
                    errors.append("Trial window count != 11")

                counts = windows.groupby("trial_id").size()

                if len(counts) != 12 or counts.ne(11).any():
                    errors.append("Window-to-trial mapping incorrect")

            except Exception as e:
                errors.append(f"EXCEPTION: {repr(e)}")

            results.append((name, errors))

print("\n========== CORRECTED 18-CONFIGURATION AUDIT ==========")

for name, errors in results:
    print(("PASS " if not errors else "FAIL ") + name)
    for e in errors:
        print("  -", e)

passed = sum(not e for _, e in results)
failed = len(results) - passed

print("\n========== SUMMARY ==========")
print(f"Configurations: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if passed == 18:
    print("\nALL 18 DRY RUNS PASSED")
else:
    print("\nREMAINING ISSUES REQUIRE INVESTIGATION")
