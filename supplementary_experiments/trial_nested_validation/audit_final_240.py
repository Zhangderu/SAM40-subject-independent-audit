import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "full_loso"
SUMMARY = ROOT / "summary"
SUMMARY.mkdir(exist_ok=True)

errors = []
warnings = []
metrics, candidates = [], []
trials, windows, audits = [], [], []

def read_csv(folder, name):
    return pd.read_csv(folder / name)

def flag(x):
    return str(x).strip().lower() in ("true", "1", "1.0", "yes")

manifest = pd.read_csv(ROOT / "RUN_MANIFEST.csv")

assert len(manifest) == 240
assert manifest["status"].eq("COMPLETE").all()

for sid in range(1, 41):
    for rep in ("time", "frequency", "time_frequency"):
        for setting in ("raw", "pca64"):

            tag = f"S{sid:02d}_{rep}_svm_{setting}"
            folder = ROOT / tag

            try:
                status = json.loads(
                    (folder / "status.json").read_text()
                )
                audit = json.loads(
                    (folder / "audit.json").read_text()
                )

                assert status["status"] == "COMPLETE"
                assert audit["status"] == "PASS"
                assert audit["outer_subject"] == sid
                assert audit["training_subjects"] == 39
                assert audit["outer_test_windows"] == 132
                assert audit["outer_test_trials"] == 12
                assert audit["inner_splits"] == 5
                assert audit["inner_candidates"] == 4
                assert audit["inner_fold_records"] == 20
                assert audit["inner_oof_trials_per_candidate"] == 468
                assert audit["selection_metric"] == \
                    "mean_oof_subject_trial_macro_f1"
                assert not audit["outer_test_used_for_selection"]
                assert not audit["train_validation_subject_overlap"]

                inner = read_csv(folder, "inner_cv_fold_metrics.csv")
                cand = read_csv(folder, "inner_cv_candidate_summary.csv")
                outer = read_csv(folder, "outer_metrics.csv")
                win = read_csv(folder, "outer_window_predictions.csv")
                tri = read_csv(folder, "outer_trial_predictions.csv")

                assert len(inner) == 20
                assert len(cand) == 4
                assert len(outer) == 1
                assert len(win) == 132
                assert len(tri) == 12

                assert not inner["status"].astype(str).str.upper().ne("PASS").any()
                assert not inner["subject_overlap"].map(flag).any()
                assert not inner["outer_test_in_inner"].map(flag).any()

                assert cand["validation_subjects"].eq(39).all()
                assert cand["validation_trials"].eq(468).all()
                assert cand["selected"].map(flag).sum() == 1

                selected = float(cand.loc[
                    cand["selected"].map(flag), "C"
                ].iloc[0])

                assert abs(float(outer.iloc[0]["selected_C"]) - selected) < 1e-10

                assert win["trial_id"].nunique() == 12
                assert win.groupby("trial_id").size().eq(11).all()
                assert tri["trial_id"].nunique() == 12
                assert tri["n_windows"].eq(11).all()

                # Verify trial aggregation against window decision scores.
                for tid, group in win.groupby("trial_id"):
                    row = tri.loc[tri["trial_id"] == tid].iloc[0]
                    score = pd.to_numeric(
                        group["decision_score"]
                    ).mean()

                    assert abs(
                        score - float(row["aggregation_value"])
                    ) < 1e-7

                    assert int(score >= 0) == int(row["predicted_label"])
                    assert group["true_label"].nunique() == 1
                    assert int(group["true_label"].iloc[0]) == \
                        int(row["true_label"])

                for df, collection in [
                    (outer, metrics),
                    (cand, candidates),
                    (tri, trials),
                    (win, windows)
                ]:
                    df = df.copy()
                    df["outer_subject"] = f"S{sid:02d}"
                    df["representation"] = rep
                    df["setting"] = setting
                    collection.append(df)

                audits.append({
                    "configuration": tag,
                    "selected_C": selected,
                    "convergence_warning": audit["convergence_warning"],
                    "status": "PASS"
                })

            except Exception as e:
                errors.append((tag, repr(e)))

print("\n========== FINAL AUDIT ==========")
print("Configurations checked:", 240)
print("Passed:", len(audits))
print("Failed:", len(errors))

if errors:
    for e in errors[:30]:
        print("FAIL:", e)
    raise SystemExit("AUDIT FAILED: do not proceed to statistics")

if len(audits) != 240:
    raise SystemExit("INCOMPLETE")

def save(name, collection):
    pd.concat(collection, ignore_index=True).to_csv(
        SUMMARY / name, index=False
    )

save("SAM40_NESTED_OUTER_METRICS.csv", metrics)
save("SAM40_NESTED_INNER_CANDIDATES.csv", candidates)
save("SAM40_NESTED_TRIAL_PREDICTIONS.csv", trials)
save("SAM40_NESTED_WINDOW_PREDICTIONS.csv", windows)

pd.DataFrame(audits).to_csv(
    SUMMARY / "SAM40_NESTED_AUDIT.csv", index=False
)

print("\n========== OUTPUT ==========")
for p in sorted(SUMMARY.glob("*.csv")):
    print(p.name, pd.read_csv(p).shape)

print("\nConvergence warnings:",
      sum(x["convergence_warning"] for x in audits))

print("\nALL 240 CONFIGURATIONS PASSED")
