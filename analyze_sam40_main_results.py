from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd

ROOT = Path("classification_outputs/day7_full_loso")
PART = ROOT / "partials"
OUT = ROOT / "MAIN_RESULT_SUMMARY"
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
METHODS = [
    ("svm", "raw"),
    ("svm", "pca64"),
    ("rf", "raw"),
]

METRICS = [
    "window_accuracy",
    "window_macro_f1",
    "window_balanced_accuracy",
    "window_auroc",
    "window_sensitivity",
    "window_specificity",
    "trial_accuracy",
    "trial_macro_f1",
    "trial_balanced_accuracy",
    "trial_auroc",
    "trial_sensitivity",
    "trial_specificity",
]

rng = np.random.default_rng(20261206)

issues = []
rows = []
c_rows = []
audit_counts = Counter()

# ==========================================
# 1. Verify all 360 configurations
# ==========================================

for sid in range(1, 41):
    for rep in REPS:
        for clf, setting in METHODS:

            tag = f"S{sid:02d}_{rep}_{clf}_{setting}"
            base = PART / tag

            files = {
                "status": PART / f"{tag}_status.json",
                "metrics": PART / f"{tag}_metrics.csv",
                "window": PART / f"{tag}_window_predictions.csv",
                "trial": PART / f"{tag}_trial_predictions.csv",
                "audit": PART / f"{tag}_audit.json",
            }

            try:
                missing = [
                    name for name, f in files.items()
                    if not f.exists()
                ]

                if missing:
                    issues.append(
                        f"{tag}: missing {missing}"
                    )
                    continue

                status = json.loads(
                    files["status"].read_text()
                )
                audit = json.loads(
                    files["audit"].read_text()
                )

                if status.get("status") != "COMPLETE":
                    issues.append(f"{tag}: status incomplete")
                    continue

                if audit.get("pass") is not True:
                    issues.append(f"{tag}: audit failed")
                    continue

                m = pd.read_csv(files["metrics"])
                w = pd.read_csv(files["window"])
                t = pd.read_csv(files["trial"])

                if len(m) != 1:
                    issues.append(f"{tag}: metrics rows != 1")
                    continue

                if len(w) != 132:
                    issues.append(f"{tag}: windows != 132")
                    continue

                if len(t) != 12:
                    issues.append(f"{tag}: trials != 12")
                    continue

                if w["window_id"].nunique() != 132:
                    issues.append(f"{tag}: duplicate windows")
                    continue

                if t["trial_id"].nunique() != 12:
                    issues.append(f"{tag}: duplicate trials")
                    continue

                if not (t["n_windows"] == 11).all():
                    issues.append(f"{tag}: trial window count")
                    continue

                row = m.iloc[0].to_dict()
                row.update({
                    "subject": f"S{sid:02d}",
                    "representation": rep,
                    "classifier": clf,
                    "setting": setting,
                    "tag": tag,
                })

                rows.append(row)
                audit_counts["PASS"] += 1

                if clf == "svm":
                    c_rows.append({
                        "subject": f"S{sid:02d}",
                        "representation": rep,
                        "setting": setting,
                        "selected_C": row.get("selected_C")
                    })

            except Exception as e:
                issues.append(f"{tag}: {repr(e)}")

# ==========================================
# 2. Save fold-level results
# ==========================================

folds = pd.DataFrame(rows)

folds.to_csv(
    OUT / "SAM40_ALL_360_FOLDS.csv",
    index=False
)

# ==========================================
# 3. Subject-level summary and bootstrap CI
# ==========================================

summary = []

if len(folds) == 360:

    for (rep, clf, setting), g in folds.groupby(
        ["representation", "classifier", "setting"]
    ):

        if g["subject"].nunique() != 40:
            issues.append(
                f"{rep}/{clf}/{setting}: subject coverage"
            )
            continue

        for metric in METRICS:

            if metric not in g.columns:
                issues.append(
                    f"Missing metric column: {metric}"
                )
                continue

            x = pd.to_numeric(
                g[metric], errors="coerce"
            ).dropna().to_numpy(dtype=float)

            if len(x) == 0:
                continue

            if not np.isfinite(x).all():
                issues.append(
                    f"{rep}/{clf}/{setting}/{metric}: nonfinite"
                )
                continue

            boot = rng.choice(
                x,
                size=(20000, len(x)),
                replace=True
            ).mean(axis=1)

            ci_low, ci_high = np.quantile(
                boot, [0.025, 0.975]
            )

            summary.append({
                "representation": rep,
                "classifier": clf,
                "setting": setting,
                "metric": metric,
                "n_subjects": len(x),
                "mean": x.mean(),
                "sd": x.std(ddof=1),
                "median": np.median(x),
                "min": x.min(),
                "max": x.max(),
                "ci95_lower": ci_low,
                "ci95_upper": ci_high,
            })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "SAM40_SUBJECT_LEVEL_SUMMARY.csv",
    index=False
)

# ==========================================
# 4. C selection distribution
# ==========================================

c_df = pd.DataFrame(c_rows)

if len(c_df):
    c_summary = (
        c_df.groupby(
            ["representation", "setting", "selected_C"],
            dropna=False
        )
        .size()
        .reset_index(name="n_subjects")
    )

    c_summary.to_csv(
        OUT / "SAM40_SVM_C_DISTRIBUTION.csv",
        index=False
    )

# ==========================================
# 5. Final report
# ==========================================

print("\n========== SAM40 MAIN EXPERIMENT ==========")
print("Validated configurations:", len(folds))
print("Expected configurations: 360")
print("Audit PASS:", audit_counts["PASS"])
print("Issues:", len(issues))

print("\n========== METHOD SUMMARY ==========")

if len(summary):
    for metric in [
        "trial_macro_f1",
        "trial_auroc",
        "trial_balanced_accuracy",
        "window_macro_f1",
        "window_auroc"
    ]:
        print(f"\n--- {metric} ---")
        z = summary[summary["metric"] == metric]
        print(z[[
            "representation",
            "classifier",
            "setting",
            "mean",
            "sd",
            "ci95_lower",
            "ci95_upper"
        ]].to_string(index=False))

print("\n========== C DISTRIBUTION ==========")

if len(c_df):
    print(c_df.groupby(
        ["representation", "setting", "selected_C"],
        dropna=False
    ).size())

print("\n========== ISSUES ==========")

for issue in issues[:50]:
    print(issue)

passed = (
    len(folds) == 360
    and audit_counts["PASS"] == 360
    and not issues
)

print("\nFINAL:", "PASS" if passed else "NOT READY")
print("OUTPUT:", OUT)
