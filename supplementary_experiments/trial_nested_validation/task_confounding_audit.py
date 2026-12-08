import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/full_loso"
)

INPUT = ROOT / "summary/SAM40_NESTED_TRIAL_PREDICTIONS.csv"
OUT = ROOT / "statistics/task_confounding"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

assert len(df) == 2880
assert df.subject_id.nunique() == 40

# Verify deterministic task-label mapping
mapping_check = (
    df.groupby("task").true_label
    .agg(["nunique", "first", "count"])
    .reset_index()
)

assert (mapping_check["nunique"] == 1).all()

def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)

    f1 = []
    recalls = []

    for c in [0, 1]:
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))

        f1.append(
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0
        )

        recalls.append(
            tp / (tp + fn) if tp + fn else 0
        )

    return {
        "accuracy": np.mean(y == p),
        "macro_f1": np.mean(f1),
        "balanced_accuracy": np.mean(recalls)
    }

records = []

for sid in sorted(df.outer_subject.unique()):

    for rep in ["time", "frequency", "time_frequency"]:
        for setting in ["raw", "pca64"]:

            subset = df[
                (df.representation == rep) &
                (df.setting == setting)
            ]

            train = subset[subset.outer_subject != sid]
            test = subset[subset.outer_subject == sid].copy()

            assert len(test) == 12
            assert train.outer_subject.nunique() == 39

            task_map = (
                train.groupby("task").true_label
                .agg(lambda x: x.mode().iloc[0])
            )

            test["task_prediction"] = (
                test.task.map(task_map)
            )

            assert test.task_prediction.notna().all()

            baseline = metrics(
                test.true_label,
                test.task_prediction
            )

            eeg = metrics(
                test.true_label,
                test.predicted_label
            )

            records.append({
                "subject": sid,
                "representation": rep,
                "setting": setting,
                **{
                    f"task_only_{k}": v
                    for k, v in baseline.items()
                },
                **{
                    f"eeg_{k}": v
                    for k, v in eeg.items()
                }
            })

result = pd.DataFrame(records)

result.to_csv(
    OUT / "TASK_ONLY_LOSO_BASELINE.csv",
    index=False
)

metric_cols = [
    c for c in result.columns
    if c.startswith("task_only_") or c.startswith("eeg_")
]

summary = (
    result.groupby(["representation", "setting"])[metric_cols]
    .agg(["mean", "std"])
)

summary.to_csv(
    OUT / "TASK_ONLY_BASELINE_SUMMARY.csv"
)

mapping_check.to_csv(
    OUT / "TASK_LABEL_MAPPING.csv",
    index=False
)

print("\n========== TASK-ONLY BASELINE ==========")
print(
    result.groupby(["representation", "setting"])[
        ["task_only_accuracy", "eeg_accuracy",
         "task_only_macro_f1", "eeg_macro_f1"]
    ].mean().round(4)
)

print("\n========== OUTPUT ==========")
print("Task-label mapping:", OUT / "TASK_LABEL_MAPPING.csv")
print("LOSO baseline:", OUT / "TASK_ONLY_LOSO_BASELINE.csv")
print("Summary:", OUT / "TASK_ONLY_BASELINE_SUMMARY.csv")

print("\nTASK CONFOUNDING AUDIT COMPLETE")
