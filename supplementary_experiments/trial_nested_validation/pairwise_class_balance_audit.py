import pandas as pd
from pathlib import Path

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/PAIRWISE_FULL_LOSO"
)

PRED = ROOT / "summary/SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
METRICS = ROOT / "summary/SAM40_PAIRWISE_OUTER_METRICS.csv"
OUT = ROOT / "statistics/formal_pairwise"

OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(PRED)
metrics = pd.read_csv(METRICS)

# Recover unique test labels, avoiding six repeated configurations.
labels = (
    pred[pred.model == "EEG_pairwise"]
    [["outer_subject", "pair_id", "task", "true_label"]]
    .drop_duplicates()
)

assert labels.pair_id.nunique() == 295

# Subject-level class distribution.
subject = (
    labels.groupby(["outer_subject", "true_label"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[0, 1], fill_value=0)
)

subject.columns = ["negative_pairs", "positive_pairs"]

subject["total_pairs"] = (
    subject.negative_pairs + subject.positive_pairs
)

subject["majority_baseline"] = (
    subject[["negative_pairs", "positive_pairs"]].max(axis=1)
    / subject.total_pairs
)

subject["minority_fraction"] = (
    subject[["negative_pairs", "positive_pairs"]].min(axis=1)
    / subject.total_pairs
)

print("\n========== SUBJECT CLASS BALANCE ==========")
print(subject.to_string())

print("\n========== SUMMARY ==========")
print(subject[
    ["total_pairs", "negative_pairs", "positive_pairs",
     "majority_baseline", "minority_fraction"]
].describe())

# Compare all six EEG configurations with majority baseline.
eeg = metrics[metrics.model == "EEG_pairwise"]

comparison = eeg.merge(
    subject[["majority_baseline"]],
    left_on="outer_subject",
    right_index=True
)

comparison["gain_over_majority"] = (
    comparison.pair_accuracy -
    comparison.majority_baseline
)

summary = (
    comparison.groupby(["representation", "setting"])
    .agg(
        mean_EEG_accuracy=("pair_accuracy", "mean"),
        mean_majority_baseline=("majority_baseline", "mean"),
        mean_gain=("gain_over_majority", "mean"),
        median_gain=("gain_over_majority", "median")
    )
    .reset_index()
)

print("\n========== EEG VS MAJORITY BASELINE ==========")
print(summary.to_string(index=False))

subject.to_csv(OUT / "SUBJECT_CLASS_BALANCE.csv")
comparison.to_csv(OUT / "EEG_VS_MAJORITY_BASELINE.csv", index=False)
summary.to_csv(OUT / "MAJORITY_BASELINE_SUMMARY.csv", index=False)

# Task-level label distribution.
task_balance = (
    labels.groupby(["outer_subject", "task", "true_label"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[0, 1], fill_value=0)
)

task_balance.columns = ["negative_pairs", "positive_pairs"]
task_balance.to_csv(OUT / "TASK_LEVEL_CLASS_BALANCE.csv")

print("\nCLASS BALANCE AUDIT COMPLETE")
