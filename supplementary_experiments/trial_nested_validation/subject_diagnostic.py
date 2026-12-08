import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/PAIRWISE_FULL_LOSO"
)

OUT = ROOT / "statistics/subject_diagnostic"
OUT.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(
    ROOT / "summary/SAM40_PAIRWISE_OUTER_METRICS.csv"
)

pred = pd.read_csv(
    ROOT / "summary/SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
)

# 1. Pair EEG and baseline results
wide = metrics.pivot(
    index=["outer_subject", "representation", "setting"],
    columns="model",
    values="pair_accuracy"
).reset_index()

wide["gain"] = (
    wide["EEG_pairwise"]
    - wide["Task_trial_order_baseline"]
)

# 2. Subject-level consistency across six configurations
subject = wide.groupby("outer_subject").agg(
    eeg_mean=("EEG_pairwise", "mean"),
    baseline_mean=("Task_trial_order_baseline", "mean"),
    gain_mean=("gain", "mean"),
    gain_median=("gain", "median"),
    gain_sd=("gain", "std"),
    configurations_better=("gain", lambda x: (x > 0).sum()),
    configurations_worse=("gain", lambda x: (x < 0).sum()),
    configurations_tied=("gain", lambda x: (x == 0).sum()),
).reset_index()

subject = subject.sort_values("gain_mean", ascending=False)

subject.to_csv(
    OUT / "SUBJECT_OVERALL_DIAGNOSTICS.csv", index=False
)

# 3. Representation-specific subject response
rep = wide.groupby(
    ["outer_subject", "representation"]
).agg(
    eeg_mean=("EEG_pairwise", "mean"),
    baseline_mean=("Task_trial_order_baseline", "mean"),
    gain=("gain", "mean"),
).reset_index()

rep.to_csv(
    OUT / "SUBJECT_REPRESENTATION_DIAGNOSTICS.csv",
    index=False
)

# 4. Task-specific results from outer predictions
eeg = pred[pred.model == "EEG_pairwise"].copy()
base = pred[pred.model == "Task_trial_order_baseline"].copy()

keys = [
    "outer_subject", "representation", "setting",
    "pair_id", "task"
]

assert not eeg.duplicated(keys).any()
assert not base.duplicated(keys).any()

eeg["correct"] = (
    eeg.true_label == eeg.predicted_label
).astype(int)

base["correct"] = (
    base.true_label == base.predicted_label
).astype(int)

joined = eeg[keys + ["correct"]].merge(
    base[keys + ["correct"]],
    on=keys,
    suffixes=("_eeg", "_baseline"),
    validate="one_to_one"
)

joined["gain"] = (
    joined.correct_eeg - joined.correct_baseline
)

task = joined.groupby(
    ["outer_subject", "task", "representation", "setting"]
).agg(
    n_pairs=("gain", "size"),
    eeg_accuracy=("correct_eeg", "mean"),
    baseline_accuracy=("correct_baseline", "mean"),
    gain=("gain", "mean"),
).reset_index()

task.to_csv(
    OUT / "TASK_LEVEL_DIAGNOSTICS.csv",
    index=False
)

task_summary = task.groupby(
    ["task", "representation", "setting"]
).agg(
    n_subjects=("outer_subject", "nunique"),
    mean_eeg_accuracy=("eeg_accuracy", "mean"),
    mean_baseline_accuracy=("baseline_accuracy", "mean"),
    mean_gain=("gain", "mean"),
).reset_index()

task_summary.to_csv(
    OUT / "TASK_SUMMARY.csv", index=False
)

# 5. Trial-pair type diagnostics
pair_type = joined.merge(
    eeg[keys + ["pair_type"]].drop_duplicates(),
    on=keys,
    validate="one_to_one"
).groupby(
    ["pair_type", "representation", "setting"]
).agg(
    n_pairs=("gain", "size"),
    eeg_accuracy=("correct_eeg", "mean"),
    baseline_accuracy=("correct_baseline", "mean"),
    gain=("gain", "mean"),
).reset_index()

pair_type.to_csv(
    OUT / "TRIAL_PAIR_TYPE_DIAGNOSTICS.csv",
    index=False
)

print("\n========== TOP SUBJECTS ==========")
print(subject.head(10).to_string(index=False))

print("\n========== BOTTOM SUBJECTS ==========")
print(subject.tail(10).to_string(index=False))

print("\n========== SUBJECT GAIN DISTRIBUTION ==========")
print(subject.gain_mean.describe())

print("\n========== TASK SUMMARY ==========")
print(task_summary.to_string(index=False))

print("\n========== TRIAL PAIR TYPE ==========")
print(pair_type.to_string(index=False))

print("\n========== OUTPUT ==========")
for p in sorted(OUT.glob("*.csv")):
    print(p.name, pd.read_csv(p).shape)

print("\nSUBJECT DIAGNOSTICS COMPLETE")
