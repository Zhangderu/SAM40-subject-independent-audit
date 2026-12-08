import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path("supplementary_experiments/trial_nested_validation")
PERM = BASE / "PAIRWISE_PERMUTATION"
OUT = PERM / "TASK_SPECIFIC_ANALYSIS"
OUT.mkdir(parents=True, exist_ok=True)

ORIGINAL = BASE / "PAIRWISE_FULL_LOSO/summary/SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
MANIFEST = PERM / "PERMUTATION_MANIFEST.csv"

MODELS = ["EEG_pairwise", "Task_trial_order_baseline"]

def validate(df, name):
    required = [
        "outer_subject", "representation", "setting",
        "pair_id", "task", "true_label",
        "model", "predicted_label"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

    if df[required].isna().any().any():
        raise ValueError(f"{name}: missing required values")

    if set(df.model.unique()) != set(MODELS):
        raise ValueError(f"{name}: invalid model set")

    pair_keys = [
        "outer_subject",
        "representation",
        "setting",
        "pair_id"
    ]

    duplicate_keys = pair_keys + ["model"]

    if df.duplicated(duplicate_keys).any():
        raise ValueError(f"{name}: duplicate predictions within configuration")

    for _, g in df.groupby(pair_keys, sort=False):
        if len(g) != 2 or set(g.model) != set(MODELS):
            raise ValueError(f"{name}: invalid pair/model structure")

        if g.true_label.nunique() != 1 or g.task.nunique() != 1:
            raise ValueError(f"{name}: inconsistent pair metadata")


def load_permutation(pid):
    folder = PERM / "permutations" / f"P{pid:04d}"
    paths = sorted((folder / "configs").glob("*/outer_predictions.csv"))

    if len(paths) != 240:
        raise RuntimeError(
            f"P{pid:04d}: expected 240 configs, got {len(paths)}"
        )

    frames = []

    for path in paths:
        d = pd.read_csv(path)
        validate(d, str(path))

        if d.outer_subject.nunique() != 1:
            raise RuntimeError(f"Invalid subject: {path}")

        if d.representation.nunique() != 1:
            raise RuntimeError(f"Invalid representation: {path}")

        if d.setting.nunique() != 1:
            raise RuntimeError(f"Invalid setting: {path}")

        expected = (
            f"{d.outer_subject.iloc[0]}_"
            f"{d.representation.iloc[0]}_"
            f"{d.setting.iloc[0]}"
        )

        if path.parent.name != expected:
            raise RuntimeError(f"Configuration mismatch: {path}")

        d["configuration"] = expected
        d["permutation_id"] = pid
        frames.append(d)

    result = pd.concat(frames, ignore_index=True)

    if len(result) != 3540:
        raise RuntimeError(f"P{pid:04d}: invalid row count")

    if result.pair_id.nunique() != 295:
        raise RuntimeError(f"P{pid:04d}: invalid pair count")

    return result


# 1. Original experiment
print("Loading original predictions...", flush=True)

original = pd.read_csv(ORIGINAL)
validate(original, "ORIGINAL")

if len(original) != 3540:
    raise RuntimeError("Original row count mismatch")

original["configuration"] = (
    original.outer_subject.astype(str) + "_"
    + original.representation.astype(str) + "_"
    + original.setting.astype(str)
)
original["permutation_id"] = 0

if original.configuration.nunique() != 240:
    raise RuntimeError("Original configuration count mismatch")

frames = [original]

# 2. Load completed permutations
manifest = pd.read_csv(MANIFEST)

completed = manifest[
    (manifest.status == "COMPLETE")
    & (manifest.completed_configurations == 240)
].sort_values("permutation_id")

if completed.permutation_id.duplicated().any():
    raise RuntimeError("Duplicate permutation IDs")

print("Completed permutations:", len(completed))

for row in completed.itertuples():
    pid = int(row.permutation_id)
    print(f"Loading P{pid:04d}...", flush=True)
    frames.append(load_permutation(pid))

all_pred = pd.concat(frames, ignore_index=True)

print("Total rows:", len(all_pred))

# 3. Calculate task-level subject metrics
all_pred["correct"] = (
    all_pred.true_label.astype(int)
    == all_pred.predicted_label.astype(int)
)

GROUPS = [
    "permutation_id", "configuration",
    "outer_subject", "representation",
    "setting", "task", "model"
]

records = []

for keys, g in all_pred.groupby(GROUPS, sort=False):
    y = g.true_label.to_numpy(dtype=int)
    pred = g.predicted_label.to_numpy(dtype=int)

    pos = y == 1
    neg = y == 0

    ba = np.nan
    if pos.any() and neg.any():
        ba = (
            np.mean(pred[pos] == 1)
            + np.mean(pred[neg] == 0)
        ) / 2

    records.append({
        **dict(zip(GROUPS, keys)),
        "accuracy": np.mean(y == pred),
        "balanced_accuracy": ba,
        "n_pairs": len(y),
        "positive_fraction": np.mean(y)
    })

metrics = pd.DataFrame(records)

INDEX = GROUPS[:-1]

def make_pivot(column):
    return metrics.pivot(
        index=INDEX,
        columns="model",
        values=column
    )

acc = make_pivot("accuracy")
bal = make_pivot("balanced_accuracy")
counts = make_pivot("n_pairs")
posfrac = make_pivot("positive_fraction")

if not (counts.EEG_pairwise == counts.Task_trial_order_baseline).all():
    raise RuntimeError("Model test counts do not match")

subject = pd.DataFrame(index=acc.index)

subject["eeg_accuracy"] = acc.EEG_pairwise
subject["baseline_accuracy"] = acc.Task_trial_order_baseline
subject["gain_accuracy"] = (
    subject.eeg_accuracy - subject.baseline_accuracy
)

subject["eeg_balanced_accuracy"] = bal.EEG_pairwise
subject["baseline_balanced_accuracy"] = (
    bal.Task_trial_order_baseline
)
subject["gain_balanced_accuracy"] = (
    subject.eeg_balanced_accuracy
    - subject.baseline_balanced_accuracy
)

subject["n_pairs"] = counts.EEG_pairwise
subject["positive_fraction"] = posfrac.EEG_pairwise

subject = subject.reset_index()

subject.to_csv(
    OUT / "TASK_SUBJECT_METRICS.csv",
    index=False
)

# 4. Equal-subject-weighted task summary
SUMMARY_GROUPS = [
    "permutation_id", "representation",
    "setting", "task"
]

summary = subject.groupby(
    SUMMARY_GROUPS, as_index=False
).agg(
    n_subjects=("outer_subject", "nunique"),
    eeg_accuracy=("eeg_accuracy", "mean"),
    baseline_accuracy=("baseline_accuracy", "mean"),
    gain_accuracy=("gain_accuracy", "mean"),
    median_gain=("gain_accuracy", "median"),
    gain_sd=("gain_accuracy", "std"),
    eeg_balanced_accuracy=("eeg_balanced_accuracy", "mean"),
    baseline_balanced_accuracy=(
        "baseline_balanced_accuracy", "mean"
    ),
    balanced_gain=("gain_balanced_accuracy", "mean"),
    mean_test_pairs=("n_pairs", "mean")
)

summary.to_csv(
    OUT / "TASK_LEVEL_SUMMARY.csv",
    index=False
)

# 5. Compare observed results against permutation null
observed = summary[summary.permutation_id == 0]
null = summary[summary.permutation_id > 0]

tests = []

for r in observed.itertuples():
    q = null[
        (null.representation == r.representation)
        & (null.setting == r.setting)
        & (null.task == r.task)
    ]

    values = q.gain_accuracy.dropna().to_numpy()
    B = len(values)

    if B == 0:
        continue

    null_mean = np.mean(values)

    p_upper = (
        1 + np.sum(values >= r.gain_accuracy)
    ) / (B + 1)

    p_two = (
        1 + np.sum(
            np.abs(values - null_mean)
            >= abs(r.gain_accuracy - null_mean)
        )
    ) / (B + 1)

    tests.append({
        "representation": r.representation,
        "setting": r.setting,
        "task": r.task,
        "n_subjects": r.n_subjects,
        "B_completed": B,
        "observed_gain": r.gain_accuracy,
        "null_mean": null_mean,
        "null_sd": np.std(values, ddof=1),
        "null_q025": np.quantile(values, 0.025),
        "null_q975": np.quantile(values, 0.975),
        "p_upper_raw": p_upper,
        "p_two_sided_raw": p_two
    })

tests = pd.DataFrame(tests)

tests.to_csv(
    OUT / "TASK_PERMUTATION_COMPARISON.csv",
    index=False
)

print("\n========== TASK SUMMARY ==========")
print(
    summary[summary.permutation_id == 0]
    .to_string(index=False)
)

print("\n========== OBSERVED VS PERMUTATION ==========")
print(tests.to_string(index=False))

print("\n========== OUTPUT ==========")
for p in sorted(OUT.glob("*.csv")):
    print(p.name, pd.read_csv(p).shape)

print("\nTASK-SPECIFIC ANALYSIS COMPLETE")
