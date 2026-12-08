import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/full_loso"
)
SRC = ROOT / "summary/SAM40_NESTED_TRIAL_PREDICTIONS.csv"
OUT = ROOT / "statistics/error_attribution"
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]

rng = np.random.default_rng(42)
N_BOOT = 10000

df = pd.read_csv(SRC)

assert len(df) == 2880
assert df.outer_subject.nunique() == 40
assert df.trial_id.nunique() == 480
assert not df.duplicated(
    ["outer_subject", "representation", "setting", "trial_id"]
).any()

assert set(df.representation) == set(REPS)
assert set(df.setting) == set(SETTINGS)

# Verify task-label mapping
task_labels = df.groupby("task").true_label.nunique()
assert (task_labels == 1).all(), "Inconsistent task labels"

print("========== DATA VALIDATION ==========")
print("Rows:", len(df))
print("Subjects:", df.outer_subject.nunique())
print("Trials:", df.trial_id.nunique())
print("Task-label mapping:")
print(
    df.groupby("task").true_label.first().to_string()
)

df["error"] = (
    df.predicted_label != df.true_label
).astype(int)

# Bootstrap independent subjects, not individual trials
def bootstrap_ci(x):
    x = np.asarray(x, dtype=float)
    samples = rng.choice(
        x, size=(N_BOOT, len(x)), replace=True
    )
    return np.quantile(samples.mean(axis=1), [0.025, 0.975])

def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p)-rank)*p[idx])
        result[idx] = min(1.0, running)
    return np.minimum(result, 1.0)

# 1. Subject-level error distribution
subject_rows = []

for (setting, rep, sid), g in df.groupby(
    ["setting", "representation", "outer_subject"]
):
    subject_rows.append({
        "setting": setting,
        "representation": rep,
        "outer_subject": sid,
        "n_trials": len(g),
        "errors": int(g.error.sum()),
        "error_rate": g.error.mean(),
        "accuracy": 1-g.error.mean()
    })

subject_df = pd.DataFrame(subject_rows)

subject_df.to_csv(
    OUT / "ERROR_BY_SUBJECT.csv", index=False
)

# 2. Task-level performance, equal subject weighting
task_rows = []

for (setting, rep, task), g in df.groupby(
    ["setting", "representation", "task"]
):
    per_subject = (
        g.groupby("outer_subject")
        .apply(
            lambda x: 1-x.error.mean(),
            include_groups=False
        )
    )

    lo, hi = bootstrap_ci(per_subject.values)

    task_rows.append({
        "setting": setting,
        "representation": rep,
        "task": task,
        "true_label": int(g.true_label.iloc[0]),
        "n_trials": len(g),
        "n_subjects": len(per_subject),
        "subject_mean_accuracy": per_subject.mean(),
        "subject_sd_accuracy": per_subject.std(ddof=1),
        "ci_lower": lo,
        "ci_upper": hi
    })

task_df = pd.DataFrame(task_rows)

task_df.to_csv(
    OUT / "TASK_PERFORMANCE.csv", index=False
)

# 3. Overall confusion matrices
confusion_rows = []

for (setting, rep), g in df.groupby(
    ["setting", "representation"]
):
    y = g.true_label.to_numpy()
    p = g.predicted_label.to_numpy()

    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())

    sens = tp/(tp+fn) if tp+fn else np.nan
    spec = tn/(tn+fp) if tn+fp else np.nan

    f1_pos = (
        2*tp/(2*tp+fp+fn)
        if 2*tp+fp+fn else 0
    )
    f1_neg = (
        2*tn/(2*tn+fp+fn)
        if 2*tn+fp+fn else 0
    )

    confusion_rows.append({
        "setting": setting,
        "representation": rep,
        "n_trials": len(g),
        "TP": tp, "TN": tn,
        "FP": fp, "FN": fn,
        "sensitivity": sens,
        "specificity": spec,
        "macro_f1": (f1_pos+f1_neg)/2,
        "accuracy": (tp+tn)/len(g)
    })

pd.DataFrame(confusion_rows).to_csv(
    OUT / "CONDITION_CONFUSION.csv", index=False
)

# 4. Cross-representation error patterns
keys = [
    "outer_subject", "trial_id", "task",
    "true_label", "setting"
]

wide = df.pivot(
    index=keys,
    columns="representation",
    values="predicted_label"
).reset_index()

for rep in REPS:
    wide[rep+"_error"] = (
        wide[rep] != wide.true_label
    ).astype(int)

wide["error_pattern"] = (
    "T" + wide.time_error.astype(str) +
    "_F" + wide.frequency_error.astype(str) +
    "_TF" + wide.time_frequency_error.astype(str)
)

pattern = (
    wide.groupby(["setting", "error_pattern"])
    .size()
    .reset_index(name="n_trials")
)

pattern["proportion"] = (
    pattern["n_trials"] /
    pattern.groupby("setting").n_trials.transform("sum")
)

pattern.to_csv(
    OUT / "ERROR_PATTERN_COUNTS.csv", index=False
)

# 5. Pairwise error overlap and subject-clustered tests
pairs = [
    ("time", "frequency"),
    ("time", "time_frequency"),
    ("frequency", "time_frequency")
]

overlap_rows = []
test_rows = []

for setting in SETTINGS:
    sub = wide[wide.setting == setting].copy()

    for a, b in pairs:
        ea = sub[a+"_error"]
        eb = sub[b+"_error"]

        both_wrong = int(((ea == 1) & (eb == 1)).sum())
        only_a = int(((ea == 1) & (eb == 0)).sum())
        only_b = int(((ea == 0) & (eb == 1)).sum())
        both_correct = int(((ea == 0) & (eb == 0)).sum())

        union = both_wrong + only_a + only_b

        overlap_rows.append({
            "setting": setting,
            "comparison": f"{a}_vs_{b}",
            "both_wrong": both_wrong,
            "only_A_wrong": only_a,
            "only_B_wrong": only_b,
            "both_correct": both_correct,
            "error_jaccard": (
                both_wrong/union if union else np.nan
            ),
            "A_errors_rescued_by_B": (
                only_a/int(ea.sum()) if ea.sum() else np.nan
            ),
            "B_errors_rescued_by_A": (
                only_b/int(eb.sum()) if eb.sum() else np.nan
            )
        })

        # Paired differences in subject-level error rates
        subject_diff = (
            sub.assign(error_diff=ea.to_numpy()-eb.to_numpy())
            .groupby("outer_subject")["error_diff"]
            .mean()
        )

        d = subject_diff.to_numpy()
        lo, hi = bootstrap_ci(d)

        if np.allclose(d, 0):
            stat, p = 0.0, 1.0
        else:
            result = wilcoxon(d)
            stat, p = float(result.statistic), float(result.pvalue)

        test_rows.append({
            "setting": setting,
            "comparison": f"{a}_vs_{b}",
            "n_subjects": len(d),
            "mean_error_rate_difference_A_minus_B": d.mean(),
            "median_difference": np.median(d),
            "bootstrap_ci_lower": lo,
            "bootstrap_ci_upper": hi,
            "wilcoxon_statistic": stat,
            "p_raw": p
        })

overlap_df = pd.DataFrame(overlap_rows)
overlap_df.to_csv(
    OUT / "REPRESENTATION_ERROR_OVERLAP.csv", index=False
)

test_df = pd.DataFrame(test_rows)
test_df["p_holm"] = holm(test_df.p_raw)
test_df.to_csv(
    OUT / "PAIRWISE_ERROR_TESTS.csv", index=False
)

print("\n========== TASK PERFORMANCE ==========")
print(task_df.to_string(index=False))

print("\n========== ERROR PATTERNS ==========")
print(pattern.to_string(index=False))

print("\n========== ERROR OVERLAP ==========")
print(overlap_df.to_string(index=False))

print("\n========== PAIRED ERROR TESTS ==========")
print(test_df.to_string(index=False))

print("\n========== OUTPUT ==========")
for p in sorted(OUT.glob("*.csv")):
    print(p.name, pd.read_csv(p).shape)

print("\nERROR ATTRIBUTION COMPLETE")
