import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon

INPUT = Path("audit_outputs/SAM40_RATING_AUDIT.csv")
OUT = Path(
    "supplementary_experiments/trial_nested_validation/"
    "RATING_TEMPORAL_AUDIT"
)
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT).dropna(subset=["rating"]).copy()
df["rating"] = pd.to_numeric(df["rating"])

assert len(df) == 360
assert df.groupby(["subject", "task"]).size().eq(3).all()

records = []

for (subject, task), g in df.groupby(["subject", "task"]):
    g = g.sort_values("trial")
    r = g.rating.to_numpy()

    records.append({
        "subject": subject,
        "task": task,
        "T1": r[0],
        "T2": r[1],
        "T3": r[2],
        "delta_T2_T1": r[1] - r[0],
        "delta_T3_T2": r[2] - r[1],
        "delta_T3_T1": r[2] - r[0],
        "slope": np.polyfit([1, 2, 3], r, 1)[0],
    })

result = pd.DataFrame(records)

result.to_csv(
    OUT / "SUBJECT_TASK_RATING_TRAJECTORIES.csv",
    index=False
)

# Task-level descriptive statistics
summary = result.groupby("task").agg(
    n_subjects=("subject", "nunique"),
    mean_delta_21=("delta_T2_T1", "mean"),
    mean_delta_32=("delta_T3_T2", "mean"),
    mean_delta_31=("delta_T3_T1", "mean"),
    mean_slope=("slope", "mean"),
    sd_slope=("slope", "std"),
    increasing=("delta_T3_T1", lambda x: (x > 0).sum()),
    decreasing=("delta_T3_T1", lambda x: (x < 0).sum()),
    unchanged=("delta_T3_T1", lambda x: (x == 0).sum()),
).reset_index()

summary.to_csv(
    OUT / "TASK_TEMPORAL_SUMMARY.csv",
    index=False
)

# Subject-level paired tests, separately for each task
tests = []

for task, g in result.groupby("task"):
    for col in [
        "delta_T2_T1",
        "delta_T3_T2",
        "delta_T3_T1"
    ]:
        x = g[col].to_numpy()

        if np.all(x == 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = wilcoxon(
                x, alternative="two-sided",
                zero_method="wilcox"
            )

        tests.append({
            "task": task,
            "comparison": col,
            "mean_change": x.mean(),
            "median_change": np.median(x),
            "positive": int((x > 0).sum()),
            "negative": int((x < 0).sum()),
            "zero": int((x == 0).sum()),
            "wilcoxon_statistic": stat,
            "p_raw": p
        })

tests = pd.DataFrame(tests)

# Holm correction across the nine tests
p = tests.p_raw.to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))
running = 0

for rank, idx in enumerate(order):
    running = max(running, (len(p) - rank) * p[idx])
    adjusted[idx] = min(1.0, running)

tests["p_holm"] = adjusted

tests.to_csv(
    OUT / "TEMPORAL_TREND_TESTS.csv",
    index=False
)

print("\n========== TASK TEMPORAL SUMMARY ==========")
print(summary.to_string(index=False))

print("\n========== PAIRED TESTS ==========")
print(tests.to_string(index=False))

print("\n========== OUTPUT ==========")
for f in sorted(OUT.glob("*.csv")):
    print(f.name, pd.read_csv(f).shape)

print("\nRATING TEMPORAL AUDIT COMPLETE")
