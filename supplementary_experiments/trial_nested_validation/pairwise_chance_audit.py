import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/PAIRWISE_FULL_LOSO"
)

INPUT = ROOT / "summary/SAM40_PAIRWISE_OUTER_METRICS.csv"
OUT = ROOT / "statistics/formal_pairwise"
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]

df = pd.read_csv(INPUT)
rng = np.random.default_rng(42)

def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty(len(p))
    running = 0.0

    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p)-rank)*p[idx]))
        result[idx] = running

    return result

def bootstrap(x, n=10000):
    samples = rng.choice(
        x, size=(n, len(x)), replace=True
    ).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])

results = []
counts = []

eeg = df[df.model == "EEG_pairwise"]

for (rep, setting), g in eeg.groupby(
    ["representation", "setting"]
):
    g = g.sort_values("outer_subject")

    x = g.pair_accuracy.to_numpy(float)
    n = len(x)

    lo, hi = bootstrap(x)

    test = wilcoxon(
        x - 0.5,
        alternative="two-sided",
        zero_method="wilcox"
    )

    results.append({
        "representation": rep,
        "setting": setting,
        "n_subjects": n,
        "mean_accuracy": x.mean(),
        "sd": x.std(ddof=1),
        "ci_lower": lo,
        "ci_upper": hi,
        "subjects_above_50": int((x > 0.5).sum()),
        "subjects_equal_50": int(np.isclose(x, 0.5).sum()),
        "subjects_below_50": int((x < 0.5).sum()),
        "wilcoxon_statistic": test.statistic,
        "p_raw": test.pvalue
    })

    counts.extend([
        {
            "representation": rep,
            "setting": setting,
            "outer_subject": row.outer_subject,
            "test_pairs": row.n_test_pairs,
            "pair_accuracy": row.pair_accuracy
        }
        for row in g.itertuples()
    ])

result = pd.DataFrame(results)
result["p_holm"] = holm(result.p_raw)

count_df = pd.DataFrame(counts)

print("\n========== EEG VS CHANCE ==========")
print(result.to_string(index=False))

print("\n========== TEST PAIR COUNTS ==========")
print(
    count_df.groupby(["representation", "setting"])
    .test_pairs.agg(["min", "median", "max", "mean"])
)

print("\n========== SUBJECT PAIR COUNT DISTRIBUTION ==========")
print(count_df.groupby("test_pairs").size())

result.to_csv(
    OUT / "EEG_VS_CHANCE.csv", index=False
)

count_df.to_csv(
    OUT / "SUBJECT_TEST_PAIR_COUNTS.csv", index=False
)

# Check whether baseline is identical across all six configurations.
baseline = df[
    df.model == "Task_trial_order_baseline"
].pivot(
    index="outer_subject",
    columns=["representation", "setting"],
    values="pair_accuracy"
)

print("\nBaseline subject-wise identical:",
      np.allclose(baseline.to_numpy(),
                  baseline.iloc[:, 0].to_numpy()[:, None]))

print("\nCHANCE AUDIT COMPLETE")
