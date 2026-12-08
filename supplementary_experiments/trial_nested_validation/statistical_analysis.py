import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

ROOT = Path(__file__).resolve().parent / "full_loso"
OUT = ROOT / "statistics"
OUT.mkdir(exist_ok=True)

INPUT = ROOT / "summary/SAM40_NESTED_OUTER_METRICS.csv"

df = pd.read_csv(INPUT)

REPS = ["time", "frequency", "time_frequency"]

METRICS = [
    "trial_macro_f1",
    "trial_balanced_accuracy",
    "trial_auroc",
    "trial_accuracy",
    "window_macro_f1",
    "window_balanced_accuracy",
    "window_auroc"
]

rng = np.random.default_rng(42)

# --------------------------------------------------
# 1. Input integrity
# --------------------------------------------------

assert len(df) == 240
assert df["outer_subject"].nunique() == 40
assert df["representation"].nunique() == 3
assert df["setting"].nunique() == 2

assert not df.duplicated(
    ["outer_subject", "representation", "setting"]
).any()

print("INPUT PASS:", df.shape)

# --------------------------------------------------
# 2. Descriptive statistics
# --------------------------------------------------

summary = []

for metric in METRICS:
    for setting in ["raw", "pca64"]:
        for rep in REPS:

            x = pd.to_numeric(
                df.loc[
                    (df.setting == setting) &
                    (df.representation == rep),
                    metric
                ],
                errors="coerce"
            ).dropna()

            mean = x.mean()
            sd = x.std(ddof=1)

            summary.append({
                "metric": metric,
                "setting": setting,
                "representation": rep,
                "n": len(x),
                "mean": mean,
                "sd": sd,
                "median": x.median(),
                "q1": x.quantile(0.25),
                "q3": x.quantile(0.75),
                "cv": sd / abs(mean) if mean != 0 else np.nan
            })

pd.DataFrame(summary).to_csv(
    OUT / "DESCRIPTIVE_STATISTICS.csv", index=False
)

# --------------------------------------------------
# 3. Statistical helpers
# --------------------------------------------------

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (m-rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running

    return adjusted


def paired_effect(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]

    if len(d) == 0:
        return 0.0

    ranks = rankdata(np.abs(d))
    wplus = ranks[d > 0].sum()
    wminus = ranks[d < 0].sum()

    return (wplus-wminus)/(wplus+wminus)


def bootstrap_ci(a, b, n_boot=10000):
    d = np.asarray(a)-np.asarray(b)
    n = len(d)

    samples = rng.integers(
        0, n, size=(n_boot, n)
    )

    boot = d[samples].mean(axis=1)

    return (
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975))
    )


def pair_test(a, b, metric, setting, comparison):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    assert len(a) == len(b)
    assert len(a) >= 2

    d = a-b

    if np.allclose(d, 0):
        stat, p = 0.0, 1.0
    else:
        result = wilcoxon(
            a, b,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )
        stat, p = float(result.statistic), float(result.pvalue)

    lo, hi = bootstrap_ci(a, b)

    return {
        "metric": metric,
        "setting": setting,
        "comparison": comparison,
        "n_subjects": len(a),
        "mean_difference": float(d.mean()),
        "median_difference": float(np.median(d)),
        "bootstrap_ci_lower": lo,
        "bootstrap_ci_upper": hi,
        "wilcoxon_statistic": stat,
        "p_raw": p,
        "rank_biserial": paired_effect(a, b)
    }

# --------------------------------------------------
# 4. Friedman and pairwise comparisons
# --------------------------------------------------

friedman_records = []
pair_records = []

for metric in METRICS:

    for setting in ["raw", "pca64"]:

        sub = df[df.setting == setting].copy()

        pivot = sub.pivot(
            index="outer_subject",
            columns="representation",
            values=metric
        )

        pivot = pivot[REPS].dropna()

        if len(pivot) < 2:
            continue

        result = friedmanchisquare(
            *[pivot[r].values for r in REPS]
        )

        W = (
            float(result.statistic) /
            (len(pivot)*(len(REPS)-1))
        )

        friedman_records.append({
            "metric": metric,
            "setting": setting,
            "n_subjects": len(pivot),
            "chi_square": float(result.statistic),
            "p_value": float(result.pvalue),
            "kendall_W": W
        })

        for i in range(3):
            for j in range(i+1, 3):

                a, b = REPS[i], REPS[j]

                pair_records.append(
                    pair_test(
                        pivot[a], pivot[b],
                        metric, setting,
                        f"{a}_vs_{b}"
                    )
                )

# --------------------------------------------------
# 5. Raw versus PCA sensitivity
# --------------------------------------------------

for metric in METRICS:

    sub = df.pivot(
        index="outer_subject",
        columns=["representation", "setting"],
        values=metric
    )

    for rep in REPS:

        a = sub[(rep, "raw")]
        b = sub[(rep, "pca64")]

        valid = a.notna() & b.notna()

        pair_records.append(
            pair_test(
                a[valid], b[valid],
                metric, "raw_vs_pca64",
                rep
            )
        )

# --------------------------------------------------
# 6. Holm correction
# --------------------------------------------------

pairs = pd.DataFrame(pair_records)

pairs["p_holm"] = np.nan

# Three representation comparisons form one family
# for each metric and setting.
for (metric, setting), idx in pairs[
    pairs.setting.isin(["raw", "pca64"])
].groupby(["metric", "setting"]).groups.items():

    pairs.loc[idx, "p_holm"] = holm_adjust(
        pairs.loc[idx, "p_raw"].values
    )

# Three Raw-vs-PCA comparisons form another family
for metric, idx in pairs[
    pairs.setting == "raw_vs_pca64"
].groupby("metric").groups.items():

    pairs.loc[idx, "p_holm"] = holm_adjust(
        pairs.loc[idx, "p_raw"].values
    )

friedman = pd.DataFrame(friedman_records)

friedman.to_csv(
    OUT / "FRIEDMAN_TESTS.csv", index=False
)

pairs.to_csv(
    OUT / "PAIRED_WILCOXON_BOOTSTRAP.csv", index=False
)

# --------------------------------------------------
# 7. Final report
# --------------------------------------------------

with open(OUT / "STATISTICAL_REPORT.txt", "w") as f:

    f.write("SAM40 TRIAL-LEVEL NESTED LOSO\n")
    f.write("="*60 + "\n\n")

    f.write("PRIMARY METRIC: trial_macro_f1\n")
    f.write("STATISTICAL UNIT: independent held-out subjects\n")
    f.write("SUBJECT COUNT: 40\n\n")

    f.write("FRIEDMAN TESTS\n")
    f.write(friedman.to_string(index=False))
    f.write("\n\nPAIRWISE TESTS\n")
    f.write(pairs.to_string(index=False))

print("\nSTATISTICS COMPLETE")
print("Output:", OUT)

print("\nPRIMARY FRIEDMAN RESULTS")
print(
    friedman[
        friedman.metric == "trial_macro_f1"
    ].to_string(index=False)
)

print("\nPRIMARY PAIRWISE RESULTS")
print(
    pairs[
        (pairs.metric == "trial_macro_f1") &
        (pairs.setting.isin(["raw", "pca64"]))
    ].to_string(index=False)
)

print("\nALL STATISTICAL FILES GENERATED")
