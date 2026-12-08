from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

ROOT = Path(
    "classification_outputs/day7_trial_inner_loso/"
    "paired_comparison"
)

INPUT = ROOT / "V2_V3_PAIRED_METRICS.csv"
OUT = ROOT / "V2_V3_INFERENTIAL_STATISTICS.csv"

df = pd.read_csv(INPUT)

rng = np.random.default_rng(20261206)

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n)
    running = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (n-rank)*p[idx])
        running = max(running, value)
        adjusted[idx] = running

    return adjusted

def paired_effect(d):
    d = np.asarray(d, dtype=float)
    nz = d[d != 0]

    if len(nz) == 0:
        return 0.0

    ranks = rankdata(np.abs(nz))
    positive = ranks[nz > 0].sum()
    negative = ranks[nz < 0].sum()

    return (positive-negative)/(positive+negative)

def bootstrap_ci(d, n_boot=20000):
    d = np.asarray(d, dtype=float)

    if np.all(d == 0):
        return 0.0, 0.0

    samples = rng.choice(
        d, size=(n_boot, len(d)), replace=True
    )
    means = samples.mean(axis=1)

    return tuple(np.quantile(means, [0.025, 0.975]))

results = []

for metric in ["trial_macro_f1", "trial_auroc"]:

    metric_results = []

    for (rep, setting), group in df.groupby(
        ["representation", "setting"]
    ):

        group = group.sort_values("subject")
        d = group[f"{metric}_diff"].to_numpy(dtype=float)

        assert len(d) == 40
        assert np.isfinite(d).all()

        if np.all(d == 0):
            statistic, pvalue = 0.0, 1.0
        else:
            test = wilcoxon(
                d,
                zero_method="pratt",
                alternative="two-sided",
                method="auto"
            )
            statistic = float(test.statistic)
            pvalue = float(test.pvalue)

        ci_low, ci_high = bootstrap_ci(d)

        metric_results.append({
            "metric": metric,
            "representation": rep,
            "setting": setting,
            "n_subjects": len(d),
            "v3_better": int((d > 0).sum()),
            "unchanged": int((d == 0).sum()),
            "v3_worse": int((d < 0).sum()),
            "mean_difference": float(d.mean()),
            "median_difference": float(np.median(d)),
            "sd_difference": float(d.std(ddof=1)),
            "ci95_lower": ci_low,
            "ci95_upper": ci_high,
            "wilcoxon_statistic": statistic,
            "p_raw": pvalue,
            "rank_biserial": paired_effect(d)
        })

    # Holm correction separately for each prespecified outcome
    adjusted = holm_adjust([
        r["p_raw"] for r in metric_results
    ])

    for r, p_adj in zip(metric_results, adjusted):
        r["p_holm"] = float(p_adj)
        r["significant_holm_0.05"] = p_adj < 0.05

        results.append(r)

result = pd.DataFrame(results)
result.to_csv(OUT, index=False)

print("\n========== INFERENTIAL STATISTICS ==========")
print(result.to_string(index=False))

print("\n========== SUMMARY ==========")

for metric, group in result.groupby("metric"):
    print("\n", metric)
    print("Holm significant:", group["significant_holm_0.05"].sum(), "/ 6")

print("\nOUTPUT:", OUT)
print("STATISTICAL ANALYSIS COMPLETE")
