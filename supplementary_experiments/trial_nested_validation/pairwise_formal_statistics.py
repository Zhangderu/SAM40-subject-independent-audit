import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from itertools import combinations

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/PAIRWISE_FULL_LOSO"
)
INPUT = ROOT / "summary/SAM40_PAIRWISE_OUTER_METRICS.csv"
OUT = ROOT / "statistics/formal_pairwise"
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
MODELS = ["EEG_pairwise", "Task_trial_order_baseline"]

N_BOOT = 10000
rng = np.random.default_rng(42)

df = pd.read_csv(INPUT)

assert len(df) == 480
assert df.outer_subject.nunique() == 40
assert not df.duplicated(
    ["outer_subject", "representation", "setting", "model"]
).any()

assert set(df.model) == set(MODELS)

# --------------------------------------------------
# Subject-level paired data
# --------------------------------------------------

wide = df.pivot(
    index=["outer_subject", "representation", "setting"],
    columns="model",
    values=["pair_accuracy", "pair_balanced_accuracy"]
).reset_index()

wide.columns = [
    "_".join(str(x) for x in c if str(x) != "")
    if isinstance(c, tuple) else c
    for c in wide.columns
]

wide.to_csv(OUT / "SUBJECT_LEVEL_METRICS.csv", index=False)


def bootstrap_ci(x):
    x = np.asarray(x, dtype=float)
    samples = rng.choice(
        x, size=(N_BOOT, len(x)), replace=True
    ).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def paired_test(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b

    assert len(d) == 40
    assert np.isfinite(d).all()

    lo, hi = bootstrap_ci(d)

    if np.allclose(d, 0):
        stat, p, rbc = 0.0, 1.0, 0.0
    else:
        result = wilcoxon(
            a, b,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )
        stat, p = result.statistic, result.pvalue

        nz = d[d != 0]
        ranks = rankdata(np.abs(nz))
        w_pos = ranks[nz > 0].sum()
        w_neg = ranks[nz < 0].sum()
        rbc = (w_pos - w_neg) / (w_pos + w_neg)

    return {
        "n_subjects": len(d),
        "mean_difference": d.mean(),
        "median_difference": np.median(d),
        "ci_lower": lo,
        "ci_upper": hi,
        "wilcoxon_statistic": stat,
        "p_raw": p,
        "rank_biserial": rbc
    }


def holm(pvalues):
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


# --------------------------------------------------
# 1. Descriptive statistics
# --------------------------------------------------

descriptive = []

for (model, rep, setting), g in df.groupby(
    ["model", "representation", "setting"]
):
    for metric in [
        "pair_accuracy",
        "pair_balanced_accuracy",
        "pair_auroc"
    ]:
        x = g[metric].dropna().to_numpy(float)

        if len(x) == 0:
            continue

        lo, hi = bootstrap_ci(x)

        descriptive.append({
            "model": model,
            "representation": rep,
            "setting": setting,
            "metric": metric,
            "n_subjects": len(x),
            "mean": x.mean(),
            "sd": x.std(ddof=1),
            "median": np.median(x),
            "ci_lower": lo,
            "ci_upper": hi
        })

desc = pd.DataFrame(descriptive)
desc.to_csv(OUT / "PAIRWISE_DESCRIPTIVES.csv", index=False)

# --------------------------------------------------
# 2. EEG vs task-order baseline
# --------------------------------------------------

baseline_results = []

for rep in REPS:
    for setting in SETTINGS:
        g = df[
            (df.representation == rep) &
            (df.setting == setting)
        ]

        p = g.pivot(
            index="outer_subject",
            columns="model",
            values="pair_accuracy"
        )

        r = paired_test(
            p["EEG_pairwise"],
            p["Task_trial_order_baseline"]
        )

        baseline_results.append({
            "representation": rep,
            "setting": setting,
            **r
        })

baseline = pd.DataFrame(baseline_results)
baseline["p_holm"] = holm(baseline.p_raw)

baseline.to_csv(
    OUT / "EEG_VS_TASK_ORDER_BASELINE.csv",
    index=False
)

# --------------------------------------------------
# 3. Friedman representation comparison
# --------------------------------------------------

friedman_results = []
posthoc_results = []

for setting in SETTINGS:
    g = df[
        (df.setting == setting) &
        (df.model == "EEG_pairwise")
    ]

    p = g.pivot(
        index="outer_subject",
        columns="representation",
        values="pair_accuracy"
    )[REPS]

    stat, pv = friedmanchisquare(
        *[p[r].to_numpy() for r in REPS]
    )

    friedman_results.append({
        "setting": setting,
        "n_subjects": len(p),
        "chi_square": stat,
        "p_value": pv,
        "kendall_W": stat / (len(p) * (len(REPS)-1))
    })

    for a, b in combinations(REPS, 2):
        r = paired_test(p[a], p[b])
        posthoc_results.append({
            "setting": setting,
            "comparison": f"{a}_vs_{b}",
            **r
        })

friedman = pd.DataFrame(friedman_results)
posthoc = pd.DataFrame(posthoc_results)
posthoc["p_holm"] = holm(posthoc.p_raw)

friedman.to_csv(
    OUT / "FRIEDMAN_REPRESENTATION.csv", index=False
)
posthoc.to_csv(
    OUT / "REPRESENTATION_POSTHOC.csv", index=False
)

# --------------------------------------------------
# 4. Raw vs PCA64
# --------------------------------------------------

pca_results = []

g = df[df.model == "EEG_pairwise"]

for rep in REPS:
    p = g[g.representation == rep].pivot(
        index="outer_subject",
        columns="setting",
        values="pair_accuracy"
    )

    r = paired_test(p["pca64"], p["raw"])

    pca_results.append({
        "representation": rep,
        "comparison": "PCA64_minus_Raw",
        **r
    })

pca = pd.DataFrame(pca_results)
pca["p_holm"] = holm(pca.p_raw)

pca.to_csv(OUT / "RAW_VS_PCA64.csv", index=False)

# --------------------------------------------------
# 5. Print results
# --------------------------------------------------

print("\n========== DESCRIPTIVE RESULTS ==========")
print(desc.to_string(index=False))

print("\n========== EEG VS TASK-ORDER BASELINE ==========")
print(baseline.to_string(index=False))

print("\n========== FRIEDMAN ==========")
print(friedman.to_string(index=False))

print("\n========== REPRESENTATION POST-HOC ==========")
print(posthoc.to_string(index=False))

print("\n========== RAW VS PCA64 ==========")
print(pca.to_string(index=False))

print("\n========== OUTPUT ==========")
for f in sorted(OUT.glob("*.csv")):
    print(f.name, pd.read_csv(f).shape)

print("\nFORMAL STATISTICS COMPLETE")
