import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, spearmanr

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/full_loso"
)
INPUT = ROOT / "summary/SAM40_NESTED_OUTER_METRICS.csv"
OUT = ROOT / "statistics/subject_heterogeneity"
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
METRICS = ["trial_macro_f1", "trial_balanced_accuracy",
           "trial_auroc", "trial_accuracy"]

rng = np.random.default_rng(42)

df = pd.read_csv(INPUT)

assert len(df) == 240
assert df.outer_subject.nunique() == 40
assert not df.duplicated(
    ["outer_subject", "representation", "setting"]
).any()

def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0
    for rank, idx in enumerate(order):
        running = max(running, (len(p)-rank)*p[idx])
        out[idx] = min(1.0, running)
    return out

def bootstrap_ci(x):
    x = np.asarray(x, float)
    samples = rng.choice(
        x, size=(10000, len(x)), replace=True
    )
    return np.quantile(samples.mean(axis=1), [0.025, 0.975])

matrices = []
heterogeneity = []
pca_response = []
rank_consistency = []

for metric in METRICS:

    wide = df.pivot(
        index="outer_subject",
        columns=["representation", "setting"],
        values=metric
    )

    conditions = [
        (r, s) for r in REPS for s in SETTINGS
    ]

    assert wide[conditions].notna().all().all()

    # 1. Subject-condition matrix
    for sid, row in wide.iterrows():
        record = {
            "outer_subject": sid,
            "metric": metric
        }
        for r, s in conditions:
            record[f"{r}_{s}"] = row[(r, s)]
        matrices.append(record)

    # 2. Between-subject heterogeneity
    all_values = wide[conditions]

    for sid, row in all_values.iterrows():
        heterogeneity.append({
            "outer_subject": sid,
            "metric": metric,
            "subject_mean": row.mean(),
            "subject_sd_across_conditions": row.std(ddof=1),
            "subject_min": row.min(),
            "subject_max": row.max(),
            "subject_range": row.max()-row.min()
        })

    # 3. PCA response for each representation
    records = []

    for rep in REPS:
        delta = (
            wide[(rep, "pca64")] -
            wide[(rep, "raw")]
        ).to_numpy()

        lo, hi = bootstrap_ci(delta)

        if np.allclose(delta, 0):
            stat, p = 0.0, 1.0
        else:
            result = wilcoxon(
                delta, alternative="two-sided",
                zero_method="wilcox"
            )
            stat, p = float(result.statistic), float(result.pvalue)

        records.append({
            "metric": metric,
            "representation": rep,
            "n_subjects": len(delta),
            "mean_PCA_gain": delta.mean(),
            "median_PCA_gain": np.median(delta),
            "sd_PCA_gain": delta.std(ddof=1),
            "positive_subjects": int((delta > 0).sum()),
            "negative_subjects": int((delta < 0).sum()),
            "unchanged_subjects": int((delta == 0).sum()),
            "bootstrap_ci_lower": lo,
            "bootstrap_ci_upper": hi,
            "wilcoxon_statistic": stat,
            "p_raw": p
        })

    adjusted = holm([r["p_raw"] for r in records])

    for r, p_adj in zip(records, adjusted):
        r["p_holm"] = p_adj
        pca_response.append(r)

    # 4. Subject ranking consistency
    records = []

    for setting in SETTINGS:
        for i in range(3):
            for j in range(i+1, 3):
                a, b = REPS[i], REPS[j]

                rho, p = spearmanr(
                    wide[(a, setting)],
                    wide[(b, setting)]
                )

                records.append({
                    "metric": metric,
                    "setting": setting,
                    "comparison": f"{a}_vs_{b}",
                    "spearman_rho": rho,
                    "p_raw": p
                })

    adjusted = holm([r["p_raw"] for r in records])

    for r, p_adj in zip(records, adjusted):
        r["p_holm"] = p_adj
        rank_consistency.append(r)

pd.DataFrame(matrices).to_csv(
    OUT / "SUBJECT_CONDITION_MATRIX.csv", index=False
)

pd.DataFrame(heterogeneity).to_csv(
    OUT / "SUBJECT_HETEROGENEITY.csv", index=False
)

pd.DataFrame(pca_response).to_csv(
    OUT / "PCA_SUBJECT_RESPONSE.csv", index=False
)

pd.DataFrame(rank_consistency).to_csv(
    OUT / "SUBJECT_RANK_CONSISTENCY.csv", index=False
)

print("\n========== PCA SUBJECT RESPONSE ==========")
print(pd.DataFrame(pca_response).to_string(index=False))

print("\n========== SUBJECT RANK CONSISTENCY ==========")
print(pd.DataFrame(rank_consistency).to_string(index=False))

print("\n========== OUTPUT ==========")
for p in sorted(OUT.glob("*.csv")):
    print(p.name, pd.read_csv(p).shape)

print("\nSUBJECT HETEROGENEITY ANALYSIS COMPLETE")
