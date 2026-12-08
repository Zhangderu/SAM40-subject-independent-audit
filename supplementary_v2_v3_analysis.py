from pathlib import Path
import pandas as pd
import numpy as np

P = Path(
    "classification_outputs/day7_trial_inner_loso/"
    "paired_comparison"
)

m = pd.read_csv(P / "V2_V3_PAIRED_METRICS.csv")
p = pd.read_csv(P / "V2_V3_PAIRED_TRIAL_PREDICTIONS.csv")

# 1. C transition matrix
print("\n===== 1. C TRANSITION MATRICES =====")

for (rep, setting), g in m.groupby(
    ["representation", "setting"]
):
    print(f"\n{rep} / {setting}")
    print(pd.crosstab(g.C_v2, g.C_v3))

# 2. Prediction changes
print("\n===== 2. DISCORDANT TRIALS =====")

d = p[~p.prediction_agreement].copy()

print("Discordant trials:", len(d))
print(d[
    ["subject", "representation", "setting",
     "task", "trial", "true_label",
     "prediction_v2", "prediction_v3"]
].to_string(index=False))

# 3. Prediction change vs C change
print("\n===== 3. C CHANGE ASSOCIATION =====")

agreement = (
    p.groupby(["subject", "representation", "setting"])
    .prediction_agreement
    .agg(["count", "sum"])
    .reset_index()
)

agreement["changed_predictions"] = (
    agreement["count"] - agreement["sum"]
)

z = m.merge(
    agreement,
    on=["subject", "representation", "setting"],
    validate="one_to_one"
)

print(pd.crosstab(
    z.C_changed,
    z.changed_predictions > 0,
    rownames=["C changed"],
    colnames=["Prediction changed"]
))

print("\n===== 4. NONZERO PERFORMANCE DIFFERENCES =====")

for metric in ["trial_macro_f1", "trial_auroc"]:
    col = metric + "_diff"
    print("\n", metric)

    print(
        m.groupby(["representation", "setting"])
        .agg(
            n_nonzero=(col, lambda x: int((x != 0).sum())),
            n_improved=(col, lambda x: int((x > 0).sum())),
            n_worsened=(col, lambda x: int((x < 0).sum()))
        )
    )

# 5. Holm correction across all 12 comparisons
from scipy.stats import wilcoxon

raw_p = []

for metric in ["trial_macro_f1", "trial_auroc"]:
    for (rep, setting), g in m.groupby(
        ["representation", "setting"]
    ):
        x = g[metric + "_diff"].to_numpy()

        if np.all(x == 0):
            pv = 1.0
        else:
            pv = wilcoxon(
                x, zero_method="pratt",
                alternative="two-sided"
            ).pvalue

        raw_p.append({
            "metric": metric,
            "representation": rep,
            "setting": setting,
            "p_raw": pv
        })

q = pd.DataFrame(raw_p)
order = np.argsort(q.p_raw.to_numpy())
adjusted = np.empty(len(q))
running = 0.0

for rank, idx in enumerate(order):
    running = max(
        running,
        min(1.0, (len(q)-rank)*q.p_raw.iloc[idx])
    )
    adjusted[idx] = running

q["p_holm_12"] = adjusted

print("\n===== 5. HOLM ACROSS ALL 12 TESTS =====")
print(q.to_string(index=False))

q.to_csv(P / "V2_V3_HOLM_12_TESTS.csv", index=False)

print("\nSUPPLEMENTARY ANALYSIS COMPLETE")
