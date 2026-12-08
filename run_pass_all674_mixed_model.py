from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.stats import chi2
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path("external_data/PASS/analysis")
RESULT = ROOT / "E1_E2_RESULTS"

df = pd.read_pickle(
    ROOT / "PASS_EEG_SUBJECT_CONDITION_MEANS.pkl"
)


features = sorted(
    c for c in df.columns
    if c.startswith("eegProc_")
)

assert len(features) == 674, (
    f"Expected 674 EEG features, got {len(features)}"
)

print("FULL FEATURE ANALYSIS:", len(features))

df = df.rename(columns={
    "stressLevel": "condition",
    "physicalLevel": "activity"
})

df["condition"] = pd.Categorical(
    df["condition"],
    categories=["LOW", "HIGH"]
)

df["activity"] = pd.Categorical(
    df["activity"],
    categories=["NO", "LOW", "HIGH"]
)

print("=" * 65)
print("PASS 46-SUBJECT MIXED MODEL SENSITIVITY")
print("=" * 65)

print("Subjects:", df.partId.nunique())
print("Observations:", len(df))
print("Candidate features:", len(features))

def fit_model(formula, data):
    last_error = None

    for method in ["lbfgs", "powell"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = smf.mixedlm(
                    formula,
                    data=data,
                    groups=data["partId"],
                    re_formula="1"
                )

                result = model.fit(
                    reml=False,
                    method=method,
                    maxiter=500,
                    disp=False
                )

            if result.converged:
                return result

            last_error = f"{method}: not converged"

        except Exception as exc:
            last_error = repr(exc)

    raise RuntimeError(last_error)


records = []
errors = []

for index, feature in enumerate(features, 1):

    data = df[
        ["partId", "condition", "activity", feature]
    ].rename(columns={feature: "value"}).dropna().copy()

    if (
        data.partId.nunique() < 30
        or data.condition.nunique() != 2
        or data.activity.nunique() != 3
    ):
        errors.append((feature, "Insufficient data"))
        continue

    try:
        # Same observations and random-intercept structure
        # are used for all nested model comparisons.
        full = fit_model(
            "value ~ C(condition) * C(activity)", data
        )

        additive = fit_model(
            "value ~ C(condition) + C(activity)", data
        )

        activity_only = fit_model(
            "value ~ C(activity)", data
        )

        condition_only = fit_model(
            "value ~ C(condition)", data
        )

        comparisons = [
            ("interaction", full, additive),
            ("condition", additive, activity_only),
            ("activity", additive, condition_only)
        ]

        for effect, larger, smaller in comparisons:

            df_diff = int(larger.k_fe - smaller.k_fe)

            lr = 2 * (larger.llf - smaller.llf)

            if df_diff <= 0 or lr < -1e-5:
                p = np.nan
            else:
                lr = max(0.0, lr)
                p = float(chi2.sf(lr, df_diff))

            records.append({
                "feature": feature,
                "effect": effect,
                "n_subjects": data.partId.nunique(),
                "n_observations": len(data),
                "LR": lr,
                "df": df_diff,
                "p_LRT": p,
                "random_intercept_variance":
                    float(full.cov_re.iloc[0, 0]),
                "residual_variance": float(full.scale)
            })

    except Exception as exc:
        errors.append((feature, repr(exc)))

    if index % 50 == 0 or index == len(features):
        print(f"Progress: {index}/{len(features)}")

result = pd.DataFrame(records)

if result.empty:
    raise RuntimeError("No successful mixed models")

result["q_BH_global_2022"] = np.nan
result["q_BH_within_effect"] = np.nan

valid = result["p_LRT"].notna()

result.loc[valid, "q_BH_global_2022"] = (
    multipletests(
        result.loc[valid, "p_LRT"],
        method="fdr_bh"
    )[1]
)

for effect, group in result.groupby("effect"):
    idx = group.index.intersection(
        result.index[valid]
    )

    if len(idx):
        result.loc[idx, "q_BH_within_effect"] = (
            multipletests(
                result.loc[idx, "p_LRT"],
                method="fdr_bh"
            )[1]
        )

result.to_csv(
    RESULT / "PASS_46_SUBJECT_MIXED_MODEL_ALL674.csv",
    index=False
)

pd.DataFrame(
    errors, columns=["feature", "reason"]
).to_csv(
    RESULT / "PASS_46_SUBJECT_MIXED_MODEL_ALL674_ERRORS.csv",
    index=False
)

print("\n========== FINAL SUMMARY ==========")

for effect, group in result.groupby("effect"):

    print("\n", effect)
    print("Tests:", len(group))
    print("Nominal p < .05:",
          int((group.p_LRT < .05).sum()))
    print("Candidate-set BH q < .05:",
          int((group.q_BH_global_2022 < .05).sum()))

    print(
        group.sort_values("p_LRT")[
            ["feature", "n_subjects",
             "LR", "p_LRT",
             "q_BH_global_2022"]
        ].head(8).to_string(index=False)
    )

print("\nSuccessful models:", len(result))
print("Errors:", len(errors))
print("OUTPUT:", RESULT)
print("MIXED MODEL ANALYSIS COMPLETE")
