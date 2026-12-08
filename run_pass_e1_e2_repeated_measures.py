from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.linalg import helmert
from scipy.stats import f as f_dist
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path("external_data/PASS/analysis")
INPUT = ROOT / "PASS_EEG_COMPLETE_CASE_37.pkl"
OUTPUT = ROOT / "E1_E2_RESULTS"

OUTPUT.mkdir(parents=True, exist_ok=True)

STRESS = ["LOW", "HIGH"]
ACTIVITY = ["NO", "LOW", "HIGH"]

MIN_SUBJECTS = 30

print("=" * 70)
print("PASS E1 + E2 REPEATED-MEASURES ANALYSIS")
print("=" * 70)

df = pd.read_pickle(INPUT)

features = [
    c for c in df.columns
    if c.startswith("eegProc_")
]

assert df["partId"].nunique() == 37
assert len(df) == 222
assert len(features) == 674

print("Subjects:", df["partId"].nunique())
print("Observations:", len(df))
print("EEG features:", len(features))

# Orthogonal contrasts
C_STRESS = helmert(2, full=False)
C_ACTIVITY = helmert(3, full=False)


def gg_epsilon(scores):
    """Greenhouse-Geisser epsilon from subject-level contrasts."""
    scores = np.asarray(scores, dtype=float)

    covariance = np.atleast_2d(
        np.cov(scores, rowvar=False, ddof=1)
    )

    d = covariance.shape[0]
    trace = np.trace(covariance)
    trace_square = np.trace(covariance @ covariance)

    if d <= 1 or trace_square <= 1e-15:
        return 1.0

    epsilon = trace ** 2 / (d * trace_square)

    return float(np.clip(epsilon, 1.0 / d, 1.0))


records = []
errors = []

expected_columns = pd.MultiIndex.from_product(
    [STRESS, ACTIVITY],
    names=["stressLevel", "physicalLevel"]
)

for index, feature in enumerate(features, 1):

    pivot = df.pivot(
        index="partId",
        columns=["stressLevel", "physicalLevel"],
        values=feature
    ).reindex(columns=expected_columns)

    values = pivot.to_numpy(dtype=float)

    # Require all six conditions for each analyzed subject
    valid = np.isfinite(values).all(axis=1)

    values = values[valid]
    subjects = pivot.index.to_numpy()[valid]

    n = len(subjects)

    if n < MIN_SUBJECTS:
        errors.append((feature, f"Insufficient N={n}"))
        continue

    # Shape: subjects x stress(2) x activity(3)
    Y = values.reshape(n, 2, 3)

    long = pd.DataFrame({
        "partId": np.repeat(subjects, 6),
        "stressLevel": np.tile(
            np.repeat(STRESS, 3), n
        ),
        "physicalLevel": np.tile(
            ACTIVITY, n * 2
        ),
        "value": values.reshape(-1)
    })

    try:
        result = AnovaRM(
            data=long,
            depvar="value",
            subject="partId",
            within=["stressLevel", "physicalLevel"]
        ).fit()

        table = result.anova_table

        # Activity main effect:
        # marginal means over the two stress conditions
        activity_marginal = Y.mean(axis=1)
        activity_scores = (
            activity_marginal @ C_ACTIVITY.T
        )

        eps_activity = gg_epsilon(activity_scores)

        # Stress x activity interaction contrasts
        interaction_scores = np.einsum(
            "ai,nij,bj->nab",
            C_STRESS,
            Y,
            C_ACTIVITY
        ).reshape(n, -1)

        eps_interaction = gg_epsilon(
            interaction_scores
        )

        effect_settings = {
            "stressLevel": 1.0,
            "physicalLevel": eps_activity,
            "stressLevel:physicalLevel": eps_interaction
        }

        for effect, epsilon in effect_settings.items():

            if effect not in table.index:
                raise KeyError(
                    f"Missing ANOVA effect: {effect}"
                )

            row = table.loc[effect]

            F_value = float(row["F Value"])
            df1 = float(row["Num DF"])
            df2 = float(row["Den DF"])
            p_raw = float(row["Pr > F"])

            p_gg = (
                float(f_dist.sf(
                    F_value,
                    df1 * epsilon,
                    df2 * epsilon
                ))
                if np.isfinite(F_value)
                else np.nan
            )

            eta_p2 = (
                F_value * df1 /
                (F_value * df1 + df2)
                if np.isfinite(F_value)
                and F_value >= 0
                else np.nan
            )

            records.append({
                "feature": feature,
                "n_subjects": n,
                "effect": effect,
                "F": F_value,
                "df1": df1,
                "df2": df2,
                "GG_epsilon": epsilon,
                "p_uncorrected": p_raw,
                "p_GG": p_gg,
                "partial_eta_squared": eta_p2
            })

    except Exception as exc:
        errors.append((feature, repr(exc)))

    if index % 50 == 0:
        print(
            f"Progress: {index}/{len(features)} | "
            f"successful effects: {len(records)}"
        )

# --------------------------------------------------
# Multiple-testing correction
# --------------------------------------------------

results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No valid statistical results")

results["q_BH_global_2022"] = np.nan
results["q_BH_within_effect"] = np.nan

valid_p = results["p_GG"].notna()

# Global FDR across all feature-effect tests
results.loc[valid_p, "q_BH_global_2022"] = (
    multipletests(
        results.loc[valid_p, "p_GG"],
        method="fdr_bh"
    )[1]
)

# Also report FDR within each effect family
for effect, indices in results.groupby("effect").groups.items():

    idx = list(indices)
    valid_idx = [
        i for i in idx
        if pd.notna(results.loc[i, "p_GG"])
    ]

    if valid_idx:
        results.loc[
            valid_idx, "q_BH_within_effect"
        ] = multipletests(
            results.loc[valid_idx, "p_GG"],
            method="fdr_bh"
        )[1]

# --------------------------------------------------
# Save
# --------------------------------------------------

results = results.sort_values(
    ["effect", "p_GG"]
)

csv_path = (
    OUTPUT / "PASS_E1_E2_REPEATED_MEASURES_RESULTS.csv"
)

results.to_csv(csv_path, index=False)

error_path = OUTPUT / "PASS_E1_E2_SKIPPED_FEATURES.csv"

pd.DataFrame(
    errors, columns=["feature", "reason"]
).to_csv(error_path, index=False)

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("E1 + E2 FINAL SUMMARY")
print("=" * 70)

print("Analyzed features:", results["feature"].nunique())
print("Successful tests:", len(results))
print("Skipped features:", len(errors))

for effect in effect_settings:

    sub = results[results["effect"] == effect]

    print("\nEFFECT:", effect)
    print("Tests:", len(sub))

    print(
        "Nominal p < 0.05:",
        int((sub["p_GG"] < 0.05).sum())
    )

    print(
        "Within-effect BH q < 0.05:",
        int((sub["q_BH_within_effect"] < 0.05).sum())
    )

    print(
        "Global BH q < 0.05:",
        int((sub["q_BH_global_2022"] < 0.05).sum())
    )

    print("\nTop 10 features:")
    print(
        sub.head(10)[
            [
                "feature",
                "n_subjects",
                "F",
                "p_GG",
                "partial_eta_squared",
                "q_BH_global_2022"
            ]
        ].to_string(index=False)
    )

print("\nRESULT FILE:", csv_path)
print("ERROR FILE:", error_path)

print("\nE1 + E2 ANALYSIS COMPLETE")
