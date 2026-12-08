
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from patsy import build_design_matrices, dmatrix
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from statsmodels.genmod.cov_struct import Independence


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path("external_data/PASS/analysis")

OUT = ROOT / "E1_E2_RESULTS"

DATA_FILE = ROOT / "PASS_EEG_SUBJECT_CONDITION_MEANS.pkl"

RESULT_FILE = (
    OUT / "PASS_46_SUBJECT_MIXED_MODEL_ALL674.csv"
)

OUTPUT_MEANS = (
    OUT / "PASS_SIX_INTERACTION_ESTIMATED_MEANS.csv"
)

OUTPUT_CONTRASTS = (
    OUT / "PASS_SIX_INTERACTION_CONTRASTS.csv"
)

OUTPUT_MODELS = (
    OUT / "PASS_SIX_INTERACTION_MODEL_DIAGNOSTICS.csv"
)

STRESS = ["LOW", "HIGH"]
ACTIVITY = ["NO", "LOW", "HIGH"]

ALPHA = 0.05

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA AND SELECT SIX FEATURES
# ============================================================

print("=" * 70)
print("PASS SIX INTERACTION FEATURES")
print("=" * 70)

df = pd.read_pickle(DATA_FILE)

results = pd.read_csv(RESULT_FILE)

features = (
    results[
        (results["effect"] == "interaction")
        & (results["q_BH_global_2022"] < ALPHA)
    ]
    .sort_values("q_BH_global_2022")
    ["feature"]
    .tolist()
)

if len(features) != 6:
    raise RuntimeError(
        f"Expected 6 significant features, got {len(features)}"
    )

required = [
    "partId",
    "stressLevel",
    "physicalLevel"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.rename(columns={
    "stressLevel": "condition",
    "physicalLevel": "activity"
}).copy()

df["condition"] = pd.Categorical(
    df["condition"],
    categories=STRESS
)

df["activity"] = pd.Categorical(
    df["activity"],
    categories=ACTIVITY
)

print("Subjects:", df["partId"].nunique())
print("Observations:", len(df))
print("Selected features:", len(features))

print("\nSelected features:")

for i, feature in enumerate(features, 1):
    print(f"{i}. {feature}")


# ============================================================
# 3. MODEL FITTING WITH ROBUST FALLBACK
# ============================================================

def validate_covariance(cov):
    """
    Check whether the fixed-effect covariance matrix
    is numerically usable.
    """

    cov = np.asarray(cov, dtype=float)

    if not np.isfinite(cov).all():
        return False

    cov = (cov + cov.T) / 2

    eigenvalues = np.linalg.eigvalsh(cov)

    tolerance = (
        1e-8 * max(1.0, np.max(np.abs(eigenvalues)))
    )

    return eigenvalues.min() >= -tolerance


def fit_mixed_model(data, feature):

    errors = []

    # Try several optimizers.
    for method in ["lbfgs", "powell", "cg"]:

        try:

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = smf.mixedlm(
                    "value ~ C(condition) * C(activity)",
                    data,
                    groups=data["partId"],
                    re_formula="1"
                )

                fit = model.fit(
                    reml=False,
                    method=method,
                    maxiter=1000,
                    disp=False
                )

            if not fit.converged:
                errors.append(
                    f"{method}: not converged"
                )
                continue

            fixed_names = list(fit.fe_params.index)

            covariance = fit.cov_params().loc[
                fixed_names,
                fixed_names
            ].to_numpy()

            if not validate_covariance(covariance):
                errors.append(
                    f"{method}: invalid fixed-effect covariance"
                )
                continue

            print(
                f"[MIXEDLM PASS] {feature}: {method}"
            )

            return fit, "MixedLM", errors

        except Exception as exc:

            errors.append(
                f"{method}: {type(exc).__name__}: {exc}"
            )

    # --------------------------------------------------------
    # Fallback: Gaussian GEE with independent working
    # correlation and robust cluster covariance.
    #
    # This is a different estimator, not a replacement
    # disguised as a successful MixedLM.
    # --------------------------------------------------------

    try:

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            gee_model = smf.gee(
                "value ~ C(condition) * C(activity)",
                groups="partId",
                data=data,
                family=sm.families.Gaussian(),
                cov_struct=Independence()
            )

            gee_fit = gee_model.fit(
                maxiter=200,
                cov_type="robust"
            )

        if not np.isfinite(gee_fit.params).all():
            raise RuntimeError("Non-finite GEE coefficients")

        covariance = gee_fit.cov_params()

        if not validate_covariance(covariance):
            raise RuntimeError("Invalid GEE robust covariance")

        print(
            f"[GEE FALLBACK] {feature}"
        )

        return gee_fit, "GEE_robust", errors

    except Exception as exc:

        errors.append(
            f"GEE: {type(exc).__name__}: {exc}"
        )

    raise RuntimeError(
        f"All estimation methods failed for {feature}:\n"
        + "\n".join(errors)
    )


# ============================================================
# 4. ESTIMATED MEANS AND CONTRASTS
# ============================================================

cells = pd.DataFrame([
    (condition, activity)
    for condition in STRESS
    for activity in ACTIVITY
], columns=["condition", "activity"])

cells["condition"] = pd.Categorical(
    cells["condition"],
    categories=STRESS
)

cells["activity"] = pd.Categorical(
    cells["activity"],
    categories=ACTIVITY
)

mean_records = []
contrast_records = []
model_records = []


def calculate_contrast(
    feature,
    effect,
    contrast_name,
    vector,
    beta,
    covariance,
    backend,
    n_subjects,
    n_observations
):

    estimate = float(vector @ beta)

    variance = float(
        vector @ covariance @ vector
    )

    if variance < -1e-10:
        raise RuntimeError(
            f"Negative contrast variance: {variance}"
        )

    se = np.sqrt(max(variance, 0.0))

    if se > 1e-14:
        z = estimate / se
        p = float(2 * norm.sf(abs(z)))
    else:
        z = np.nan
        p = np.nan

    return {
        "feature": feature,
        "effect_family": effect,
        "contrast": contrast_name,
        "model_backend": backend,
        "n_subjects": n_subjects,
        "n_observations": n_observations,
        "estimate": estimate,
        "SE": se,
        "z": z,
        "p_Wald": p,
        "ci_low": estimate - 1.96 * se,
        "ci_high": estimate + 1.96 * se
    }


# ============================================================
# 5. PROCESS SIX FEATURES
# ============================================================

for index, feature in enumerate(features, 1):

    print("\n" + "-" * 70)
    print(f"FEATURE {index}/6: {feature}")
    print("-" * 70)

    data = df[
        [
            "partId",
            "condition",
            "activity",
            feature
        ]
    ].rename(
        columns={feature: "value"}
    ).dropna().copy()

    if data["partId"].nunique() < 30:
        raise RuntimeError(
            f"Insufficient subjects for {feature}"
        )

    if data["condition"].nunique() != 2:
        raise RuntimeError(
            f"Missing condition level for {feature}"
        )

    if data["activity"].nunique() != 3:
        raise RuntimeError(
            f"Missing activity level for {feature}"
        )

    # Fit with retry and fallback.
    fit, backend, fit_errors = fit_mixed_model(
        data,
        feature
    )

    # --------------------------------------------------------
    # Extract fixed-effect estimates and covariance
    # --------------------------------------------------------

    if backend == "MixedLM":

        beta_series = fit.fe_params

        covariance = fit.cov_params().loc[
            beta_series.index,
            beta_series.index
        ]

        random_variance = float(
            fit.cov_re.iloc[0, 0]
        )

    else:

        beta_series = fit.params

        covariance = fit.cov_params()

        random_variance = np.nan

    beta = beta_series.to_numpy(dtype=float)

    covariance = covariance.loc[
        beta_series.index,
        beta_series.index
    ].to_numpy(dtype=float)

    covariance = (
        covariance + covariance.T
    ) / 2

    if not validate_covariance(covariance):
        raise RuntimeError(
            f"Invalid final covariance for {feature}"
        )

    # --------------------------------------------------------
    # Build six-cell design matrix
    # --------------------------------------------------------

    # Reconstruct Patsy design information directly
    # from the original training data.
    design_reference = dmatrix(
        "C(condition) * C(activity)",
        data,
        return_type="dataframe"
    )

    design_info = design_reference.design_info

    # Ensure design columns exactly match fitted coefficients.
    if list(design_reference.columns) != list(beta_series.index):
        raise RuntimeError(
            f"Design column mismatch for {feature}: "
            f"{list(design_reference.columns)} != "
            f"{list(beta_series.index)}"
        )

    design = np.asarray(
        build_design_matrices(
            [design_info],
            cells
        )[0],
        dtype=float
    )

    predicted = design @ beta

    predicted_cov = (
        design @ covariance @ design.T
    )

    predicted_se = np.sqrt(
        np.maximum(
            np.diag(predicted_cov),
            0
        )
    )

    # --------------------------------------------------------
    # Estimated marginal means
    # --------------------------------------------------------

    for i, cell in cells.iterrows():

        mean_records.append({
            "feature": feature,
            "condition": str(cell["condition"]),
            "activity": str(cell["activity"]),
            "model_backend": backend,
            "n_subjects": data["partId"].nunique(),
            "n_observations": len(data),
            "estimated_mean": predicted[i],
            "SE": predicted_se[i],
            "ci_low": predicted[i] - 1.96 * predicted_se[i],
            "ci_high": predicted[i] + 1.96 * predicted_se[i]
        })

    # --------------------------------------------------------
    # Simple experimental-condition contrasts
    # HIGH - LOW at each activity level
    # --------------------------------------------------------

    simple_contrasts = {
        "Stress_difference_NO":
            design[3] - design[0],

        "Stress_difference_LOW":
            design[4] - design[1],

        "Stress_difference_HIGH":
            design[5] - design[2]
    }

    for name, vector in simple_contrasts.items():

        contrast_records.append(
            calculate_contrast(
                feature,
                "simple_condition",
                name,
                vector,
                beta,
                covariance,
                backend,
                data["partId"].nunique(),
                len(data)
            )
        )

    # --------------------------------------------------------
    # Three interaction contrasts
    #
    # These are the PRIMARY 18 follow-up tests:
    # 6 features x 3 interaction contrasts.
    # --------------------------------------------------------

    interaction_contrasts = {

        "Interaction_LOW_minus_NO":
            (design[4] - design[1])
            - (design[3] - design[0]),

        "Interaction_HIGH_minus_NO":
            (design[5] - design[2])
            - (design[3] - design[0]),

        "Interaction_HIGH_minus_LOW":
            (design[5] - design[2])
            - (design[4] - design[1])
    }

    for name, vector in interaction_contrasts.items():

        contrast_records.append(
            calculate_contrast(
                feature,
                "interaction",
                name,
                vector,
                beta,
                covariance,
                backend,
                data["partId"].nunique(),
                len(data)
            )
        )

    model_records.append({
        "feature": feature,
        "model_backend": backend,
        "n_subjects": data["partId"].nunique(),
        "n_observations": len(data),
        "random_intercept_variance": random_variance,
        "fit_errors": " | ".join(fit_errors)
    })


# ============================================================
# 6. MULTIPLE TESTING CORRECTION
# ============================================================

means = pd.DataFrame(mean_records)

contrasts = pd.DataFrame(contrast_records)

models = pd.DataFrame(model_records)

contrasts["q_BH_18_interactions"] = np.nan
contrasts["q_BH_18_simple_conditions"] = np.nan


def apply_bh(group, output_column):

    valid = group["p_Wald"].notna()

    if valid.sum() == 0:
        return

    q_values = multipletests(
        group.loc[valid, "p_Wald"],
        method="fdr_bh"
    )[1]

    contrasts.loc[
        group.index[valid],
        output_column
    ] = q_values


# Primary interaction family: 18 tests
interaction_group = contrasts[
    contrasts["effect_family"] == "interaction"
]

apply_bh(
    interaction_group,
    "q_BH_18_interactions"
)

# Separate simple-condition family: 18 tests
simple_group = contrasts[
    contrasts["effect_family"] == "simple_condition"
]

apply_bh(
    simple_group,
    "q_BH_18_simple_conditions"
)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

means.to_csv(
    OUTPUT_MEANS,
    index=False
)

contrasts.to_csv(
    OUTPUT_CONTRASTS,
    index=False
)

models.to_csv(
    OUTPUT_MODELS,
    index=False
)


# ============================================================
# 8. FINAL REPORT
# ============================================================

print("\n")
print("=" * 70)
print("PASS SIX INTERACTION ANALYSIS: FINAL SUMMARY")
print("=" * 70)

print("\nMODEL BACKENDS")

print(
    models["model_backend"].value_counts().to_string()
)

print("\nESTIMATED MEANS")

print(
    means[
        [
            "feature",
            "condition",
            "activity",
            "model_backend",
            "estimated_mean",
            "ci_low",
            "ci_high"
        ]
    ].to_string(index=False)
)

print("\nPRIMARY INTERACTION CONTRASTS")

primary = contrasts[
    contrasts["effect_family"] == "interaction"
].sort_values("q_BH_18_interactions")

print(
    primary[
        [
            "feature",
            "contrast",
            "model_backend",
            "estimate",
            "SE",
            "ci_low",
            "ci_high",
            "p_Wald",
            "q_BH_18_interactions"
        ]
    ].to_string(index=False)
)

print("\nINTERACTION RESULTS")

print(
    "Nominal p < 0.05:",
    int((primary["p_Wald"] < 0.05).sum())
)

print(
    "BH q < 0.05:",
    int(
        (primary["q_BH_18_interactions"] < 0.05).sum()
    )
)

print("\nSIMPLE CONDITION CONTRASTS")

simple = contrasts[
    contrasts["effect_family"] == "simple_condition"
].sort_values("q_BH_18_simple_conditions")

print(
    simple[
        [
            "feature",
            "contrast",
            "model_backend",
            "estimate",
            "ci_low",
            "ci_high",
            "p_Wald",
            "q_BH_18_simple_conditions"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print(OUTPUT_MEANS)
print(OUTPUT_CONTRASTS)
print(OUTPUT_MODELS)

print("\nFeatures analyzed:", len(features))
print("Models completed:", len(models))

print("\nPASS SIX INTERACTION ANALYSIS COMPLETE")
print("=" * 70)
