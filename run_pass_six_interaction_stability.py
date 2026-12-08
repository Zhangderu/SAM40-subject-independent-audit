from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("external_data/PASS/analysis")
OUT = ROOT / "E1_E2_RESULTS"

DATA = ROOT / "PASS_EEG_SUBJECT_CONDITION_MEANS.pkl"
MODEL = OUT / "PASS_SIX_INTERACTION_CONTRASTS.csv"

B = 10000
SEED = 20261126

rng = np.random.default_rng(SEED)

print("=" * 70)
print("PASS SUBJECT-LEVEL INTERACTION STABILITY")
print("=" * 70)

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

df = pd.read_pickle(DATA)
model = pd.read_csv(MODEL)

df = df.rename(columns={
    "stressLevel": "condition",
    "physicalLevel": "activity"
})

required = ["partId", "condition", "activity"]

if not set(required).issubset(df.columns):
    raise RuntimeError("Required metadata columns missing")

features = (
    model.loc[
        model["effect_family"] == "interaction",
        "feature"
    ].unique().tolist()
)

if len(features) != 6:
    raise RuntimeError(
        f"Expected 6 features, found {len(features)}"
    )

significant = model[
    (model["effect_family"] == "interaction")
    & (model["q_BH_18_interactions"] < 0.05)
].copy()

print("All subjects:", df.partId.nunique())
print("Observations:", len(df))
print("Features:", len(features))
print("Previously significant interactions:", len(significant))

# --------------------------------------------------
# 2. Feature definition audit
# --------------------------------------------------

definitions = []

for feature in features:

    tokens = feature.removeprefix(
        "eegProc_"
    ).split("_")

    if len(tokens) != 6:
        raise RuntimeError(
            f"Unexpected feature naming: {feature}"
        )

    family, metric, carrier, modulant, ch1, ch2 = tokens

    definitions.append({
        "feature": feature,
        "family_prefix": family,
        "metric": metric,
        "metric_interpretation":
            "Phase coherence" if metric == "phc"
            else "Needs verification",
        "modulated_band": carrier,
        "modulation_band": modulant.removeprefix("m"),
        "am_notation":
            f"{carrier}-m{modulant.removeprefix('m')}",
        "electrode_1": ch1,
        "electrode_2": ch2,
        "family_prefix_definition":
            "Not independently verified",
        "frequency_ranges":
            "Confirm against original PASS parser/config"
    })

definition_df = pd.DataFrame(definitions)

definition_df.to_csv(
    OUT / "PASS_SIX_INTERACTION_FEATURE_DEFINITIONS.csv",
    index=False
)

# --------------------------------------------------
# 3. Define paired within-subject contrasts
# --------------------------------------------------

expected = pd.MultiIndex.from_product(
    [
        ["LOW", "HIGH"],
        ["NO", "LOW", "HIGH"]
    ],
    names=["condition", "activity"]
)

interaction_names = [
    "Interaction_LOW_minus_NO",
    "Interaction_HIGH_minus_NO",
    "Interaction_HIGH_minus_LOW"
]

summary_records = []
subject_records = []

for feature in features:

    print(f"\nAnalyzing: {feature}")

    if feature not in df.columns:
        raise RuntimeError(
            f"Feature missing from source data: {feature}"
        )

    data = df[
        ["partId", "condition", "activity", feature]
    ].copy()

    data[feature] = pd.to_numeric(
        data[feature],
        errors="coerce"
    )

    if data.duplicated(
        ["partId", "condition", "activity"]
    ).any():
        raise RuntimeError(
            f"Duplicate subject-condition rows: {feature}"
        )

    wide = data.pivot(
        index="partId",
        columns=["condition", "activity"],
        values=feature
    ).reindex(columns=expected)

    complete = wide.dropna()

    n = len(complete)

    if n < 30:
        raise RuntimeError(
            f"Insufficient complete subjects: {n}"
        )

    # HIGH experimental condition minus LOW
    # at each physical activity level.

    d_no = (
        complete[("HIGH", "NO")]
        - complete[("LOW", "NO")]
    )

    d_low = (
        complete[("HIGH", "LOW")]
        - complete[("LOW", "LOW")]
    )

    d_high = (
        complete[("HIGH", "HIGH")]
        - complete[("LOW", "HIGH")]
    )

    contrasts = {
        "Interaction_LOW_minus_NO":
            d_low - d_no,

        "Interaction_HIGH_minus_NO":
            d_high - d_no,

        "Interaction_HIGH_minus_LOW":
            d_high - d_low
    }

    for name, series in contrasts.items():

        x = series.to_numpy(dtype=float)
        subjects = series.index.to_numpy()

        estimate = float(x.mean())
        median = float(np.median(x))

        # ------------------------------------------
        # Subject-level bootstrap
        # ------------------------------------------

        indices = rng.integers(
            0, n, size=(B, n)
        )

        bootstrap_means = x[indices].mean(axis=1)

        ci_low, ci_high = np.quantile(
            bootstrap_means,
            [0.025, 0.975]
        )

        if estimate > 0:
            direction_probability = float(
                np.mean(bootstrap_means > 0)
            )
        elif estimate < 0:
            direction_probability = float(
                np.mean(bootstrap_means < 0)
            )
        else:
            direction_probability = np.nan

        # ------------------------------------------
        # Leave-one-subject-out
        # ------------------------------------------

        loo_means = (
            x.sum() - x
        ) / (n - 1)

        if estimate > 0:
            loo_direction = loo_means > 0
        elif estimate < 0:
            loo_direction = loo_means < 0
        else:
            loo_direction = np.zeros(n, dtype=bool)

        loo_retention = float(
            loo_direction.mean()
        )

        influence = np.abs(
            loo_means - estimate
        )

        worst_index = int(
            np.argmax(influence)
        )

        # ------------------------------------------
        # Retrieve original mixed-model result
        # ------------------------------------------

        original = model[
            (model["feature"] == feature)
            & (model["contrast"] == name)
            & (model["effect_family"] == "interaction")
        ]

        if len(original) != 1:
            raise RuntimeError(
                f"Missing/duplicate original contrast: "
                f"{feature} / {name}"
            )

        original = original.iloc[0]

        summary_records.append({

            "feature": feature,
            "contrast": name,

            "n_complete_subjects": n,

            "original_46_subject_estimate":
                original["estimate"],

            "original_18_test_BH_q":
                original["q_BH_18_interactions"],

            "complete_case_mean": estimate,
            "complete_case_median": median,

            "positive_subjects": int(
                (x > 0).sum()
            ),

            "negative_subjects": int(
                (x < 0).sum()
            ),

            "bootstrap_95ci_low": ci_low,
            "bootstrap_95ci_high": ci_high,

            "bootstrap_direction_probability":
                direction_probability,

            "bootstrap_CI_excludes_zero": bool(
                ci_low > 0 or ci_high < 0
            ),

            "LOSO_direction_retention":
                loo_retention,

            "LOSO_mean_min": float(
                loo_means.min()
            ),

            "LOSO_mean_max": float(
                loo_means.max()
            ),

            "LOSO_max_absolute_shift": float(
                influence[worst_index]
            ),

            "most_influential_subject":
                subjects[worst_index]
        })

        for subject, value, loo in zip(
            subjects, x, loo_means
        ):
            subject_records.append({
                "feature": feature,
                "contrast": name,
                "subject_id": subject,
                "subject_contrast": value,
                "LOSO_mean_without_subject": loo
            })

        print(
            f"  {name}: mean={estimate:.5f}, "
            f"CI=[{ci_low:.5f}, {ci_high:.5f}], "
            f"LOSO retention={loo_retention:.1%}"
        )

# --------------------------------------------------
# 4. Save outputs
# --------------------------------------------------

summary = pd.DataFrame(summary_records)

subjects = pd.DataFrame(subject_records)

summary.to_csv(
    OUT / "PASS_SIX_INTERACTION_STABILITY.csv",
    index=False
)

subjects.to_csv(
    OUT / "PASS_SIX_INTERACTION_SUBJECT_VALUES.csv",
    index=False
)

# --------------------------------------------------
# 5. Final report
# --------------------------------------------------

print("\n" + "=" * 70)
print("STABILITY ANALYSIS SUMMARY")
print("=" * 70)

print(
    summary[
        [
            "feature",
            "contrast",
            "complete_case_mean",
            "bootstrap_95ci_low",
            "bootstrap_95ci_high",
            "bootstrap_CI_excludes_zero",
            "LOSO_direction_retention",
            "most_influential_subject"
        ]
    ].to_string(index=False)
)

print("\nPreviously significant contrasts:", len(significant))

print(
    "Complete-case bootstrap CIs excluding zero:",
    int(summary["bootstrap_CI_excludes_zero"].sum()),
    "/",
    len(summary)
)

print(
    "Contrasts with 100% LOSO direction retention:",
    int((summary["LOSO_direction_retention"] == 1).sum()),
    "/",
    len(summary)
)

print("\nOUTPUTS:")
print(OUT / "PASS_SIX_INTERACTION_FEATURE_DEFINITIONS.csv")
print(OUT / "PASS_SIX_INTERACTION_STABILITY.csv")
print(OUT / "PASS_SIX_INTERACTION_SUBJECT_VALUES.csv")

print("\nREAD-ONLY STABILITY ANALYSIS COMPLETE")
