from pathlib import Path
import numpy as np
import pandas as pd

root = Path("external_data/PASS/analysis")
result_file = (
    root / "E1_E2_RESULTS/"
    "PASS_E1_E2_REPEATED_MEASURES_RESULTS.csv"
)

df = pd.read_pickle(
    root / "PASS_EEG_COMPLETE_CASE_37.pkl"
)
results = pd.read_csv(result_file)

rng = np.random.default_rng(20261126)
B = 5000

stress = ["LOW", "HIGH"]
activity = ["NO", "LOW", "HIGH"]

selected = results[
    results["q_BH_global_2022"] < 0.05
].copy()

print("=" * 65)
print("PASS SIGNIFICANT CANDIDATE DIRECTION ANALYSIS")
print("=" * 65)

print("Selected effect-feature pairs:", len(selected))
print("Unique features:", selected["feature"].nunique())

records = []

def summarize(x):
    x = np.asarray(x, dtype=float)
    draws = rng.choice(x, (B, len(x)), replace=True)
    ci = np.quantile(draws.mean(axis=1), [0.025, 0.975])

    return {
        "estimate": x.mean(),
        "median": np.median(x),
        "positive_n": int((x > 0).sum()),
        "negative_n": int((x < 0).sum()),
        "bootstrap_95ci_low": ci[0],
        "bootstrap_95ci_high": ci[1]
    }

columns = pd.MultiIndex.from_product(
    [stress, activity],
    names=["stressLevel", "physicalLevel"]
)

for _, item in selected.iterrows():

    feature = item["feature"]
    effect = item["effect"]

    pivot = df.pivot(
        index="partId",
        columns=["stressLevel", "physicalLevel"],
        values=feature
    ).reindex(columns=columns)

    Y = pivot.to_numpy(dtype=float).reshape(-1, 2, 3)

    base = {
        "feature": feature,
        "family": feature.removeprefix(
            "eegProc_"
        ).split("_")[0],
        "effect": effect,
        "global_q": item["q_BH_global_2022"],
        "partial_eta_squared": item["partial_eta_squared"],
    }

    # Six condition means
    for i, s in enumerate(stress):
        for j, a in enumerate(activity):
            base[f"mean_{s}_{a}"] = Y[:, i, j].mean()

    if effect == "stressLevel":

        # HIGH experimental condition minus LOW
        difference = Y[:, 1, :].mean(axis=1) - Y[:, 0, :].mean(axis=1)

        record = base | summarize(difference)
        record["contrast"] = "HIGH_minus_LOW"
        records.append(record)

    elif effect == "physicalLevel":

        # Marginal means across experimental conditions
        marginal = Y.mean(axis=1)

        for name, difference in [
            ("LOW_minus_NO", marginal[:, 1] - marginal[:, 0]),
            ("HIGH_minus_NO", marginal[:, 2] - marginal[:, 0]),
            ("HIGH_minus_LOW", marginal[:, 2] - marginal[:, 1])
        ]:
            record = base | summarize(difference)
            record["contrast"] = name
            records.append(record)

    else:

        # Condition differences at each activity level
        differences = Y[:, 1, :] - Y[:, 0, :]

        for name, difference in [
            ("Stress_difference_NO", differences[:, 0]),
            ("Stress_difference_LOW", differences[:, 1]),
            ("Stress_difference_HIGH", differences[:, 2]),
            ("Interaction_LOW_minus_NO",
             differences[:, 1] - differences[:, 0]),
            ("Interaction_HIGH_minus_NO",
             differences[:, 2] - differences[:, 0]),
            ("Interaction_HIGH_minus_LOW",
             differences[:, 2] - differences[:, 1])
        ]:
            record = base | summarize(difference)
            record["contrast"] = name
            records.append(record)

summary = pd.DataFrame(records)

out = root / "E1_E2_RESULTS"
out.mkdir(exist_ok=True)

summary.to_csv(
    out / "PASS_E1_E2_CANDIDATE_DIRECTIONS.csv",
    index=False
)

family = (
    selected.groupby(["effect", "feature"])
    .first()
    .reset_index()
)

family["family"] = family["feature"].apply(
    lambda x: x.removeprefix("eegProc_").split("_")[0]
)

family_counts = (
    family.groupby(["effect", "family"])
    .size()
    .rename("significant_features")
    .reset_index()
    .sort_values(
        ["effect", "significant_features"],
        ascending=[True, False]
    )
)

family_counts.to_csv(
    out / "PASS_E1_E2_SIGNIFICANT_FAMILY_COUNTS.csv",
    index=False
)

print("\n========== SIGNIFICANT FEATURE FAMILIES ==========")
print(family_counts.to_string(index=False))

print("\n========== DIRECTION SUMMARY ==========")
print(
    summary[
        [
            "feature", "effect", "contrast",
            "estimate", "positive_n", "negative_n",
            "bootstrap_95ci_low", "bootstrap_95ci_high"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(out / "PASS_E1_E2_CANDIDATE_DIRECTIONS.csv")
print(out / "PASS_E1_E2_SIGNIFICANT_FAMILY_COUNTS.csv")

print("\nDIRECTION ANALYSIS COMPLETE")
print("Note: Bootstrap intervals are exploratory because candidates")
print("were selected using the same dataset.")
