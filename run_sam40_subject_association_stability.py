from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "outputs/feature_stability_audit/20261126_161238"
    / "SAM40_TRIAL_LEVEL_FEATURES.csv"
)

TASKS = [
    "Mental Arithmetic",
    "Mirror Image Recognition",
    "Stroop"
]

CANDIDATES = [
    {
        "name": "Time_154_Skewness_Ch09",
        "column": "Time_f0154",
        "label": "Time: Skewness"
    },
    {
        "name": "Time_401_Minimum_Ch23",
        "column": "Time_f0401",
        "label": "Time: Minimum"
    },
    {
        "name": "Frequency_510_BetaAlpha_Ch32",
        "column": "Frequency_f0510",
        "label": "Frequency: Beta/Alpha"
    },
    {
        "name": "TF_602_DeltaRelative_Ch31",
        "column": "Time_Frequency_f0602",
        "label": "TF: Delta relative power"
    }
]

EPS = 1e-12


def adjusted_corr(data, feature_col):
    """
    Partial association after removing subject-specific
    task means from both EEG feature and rating.
    """

    if len(data) < 4:
        return np.nan

    x = data[feature_col].to_numpy(dtype=float)
    y = data["rating"].to_numpy(dtype=float)

    task = data["task"]

    xr = x - data.groupby("task")[feature_col].transform(
        "mean"
    ).to_numpy(dtype=float)

    yr = y - data.groupby("task")["rating"].transform(
        "mean"
    ).to_numpy(dtype=float)

    if np.std(xr) <= EPS or np.std(yr) <= EPS:
        return np.nan

    return float(np.corrcoef(xr, yr)[0, 1])


def sign_agreement(values, reference):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not np.isfinite(reference) or reference == 0:
        return np.nan, len(values)

    if len(values) == 0:
        return np.nan, 0

    same = np.sign(values) == np.sign(reference)

    return float(np.mean(same)), len(values)


def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 5:
        return np.nan, np.nan

    if np.std(x) <= EPS or np.std(y) <= EPS:
        return np.nan, np.nan

    result = spearmanr(x, y)

    return float(result.statistic), float(result.pvalue)


print("=" * 72)
print("SAM40 SUBJECT ASSOCIATION STABILITY ANALYSIS")
print("=" * 72)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

print("Source:", SOURCE)
print("GPU: NOT USED")
print("Model training: NOT USED")
print("Source modification: PROHIBITED")

df = pd.read_csv(SOURCE)

required = [
    "subject_id",
    "task",
    "trial",
    "trial_id",
    "rating"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

if len(df) != 480:
    raise ValueError(f"Expected 480 trials, got {len(df)}")

if df["trial_id"].duplicated().any():
    raise ValueError("Duplicate trial IDs")

df["rating"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

df["subject_id"] = pd.to_numeric(
    df["subject_id"], errors="raise"
).astype(int)

df["trial"] = pd.to_numeric(
    df["trial"], errors="raise"
).astype(int)

# Use only three rated tasks.
data = df[
    df["task"].isin(TASKS)
    & df["rating"].notna()
].copy()

if len(data) != 360:
    raise ValueError(
        f"Expected 360 rated trials, got {len(data)}"
    )

subjects = sorted(data["subject_id"].unique())

if len(subjects) != 40:
    raise ValueError("Expected 40 subjects")

counts = data.groupby(
    ["subject_id", "task"]
).size()

if not (counts == 3).all():
    raise ValueError(
        "Each subject-task combination must have 3 trials"
    )

for candidate in CANDIDATES:
    col = candidate["column"]

    if col not in data.columns:
        raise ValueError(f"Missing feature: {col}")

    data[col] = pd.to_numeric(
        data[col], errors="coerce"
    )

    if not np.isfinite(
        data[col].to_numpy(dtype=float)
    ).all():
        raise ValueError(f"Non-finite feature values: {col}")

print("\n[PASS] 480 source trials")
print("[PASS] 360 rated trials")
print("[PASS] 40 subjects")
print("[PASS] 3 tasks")
print("[PASS] 3 trials per subject-task")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = (
    ROOT / "outputs"
    / "subject_association_stability"
    / timestamp
)

OUT.mkdir(parents=True, exist_ok=False)

subject_records = []
loto_records = []
lotask_records = []

for candidate in CANDIDATES:

    name = candidate["name"]
    col = candidate["column"]

    print("\n" + "-" * 65)
    print("ANALYZING:", name)

    for sid in subjects:

        g = (
            data[data["subject_id"] == sid]
            .sort_values(["task", "trial"])
            .copy()
        )

        if len(g) != 9:
            raise ValueError(
                f"Subject {sid}: expected 9 trials"
            )

        full_r = adjusted_corr(g, col)

        # ----------------------------------------
        # Rating and feature variability
        # ----------------------------------------

        rating_sd = float(g["rating"].std(ddof=1))
        rating_range = float(
            g["rating"].max() - g["rating"].min()
        )

        rating_unique = int(g["rating"].nunique())

        rating_within = (
            g["rating"]
            - g.groupby("task")["rating"].transform("mean")
        )

        feature_within = (
            g[col]
            - g.groupby("task")[col].transform("mean")
        )

        rating_within_sd = float(
            rating_within.std(ddof=1)
        )

        feature_within_sd = float(
            feature_within.std(ddof=1)
        )

        constant_rating_tasks = sum(
            group["rating"].nunique() <= 1
            for _, group in g.groupby("task")
        )

        # ----------------------------------------
        # Leave-one-trial-out sensitivity
        # ----------------------------------------

        loo_values = []

        for idx, omitted in g.iterrows():

            reduced = g.drop(index=idx)

            r = adjusted_corr(reduced, col)

            loo_values.append(r)

            loto_records.append({
                "candidate": name,
                "subject_id": sid,
                "omitted_trial_id": omitted["trial_id"],
                "omitted_task": omitted["task"],
                "omitted_trial": omitted["trial"],
                "loo_r": r
            })

        loo_array = np.asarray(
            loo_values, dtype=float
        )

        loo_agreement, loo_valid = sign_agreement(
            loo_array, full_r
        )

        loo_finite = loo_array[
            np.isfinite(loo_array)
        ]

        loo_median = (
            float(np.median(loo_finite))
            if len(loo_finite) else np.nan
        )

        loo_deviation = (
            float(np.median(
                np.abs(loo_finite - full_r)
            ))
            if len(loo_finite) and np.isfinite(full_r)
            else np.nan
        )

        loo_flip_count = (
            int(np.sum(
                np.sign(loo_finite) != np.sign(full_r)
            ))
            if len(loo_finite) and np.isfinite(full_r)
            and full_r != 0
            else np.nan
        )

        loo_all_same = (
            bool(loo_valid == 9 and loo_agreement == 1)
            if np.isfinite(loo_agreement)
            else False
        )

        # ----------------------------------------
        # Leave-one-task-out sensitivity
        # ----------------------------------------

        lotask_values = []

        for omitted_task in TASKS:

            reduced = g[
                g["task"] != omitted_task
            ].copy()

            r = adjusted_corr(reduced, col)

            lotask_values.append(r)

            lotask_records.append({
                "candidate": name,
                "subject_id": sid,
                "omitted_task": omitted_task,
                "remaining_trials": len(reduced),
                "lotask_r": r
            })

        lotask_array = np.asarray(
            lotask_values, dtype=float
        )

        lotask_agreement, lotask_valid = sign_agreement(
            lotask_array, full_r
        )

        # ----------------------------------------
        # Subject-level output
        # ----------------------------------------

        subject_records.append({
            "candidate": name,
            "subject_id": sid,
            "rated_trial_count": len(g),
            "full_task_adjusted_r": full_r,

            "rating_mean": float(g["rating"].mean()),
            "rating_sd": rating_sd,
            "rating_range": rating_range,
            "rating_unique_values": rating_unique,
            "rating_within_task_sd": rating_within_sd,
            "constant_rating_task_count": constant_rating_tasks,

            "feature_mean": float(g[col].mean()),
            "feature_sd": float(g[col].std(ddof=1)),
            "feature_within_task_sd": feature_within_sd,

            "loo_valid_count": loo_valid,
            "loo_sign_agreement": loo_agreement,
            "loo_sign_flip_count": loo_flip_count,
            "loo_all_nine_same_sign": loo_all_same,
            "loo_median_r": loo_median,
            "loo_median_absolute_deviation": loo_deviation,
            "loo_min_r": (
                float(np.min(loo_finite))
                if len(loo_finite) else np.nan
            ),
            "loo_max_r": (
                float(np.max(loo_finite))
                if len(loo_finite) else np.nan
            ),

            "lotask_valid_count": lotask_valid,
            "lotask_sign_agreement": lotask_agreement
        })

    print(
        f"[PASS] {name}: "
        f"{sum(r['candidate'] == name for r in subject_records)} "
        "subject records"
    )

subject_df = pd.DataFrame(subject_records)
loto_df = pd.DataFrame(loto_records)
lotask_df = pd.DataFrame(lotask_records)

# --------------------------------------------
# Candidate-level summary
# --------------------------------------------

summary_records = []

for candidate in CANDIDATES:

    name = candidate["name"]

    sub = subject_df[
        subject_df["candidate"] == name
    ].copy()

    r = sub["full_task_adjusted_r"].to_numpy()

    valid_r = r[np.isfinite(r)]

    rating_rho, rating_p = safe_spearman(
        sub["rating_within_task_sd"],
        sub["loo_sign_agreement"]
    )

    feature_rho, feature_p = safe_spearman(
        sub["feature_within_task_sd"],
        sub["loo_sign_agreement"]
    )

    summary_records.append({
        "candidate": name,
        "n_subjects": len(sub),

        "mean_full_r": float(np.mean(valid_r)),
        "median_full_r": float(np.median(valid_r)),
        "positive_subjects": int(np.sum(valid_r > 0)),
        "negative_subjects": int(np.sum(valid_r < 0)),

        "median_rating_within_task_sd": float(
            sub["rating_within_task_sd"].median()
        ),

        "median_feature_within_task_sd": float(
            sub["feature_within_task_sd"].median()
        ),

        "median_loo_sign_agreement": float(
            sub["loo_sign_agreement"].median()
        ),

        "subjects_loo_agreement_ge_80pct": int(
            (sub["loo_sign_agreement"] >= 0.80).sum()
        ),

        "subjects_all_9_loo_same_sign": int(
            sub["loo_all_nine_same_sign"].sum()
        ),

        "median_loo_absolute_deviation": float(
            sub["loo_median_absolute_deviation"].median()
        ),

        "median_lotask_sign_agreement": float(
            sub["lotask_sign_agreement"].median()
        ),

        "subjects_rating_constant_in_any_task": int(
            (sub["constant_rating_task_count"] > 0).sum()
        ),

        "rating_variability_vs_loo_stability_rho": rating_rho,
        "rating_variability_vs_loo_stability_p": rating_p,

        "feature_variability_vs_loo_stability_rho": feature_rho,
        "feature_variability_vs_loo_stability_p": feature_p
    })

summary = pd.DataFrame(summary_records)

# --------------------------------------------
# Save results
# --------------------------------------------

subject_path = (
    OUT / "SAM40_SUBJECT_STABILITY_DETAILS.csv"
)

loto_path = (
    OUT / "SAM40_LEAVE_ONE_TRIAL_OUT.csv"
)

lotask_path = (
    OUT / "SAM40_LEAVE_ONE_TASK_OUT.csv"
)

summary_path = (
    OUT / "SAM40_SUBJECT_STABILITY_SUMMARY.csv"
)

subject_df.to_csv(subject_path, index=False)
loto_df.to_csv(loto_path, index=False)
lotask_df.to_csv(lotask_path, index=False)
summary.to_csv(summary_path, index=False)

# --------------------------------------------
# Figure 1: full correlation vs LOO median
# --------------------------------------------

fig, axes = plt.subplots(
    2, 2, figsize=(12, 9)
)

axes = axes.flatten()

for i, candidate in enumerate(CANDIDATES):

    ax = axes[i]

    sub = subject_df[
        subject_df["candidate"] == candidate["name"]
    ]

    ax.scatter(
        sub["full_task_adjusted_r"],
        sub["loo_median_r"],
        s=35,
        alpha=0.75
    )

    ax.axhline(0, linestyle="--", linewidth=0.8)
    ax.axvline(0, linestyle="--", linewidth=0.8)

    ax.plot(
        [-1, 1], [-1, 1],
        linestyle=":",
        linewidth=1
    )

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)

    ax.set_title(candidate["label"])
    ax.set_xlabel("Full-data task-adjusted r")
    ax.set_ylabel("Median leave-one-trial-out r")
    ax.grid(alpha=0.2)

fig.suptitle(
    "SAM40: Subject-level Association Stability",
    fontsize=14
)

fig.tight_layout()

figure1 = (
    OUT / "SAM40_SUBJECT_STABILITY_SCATTER.png"
)

fig.savefig(
    figure1, dpi=300, bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------
# Figure 2: rating variability vs stability
# --------------------------------------------

fig, axes = plt.subplots(
    2, 2, figsize=(12, 9)
)

axes = axes.flatten()

for i, candidate in enumerate(CANDIDATES):

    ax = axes[i]

    sub = subject_df[
        subject_df["candidate"] == candidate["name"]
    ]

    ax.scatter(
        sub["rating_within_task_sd"],
        sub["loo_sign_agreement"],
        s=35,
        alpha=0.75
    )

    ax.set_ylim(-0.05, 1.05)

    ax.set_title(candidate["label"])
    ax.set_xlabel("Within-task rating SD")
    ax.set_ylabel("LOO sign agreement")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Rating Variability vs Association Stability",
    fontsize=14
)

fig.tight_layout()

figure2 = (
    OUT / "SAM40_RATING_VARIABILITY_STABILITY.png"
)

fig.savefig(
    figure2, dpi=300, bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------
# Report
# --------------------------------------------

report = [
    "# SAM40 Subject-level Association Stability",
    "",
    "## Study design",
    "",
    "- Subjects: 40",
    "- Rated trials: 360",
    "- Tasks: 3",
    "- Trials per subject-task: 3",
    "- Candidate features: 4",
    "- Leave-one-trial-out: 9 deletions per subject-feature",
    "- Leave-one-task-out: 3 deletions per subject-feature",
    "",
    "## Summary",
    "",
    "```text",
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ),
    "```",
    "",
    "## Interpretation",
    "",
    "Leave-one-trial-out agreement measures sensitivity to individual "
    "trial deletion. It is not independent replication.",
    "",
    "Leave-one-task-out agreement measures sensitivity to removing "
    "one task. Only two tasks remain in each reduced estimate.",
    "",
    "Each subject has only nine rated trials. Individual correlations "
    "may therefore be unstable.",
    "",
    "Associations between rating variability and stability are "
    "exploratory and do not establish causality.",
    "",
    "No subject subtypes are assigned.",
    "",
    "## Output files",
    "",
    "- SAM40_SUBJECT_STABILITY_DETAILS.csv",
    "- SAM40_LEAVE_ONE_TRIAL_OUT.csv",
    "- SAM40_LEAVE_ONE_TASK_OUT.csv",
    "- SAM40_SUBJECT_STABILITY_SUMMARY.csv",
    "- SAM40_SUBJECT_STABILITY_SCATTER.png",
    "- SAM40_RATING_VARIABILITY_STABILITY.png",
    "",
    "GPU: Not used",
    "Model training: Not performed",
    "Source data modified: No"
]

report_path = (
    OUT / "SAM40_SUBJECT_STABILITY_REPORT.md"
)

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("SUBJECT ASSOCIATION STABILITY ANALYSIS COMPLETE")
print("=" * 72)

print("\nCANDIDATE SUMMARY:")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOutput directory:", OUT)
print("Subject details:", subject_path)
print("Leave-one-trial-out:", loto_path)
print("Leave-one-task-out:", lotask_path)
print("Summary:", summary_path)
print("Figure 1:", figure1)
print("Figure 2:", figure2)
print("Report:", report_path)

print("\nExpected subject rows:", 160)
print("Actual subject rows:", len(subject_df))
print("Expected LOO rows:", 1440)
print("Actual LOO rows:", len(loto_df))
print("Expected task-out rows:", 480)
print("Actual task-out rows:", len(lotask_df))

print("\nGPU used: False")
print("Training performed: False")
print("Source data modified: False")
print("=" * 72)
