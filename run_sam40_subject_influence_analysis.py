from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import binomtest, trim_mean

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "outputs/feature_stability_audit/20261126_161238"
    / "SAM40_TRIAL_LEVEL_FEATURES.csv"
)

DETAILS = (
    ROOT / "outputs/subject_association_stability/20261126_172827"
    / "SAM40_SUBJECT_STABILITY_DETAILS.csv"
)

TASKS = [
    "Mental Arithmetic",
    "Mirror Image Recognition",
    "Stroop"
]

CANDIDATES = [
    {
        "name": "Time_401_Minimum_Ch23",
        "column": "Time_f0401",
        "label": "Time: Minimum"
    },
    {
        "name": "Frequency_510_BetaAlpha_Ch32",
        "column": "Frequency_f0510",
        "label": "Frequency: Beta/Alpha"
    }
]

N_BOOT = 10000
SEED = 20261126
EPS = 1e-12


def adjusted_corr(g, col):
    """Within-subject, within-task adjusted correlation."""

    x = g[col].to_numpy(dtype=float)
    y = g["rating"].to_numpy(dtype=float)

    xr = (
        x - g.groupby("task")[col]
        .transform("mean").to_numpy(dtype=float)
    )

    yr = (
        y - g.groupby("task")["rating"]
        .transform("mean").to_numpy(dtype=float)
    )

    if np.std(xr) <= EPS or np.std(yr) <= EPS:
        return np.nan

    return float(np.corrcoef(xr, yr)[0, 1])


print("=" * 72)
print("SAM40 SUBJECT-LEVEL INFLUENCE ANALYSIS")
print("=" * 72)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if not DETAILS.exists():
    raise FileNotFoundError(DETAILS)

df = pd.read_csv(SOURCE)
previous = pd.read_csv(DETAILS)

required = [
    "subject_id", "task", "trial",
    "trial_id", "rating"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

if len(df) != 480:
    raise ValueError(f"Expected 480 rows, got {len(df)}")

if df["trial_id"].duplicated().any():
    raise ValueError("Duplicate Trial IDs")

df["subject_id"] = pd.to_numeric(
    df["subject_id"], errors="raise"
).astype(int)

df["rating"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

data = df[
    df["task"].isin(TASKS)
    & df["rating"].notna()
].copy()

subjects = sorted(data["subject_id"].unique())

if len(data) != 360 or len(subjects) != 40:
    raise ValueError("Unexpected rated trial structure")

counts = data.groupby(
    ["subject_id", "task"]
).size()

if not (counts == 3).all():
    raise ValueError("Unexpected subject-task trial count")

rng = np.random.default_rng(SEED)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUT = (
    ROOT / "outputs"
    / "subject_influence_analysis"
    / timestamp
)

OUT.mkdir(parents=True, exist_ok=False)

all_records = []
summary_records = []
plot_data = {}

for candidate in CANDIDATES:

    name = candidate["name"]
    col = candidate["column"]

    if col not in data.columns:
        raise ValueError(f"Missing feature: {col}")

    data[col] = pd.to_numeric(
        data[col], errors="coerce"
    )

    if not np.isfinite(data[col].to_numpy()).all():
        raise ValueError(f"Invalid values in {col}")

    print("\n" + "-" * 65)
    print("ANALYZING:", name)

    # Recompute all 40 individual correlations.
    records = []

    for sid in subjects:

        g = data[
            data["subject_id"] == sid
        ].copy()

        if len(g) != 9:
            raise ValueError(
                f"Subject {sid} does not have 9 trials"
            )

        r = adjusted_corr(g, col)

        records.append({
            "candidate": name,
            "subject_id": sid,
            "n_trials": len(g),
            "individual_r": r,
            "rating_mean": g["rating"].mean(),
            "rating_sd": g["rating"].std(ddof=1)
        })

    sub = pd.DataFrame(records)

    if sub["individual_r"].isna().any():
        raise ValueError(
            f"Undefined individual correlation: {name}"
        )

    # Cross-check against the previous stability analysis.
    old = previous[
        previous["candidate"] == name
    ][
        ["subject_id", "full_task_adjusted_r"]
    ]

    if len(old) != 40:
        raise ValueError(
            f"Previous stability records incomplete: {name}"
        )

    check = sub.merge(
        old,
        on="subject_id",
        validate="one_to_one"
    )

    max_difference = np.max(
        np.abs(
            check["individual_r"]
            - check["full_task_adjusted_r"]
        )
    )

    if max_difference > 1e-8:
        raise ValueError(
            f"Correlation reproduction mismatch: {max_difference}"
        )

    print(
        f"[PASS] Previous correlations reproduced; "
        f"max difference={max_difference:.3e}"
    )

    r = sub["individual_r"].to_numpy()

    # Fisher Z transformation.
    z = np.arctanh(
        np.clip(r, -1 + 1e-7, 1 - 1e-7)
    )

    mean_z = float(np.mean(z))
    group_r = float(np.tanh(mean_z))

    median_r = float(np.median(r))

    trimmed_z = float(trim_mean(z, 0.10))
    trimmed_r = float(np.tanh(trimmed_z))

    # Subject-level bootstrap.
    boot_indices = rng.integers(
        0,
        len(z),
        size=(N_BOOT, len(z))
    )

    boot_mean_z = z[boot_indices].mean(axis=1)
    boot_r = np.tanh(boot_mean_z)

    ci_low, ci_high = np.quantile(
        boot_r, [0.025, 0.975]
    )

    # Exact sign test.
    positive = int(np.sum(r > 0))
    negative = int(np.sum(r < 0))
    zero = int(np.sum(r == 0))

    nonzero = positive + negative

    sign_p = (
        binomtest(
            positive,
            n=nonzero,
            p=0.5,
            alternative="two-sided"
        ).pvalue
        if nonzero else np.nan
    )

    # Robust outlier screening using MAD.
    median_z = float(np.median(z))

    mad = float(
        np.median(np.abs(z - median_z))
    )

    if mad > EPS:
        robust_z = (
            0.6745 * (z - median_z) / mad
        )
    else:
        robust_z = np.zeros_like(z)

    # Leave-one-subject-out influence.
    loo_records = []

    for i, sid in enumerate(subjects):

        remaining = np.delete(z, i)

        loo_mean_z = float(np.mean(remaining))
        loo_r = float(np.tanh(loo_mean_z))

        delta = loo_r - group_r

        loo_records.append({
            "candidate": name,
            "omitted_subject": sid,
            "loo_group_fisher_mean_r": loo_r,
            "change_from_full_estimate": delta,
            "absolute_change": abs(delta)
        })

    loo = pd.DataFrame(loo_records)

    # Attach subject-specific influence.
    sub["fisher_z"] = z
    sub["robust_modified_z"] = robust_z
    sub["potential_extreme_subject"] = (
        np.abs(robust_z) > 3.5
    )

    sub = sub.merge(
        loo,
        left_on="subject_id",
        right_on="omitted_subject",
        validate="one_to_one"
    )

    sub = sub.sort_values(
        "individual_r"
    ).reset_index(drop=True)

    sub["correlation_rank"] = (
        np.arange(1, len(sub) + 1)
    )

    all_records.append(sub)

    # Identify maximum influence.
    max_idx = loo["absolute_change"].idxmax()
    max_row = loo.loc[max_idx]

    summary_records.append({
        "candidate": name,
        "n_subjects": 40,
        "mean_individual_r": float(np.mean(r)),
        "median_individual_r": median_r,
        "fisher_mean_r": group_r,
        "fisher_bootstrap_95ci_low": float(ci_low),
        "fisher_bootstrap_95ci_high": float(ci_high),
        "trimmed_fisher_mean_r": trimmed_r,
        "positive_subjects": positive,
        "negative_subjects": negative,
        "zero_subjects": zero,
        "sign_test_p": sign_p,
        "robust_outlier_count": int(
            sub["potential_extreme_subject"].sum()
        ),
        "max_robust_modified_z": float(
            np.max(np.abs(robust_z))
        ),
        "loo_group_mean_min": float(
            loo["loo_group_fisher_mean_r"].min()
        ),
        "loo_group_mean_max": float(
            loo["loo_group_fisher_mean_r"].max()
        ),
        "max_abs_loo_change": float(
            max_row["absolute_change"]
        ),
        "most_influential_subject": int(
            max_row["omitted_subject"]
        ),
        "all_loo_estimates_same_direction": bool(
            np.all(
                loo["loo_group_fisher_mean_r"] * group_r > 0
            )
        ),
        "previous_correlation_max_difference": float(
            max_difference
        )
    })

    plot_data[name] = {
        "subject": sub.copy(),
        "loo": loo.copy(),
        "group_r": group_r,
        "median_r": median_r
    }

    print(f"Fisher mean r: {group_r:.4f}")
    print(f"Bootstrap 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Median r: {median_r:.4f}")
    print(f"10% trimmed Fisher mean r: {trimmed_r:.4f}")
    print(f"Positive/negative: {positive}/{negative}")
    print(f"Sign test p: {sign_p:.5f}")
    print(
        "Most influential subject:",
        int(max_row["omitted_subject"])
    )
    print(
        "Maximum leave-one-subject-out change:",
        f"{max_row['absolute_change']:.5f}"
    )

# Save tables.
details = pd.concat(
    all_records, ignore_index=True
)

summary = pd.DataFrame(summary_records)

details_path = (
    OUT / "SAM40_SUBJECT_INFLUENCE_DETAILS.csv"
)

summary_path = (
    OUT / "SAM40_SUBJECT_INFLUENCE_SUMMARY.csv"
)

loo_path = (
    OUT / "SAM40_LEAVE_ONE_SUBJECT_OUT.csv"
)

details.to_csv(details_path, index=False)
summary.to_csv(summary_path, index=False)

loo_all = pd.concat(
    [v["loo"] for v in plot_data.values()],
    ignore_index=True
)

loo_all.to_csv(loo_path, index=False)

# Academic figure: subject distribution and influence.
fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for row, candidate in enumerate(CANDIDATES):

    name = candidate["name"]
    item = plot_data[name]

    sub = item["subject"]
    loo = item["loo"]

    ax1 = axes[row, 0]

    ax1.scatter(
        sub["correlation_rank"],
        sub["individual_r"],
        s=35
    )

    ax1.axhline(0, linestyle="--", linewidth=1)
    ax1.axhline(
        item["group_r"],
        linestyle="-",
        linewidth=1.5,
        label="Fisher mean"
    )

    ax1.axhline(
        item["median_r"],
        linestyle=":",
        linewidth=1.5,
        label="Median"
    )

    ax1.set_title(
        candidate["label"] + ": Individual associations"
    )

    ax1.set_xlabel("Subjects (sorted by correlation)")
    ax1.set_ylabel("Task-adjusted correlation")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.2)

    ax2 = axes[row, 1]

    loo = loo.sort_values("omitted_subject")

    ax2.scatter(
        loo["omitted_subject"],
        loo["loo_group_fisher_mean_r"],
        s=35
    )

    ax2.axhline(
        item["group_r"],
        linestyle="-",
        linewidth=1.5,
        label="Full cohort"
    )

    ax2.axhline(0, linestyle="--", linewidth=1)

    ax2.set_title(
        candidate["label"] + ": Leave-one-subject-out"
    )

    ax2.set_xlabel("Omitted subject")
    ax2.set_ylabel("Group Fisher mean r")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)

fig.suptitle(
    "SAM40: Subject-level Influence Analysis",
    fontsize=15
)

fig.tight_layout()

figure_path = (
    OUT / "SAM40_SUBJECT_INFLUENCE_FIGURE.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Markdown report.
report = [
    "# SAM40 Subject-level Influence Analysis",
    "",
    "## Design",
    "",
    "- Subjects: 40",
    "- Rated trials: 360",
    "- Candidate features: 2",
    "- Individual correlation: within-subject, within-task adjusted",
    f"- Subject bootstrap repetitions: {N_BOOT}",
    "- Leave-one-subject-out analysis: Yes",
    "- Robust outlier screening: MAD modified Z > 3.5",
    "- Original correlations reproduced: Yes",
    "- Source data modified: No",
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
    "## Interpretation cautions",
    "",
    "1. Individual correlations are based on only nine rated trials.",
    "2. Bootstrap resamples subjects, not individual trials.",
    "3. The bootstrap interval does not include within-subject "
    "measurement uncertainty.",
    "4. MAD flags are screening indicators, not grounds for excluding subjects.",
    "5. Sign tests describe the balance of positive and negative "
    "subject correlations; they do not establish a population biomarker.",
    "6. Leave-one-subject-out analysis evaluates influence on the "
    "group estimate, not independent replication.",
    "7. The two features were selected in an earlier exploratory search.",
    "",
    "## Output files",
    "",
    "- SAM40_SUBJECT_INFLUENCE_DETAILS.csv",
    "- SAM40_SUBJECT_INFLUENCE_SUMMARY.csv",
    "- SAM40_LEAVE_ONE_SUBJECT_OUT.csv",
    "- SAM40_SUBJECT_INFLUENCE_FIGURE.png",
]

report_path = (
    OUT / "SAM40_SUBJECT_INFLUENCE_REPORT.md"
)

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("SAM40 SUBJECT INFLUENCE ANALYSIS COMPLETE")
print("=" * 72)

print("\nSUMMARY:")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOutput directory:", OUT)
print("Details:", details_path)
print("Summary:", summary_path)
print("LOSO:", loo_path)
print("Figure:", figure_path)
print("Report:", report_path)

print("\nSubject records:", len(details))
print("Expected:", 80)
print("GPU used: False")
print("Training performed: False")
print("Source data modified: False")
print("=" * 72)
