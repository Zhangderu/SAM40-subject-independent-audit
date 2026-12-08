from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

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

N_BOOT = 1000
SEED = 20261126

CANDIDATES = [
    {
        "name": "Time_154_Skewness",
        "column": "Time_f0154",
        "label": "Time: Skewness",
        "representation": "Time"
    },
    {
        "name": "Time_401_Minimum",
        "column": "Time_f0401",
        "label": "Time: Minimum",
        "representation": "Time"
    },
    {
        "name": "Frequency_510_BetaAlpha",
        "column": "Frequency_f0510",
        "label": "Frequency: Beta/Alpha",
        "representation": "Frequency"
    },
    {
        "name": "TF_602_DeltaRelative",
        "column": "Time_Frequency_f0602",
        "label": "TF: Delta relative power",
        "representation": "Time-Frequency"
    }
]

rng = np.random.default_rng(SEED)


def scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def build_design(data, subject_column):
    """
    Subject fixed-effects regression.

    Reference task: Mental Arithmetic
    Task interactions: Mirror and Stroop
    Trial index: controlled using fixed effects
    """

    subject_cat = pd.Categorical(data[subject_column])

    codes = subject_cat.codes
    n_subjects = len(subject_cat.categories)

    if np.any(codes < 0):
        raise ValueError("Invalid subject category.")

    subject_dummies = (
        np.eye(n_subjects)[codes][:, 1:]
    )

    task = data["task"].to_numpy()

    mirror = (
        task == "Mirror Image Recognition"
    ).astype(float)

    stroop = (
        task == "Stroop"
    ).astype(float)

    trial = data["trial"].to_numpy()

    trial2 = (trial == 2).astype(float)
    trial3 = (trial == 3).astype(float)

    x = data["_x_std"].to_numpy(dtype=float)

    columns = [
        np.ones(len(data)),
        *[
            subject_dummies[:, i]
            for i in range(subject_dummies.shape[1])
        ],
        mirror,
        stroop,
        trial2,
        trial3,
        x,
        x * mirror,
        x * stroop
    ]

    names = [
        "Intercept",
        *[
            f"subject_{i}"
            for i in range(1, n_subjects)
        ],
        "task_Mirror",
        "task_Stroop",
        "trial_2",
        "trial_3",
        "x",
        "x_Mirror",
        "x_Stroop"
    ]

    return np.column_stack(columns), names


def linear_test(model, names, weights):
    """Cluster-robust linear contrast."""

    R = np.zeros((1, len(names)))

    for name, weight in weights.items():
        R[0, names.index(name)] = weight

    result = model.t_test(R)

    ci = np.asarray(result.conf_int())

    return {
        "estimate": scalar(result.effect),
        "p": scalar(result.pvalue),
        "robust_ci_low": float(ci[0, 0]),
        "robust_ci_high": float(ci[0, 1])
    }


def bh_adjust(pvalues):
    """Benjamini-Hochberg adjustment."""

    pvalues = np.asarray(pvalues, dtype=float)

    order = np.argsort(pvalues)
    ranked = pvalues[order]

    adjusted = (
        ranked * len(pvalues)
        / np.arange(1, len(pvalues) + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    output = np.empty(len(pvalues))
    output[order] = np.minimum(adjusted, 1.0)

    return output


print("=" * 72)
print("SAM40 TASK INTERACTION ANALYSIS")
print("=" * 72)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

print("Source:", SOURCE)
print("Bootstrap:", N_BOOT)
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

if df["trial_id"].duplicated().any():
    raise ValueError("Duplicate Trial IDs detected.")

if len(df) != 480:
    raise ValueError(
        f"Expected 480 Trial rows, got {len(df)}"
    )

df["rating"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

df["trial"] = pd.to_numeric(
    df["trial"], errors="raise"
).astype(int)

df["subject_id"] = df["subject_id"].astype(int)

# Exclude unrated Relaxation trials.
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
    raise ValueError("Expected 40 subjects.")

task_counts = data["task"].value_counts()

for task in TASKS:
    if task_counts.get(task, 0) != 120:
        raise ValueError(
            f"Unexpected trial count for {task}"
        )

subject_task_counts = (
    data.groupby(["subject_id", "task"])
    .size()
)

if not (subject_task_counts == 3).all():
    raise ValueError(
        "Expected exactly 3 trials per subject-task."
    )

if not data["trial"].isin([1, 2, 3]).all():
    raise ValueError("Unexpected trial index.")

print("\n[PASS] 360 rated trials")
print("[PASS] 40 subjects")
print("[PASS] 3 tasks")
print("[PASS] 3 trials per subject-task")

print("\nTask distribution:")
print(task_counts.to_string())

# Verify candidate columns.
for candidate in CANDIDATES:
    col = candidate["column"]

    if col not in data.columns:
        raise ValueError(
            f"Candidate column missing: {col}"
        )

    data[col] = pd.to_numeric(
        data[col], errors="coerce"
    )

    if not np.isfinite(
        data[col].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Invalid values in {col}"
        )

# Timestamped output directory.
timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUT = (
    ROOT / "outputs"
    / "task_interaction_analysis"
    / timestamp
)

OUT.mkdir(parents=True, exist_ok=False)

summary_records = []
bootstrap_records = []

for candidate in CANDIDATES:

    name = candidate["name"]
    col = candidate["column"]

    print("\n" + "-" * 65)
    print("ANALYZING:", name)

    work = data[
        [
            "subject_id",
            "task",
            "trial",
            "rating",
            "trial_id",
            col
        ]
    ].copy()

    work = work.rename(
        columns={col: "feature"}
    )

    # Center within each subject.
    # This removes stable between-subject feature differences.
    work["_x_centered"] = (
        work["feature"]
        - work.groupby("subject_id")["feature"]
        .transform("mean")
    )

    within_sd = work["_x_centered"].std(ddof=1)

    if not np.isfinite(within_sd) or within_sd <= 0:
        raise ValueError(
            f"Invalid within-subject SD: {name}"
        )

    # One pooled within-subject SD for interpretation.
    work["_x_std"] = (
        work["_x_centered"] / within_sd
    )

    # Original model.
    X, names = build_design(
        work, "subject_id"
    )

    y = work["rating"].to_numpy(dtype=float)

    model = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": work["subject_id"].to_numpy(),
            "use_correction": True
        }
    )

    # Joint test: do task-specific slopes differ?
    R = np.zeros((2, len(names)))

    R[0, names.index("x_Mirror")] = 1
    R[1, names.index("x_Stroop")] = 1

    interaction = model.f_test(R)

    interaction_F = scalar(interaction.fvalue)
    interaction_p = scalar(interaction.pvalue)

    print(
        f"[PASS] Model fitted: "
        f"F={interaction_F:.4f}, "
        f"p={interaction_p:.6g}"
    )

    contrasts = {
        "Mental Arithmetic": {"x": 1},
        "Mirror Image Recognition": {
            "x": 1,
            "x_Mirror": 1
        },
        "Stroop": {
            "x": 1,
            "x_Stroop": 1
        }
    }

    slope_results = {}

    for task, weights in contrasts.items():
        result = linear_test(
            model, names, weights
        )

        slope_results[task] = result

    differences = {
        "Mirror_minus_MentalArithmetic": {
            "x_Mirror": 1
        },
        "Stroop_minus_MentalArithmetic": {
            "x_Stroop": 1
        },
        "Mirror_minus_Stroop": {
            "x_Mirror": 1,
            "x_Stroop": -1
        }
    }

    difference_results = {}

    for label, weights in differences.items():
        difference_results[label] = linear_test(
            model, names, weights
        )

    # --------------------------------------------------
    # Cluster bootstrap: resample whole subjects.
    # Each sampled copy receives a unique bootstrap ID.
    # --------------------------------------------------

    bootstrap_values = {
        "Mental Arithmetic": [],
        "Mirror Image Recognition": [],
        "Stroop": [],
        "Mirror_minus_MentalArithmetic": [],
        "Stroop_minus_MentalArithmetic": [],
        "Mirror_minus_Stroop": []
    }

    subject_groups = {
        sid: work[
            work["subject_id"] == sid
        ].copy()
        for sid in subjects
    }

    for b in range(N_BOOT):

        sampled_subjects = rng.choice(
            subjects,
            size=len(subjects),
            replace=True
        )

        pieces = []

        for boot_id, sid in enumerate(
            sampled_subjects
        ):
            part = subject_groups[sid].copy()
            part["_boot_subject"] = boot_id
            pieces.append(part)

        boot = pd.concat(
            pieces, ignore_index=True
        )

        Xb, namesb = build_design(
            boot, "_boot_subject"
        )

        yb = boot["rating"].to_numpy(
            dtype=float
        )

        beta, _, _, _ = np.linalg.lstsq(
            Xb, yb, rcond=None
        )

        idx = {
            name: i
            for i, name in enumerate(namesb)
        }

        base = beta[idx["x"]]

        mirror = (
            base + beta[idx["x_Mirror"]]
        )

        stroop = (
            base + beta[idx["x_Stroop"]]
        )

        bootstrap_values[
            "Mental Arithmetic"
        ].append(base)

        bootstrap_values[
            "Mirror Image Recognition"
        ].append(mirror)

        bootstrap_values[
            "Stroop"
        ].append(stroop)

        bootstrap_values[
            "Mirror_minus_MentalArithmetic"
        ].append(mirror - base)

        bootstrap_values[
            "Stroop_minus_MentalArithmetic"
        ].append(stroop - base)

        bootstrap_values[
            "Mirror_minus_Stroop"
        ].append(mirror - stroop)

        if (b + 1) % 250 == 0:
            print(
                f"  Bootstrap: {b+1}/{N_BOOT}"
            )

    # Bootstrap summary.
    record = {
        "candidate": name,
        "feature_column": col,
        "representation": candidate["representation"],
        "n_subjects": 40,
        "n_trials": 360,
        "within_subject_feature_sd": within_sd,
        "interaction_F": interaction_F,
        "interaction_p": interaction_p
    }

    for task in TASKS:

        values = np.asarray(
            bootstrap_values[task]
        )

        low, high = np.quantile(
            values, [0.025, 0.975]
        )

        result = slope_results[task]

        key = task.replace(" ", "_")

        record[f"{key}_slope"] = result["estimate"]
        record[f"{key}_bootstrap_low"] = low
        record[f"{key}_bootstrap_high"] = high
        record[f"{key}_cluster_p"] = result["p"]

        for value in values:
            bootstrap_records.append({
                "candidate": name,
                "quantity": task,
                "bootstrap_value": value
            })

    for label, result in difference_results.items():

        values = np.asarray(
            bootstrap_values[label]
        )

        low, high = np.quantile(
            values, [0.025, 0.975]
        )

        record[f"{label}_estimate"] = result["estimate"]
        record[f"{label}_bootstrap_low"] = low
        record[f"{label}_bootstrap_high"] = high
        record[f"{label}_cluster_p"] = result["p"]

        for value in values:
            bootstrap_records.append({
                "candidate": name,
                "quantity": label,
                "bootstrap_value": value
            })

    summary_records.append(record)

    print("\nTask-specific slopes:")

    for task in TASKS:
        result = slope_results[task]
        print(
            f"  {task}: "
            f"{result['estimate']:.4f}, "
            f"cluster p={result['p']:.5f}"
        )

    print(
        f"  Task interaction p={interaction_p:.6g}"
    )

# --------------------------------------------------
# Multiple-comparison correction across four
# candidate-level joint interaction tests.
# --------------------------------------------------

summary = pd.DataFrame(summary_records)

summary["interaction_BH_q_four"] = bh_adjust(
    summary["interaction_p"].to_numpy()
)

bootstrap_df = pd.DataFrame(
    bootstrap_records
)

summary_path = (
    OUT / "SAM40_TASK_INTERACTION_SUMMARY.csv"
)

bootstrap_path = (
    OUT / "SAM40_TASK_INTERACTION_BOOTSTRAP.csv"
)

summary.to_csv(
    summary_path, index=False
)

bootstrap_df.to_csv(
    bootstrap_path, index=False
)

# --------------------------------------------------
# Figure: task-specific slopes and bootstrap CIs.
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

axes = axes.flatten()

for i, candidate in enumerate(CANDIDATES):

    ax = axes[i]
    row = summary.iloc[i]

    x_positions = np.arange(3)

    slopes = []
    lows = []
    highs = []

    for task in TASKS:

        key = task.replace(" ", "_")

        slopes.append(
            row[f"{key}_slope"]
        )

        lows.append(
            row[f"{key}_bootstrap_low"]
        )

        highs.append(
            row[f"{key}_bootstrap_high"]
        )

    slopes = np.asarray(slopes)
    lows = np.asarray(lows)
    highs = np.asarray(highs)

    ax.vlines(
        x_positions,
        lows,
        highs,
        linewidth=2
    )

    ax.scatter(
        x_positions,
        slopes,
        s=65,
        zorder=3
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_xticks(
        x_positions,
        ["Arithmetic", "Mirror", "Stroop"]
    )

    ax.set_title(
        candidate["label"],
        fontsize=12
    )

    ax.set_ylabel(
        "Rating change per 1 SD feature change"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.text(
        0.03,
        0.95,
        f"Interaction p={row['interaction_p']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9
    )

fig.suptitle(
    "SAM40: Task-dependent EEG-Rating Associations",
    fontsize=15
)

fig.tight_layout()

figure_path = (
    OUT / "SAM40_TASK_INTERACTION_PLOT.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# Markdown report.
# --------------------------------------------------

report = [
    "# SAM40 Task Interaction Analysis",
    "",
    f"- Source: `{SOURCE}`",
    "- Rated trials: 360",
    "- Subjects: 40",
    "- Tasks: 3",
    f"- Cluster bootstrap repetitions: {N_BOOT}",
    "- Subject fixed effects: Yes",
    "- Trial index control: Yes",
    "- Cluster-robust standard errors: Yes",
    "- GPU: Not used",
    "- Model training: Not performed",
    "- Source data modified: No",
    "",
    "## Candidate interaction results",
    "",
    "```text",
    summary[
        [
            "candidate",
            "interaction_F",
            "interaction_p",
            "interaction_BH_q_four"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    ),
    "```",
    "",
    "## Task-specific slopes",
    "",
    "Slopes are expressed as rating change per one pooled "
    "within-subject SD increase in the EEG feature.",
    "",
    "Bootstrap intervals resample whole subjects, not individual trials.",
    "",
    "## Interpretation limitations",
    "",
    "1. This is an exploratory association analysis.",
    "2. Each subject contributes only three trials per task.",
    "3. Four candidate features were selected from a previous "
    "1728-feature exploration.",
    "4. BH correction here covers four interaction tests only, "
    "not the original feature search.",
    "5. Interaction does not establish causality.",
    "6. Relaxation has no ratings and is excluded.",
    "7. Generic channel labels are retained.",
    "",
    "## Output files",
    "",
    "- SAM40_TASK_INTERACTION_SUMMARY.csv",
    "- SAM40_TASK_INTERACTION_BOOTSTRAP.csv",
    "- SAM40_TASK_INTERACTION_PLOT.png",
    "- SAM40_TASK_INTERACTION.md"
]

report_path = (
    OUT / "SAM40_TASK_INTERACTION.md"
)

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("SAM40 TASK INTERACTION ANALYSIS COMPLETE")
print("=" * 72)

print("\nFINAL INTERACTION RESULTS:")

print(
    summary[
        [
            "candidate",
            "interaction_F",
            "interaction_p",
            "interaction_BH_q_four"
        ]
    ].to_string(index=False)
)

print("\nOutput directory:", OUT)
print("Summary:", summary_path)
print("Bootstrap:", bootstrap_path)
print("Figure:", figure_path)
print("Report:", report_path)

print("\nGPU used: False")
print("Training performed: False")
print("Source data modified: False")
print("=" * 72)
