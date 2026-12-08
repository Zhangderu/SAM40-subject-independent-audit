from pathlib import Path
from datetime import datetime
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT
    / "outputs/feature_stability_audit/20261126_161238"
    / "SAM40_SUBJECT_DIRECTION_STABILITY.csv"
)

if not SOURCE.exists():
    matches = list(
        (ROOT / "outputs/feature_stability_audit").rglob(
            "SAM40_SUBJECT_DIRECTION_STABILITY.csv"
        )
    )
    if not matches:
        raise FileNotFoundError(
            "Cannot locate SAM40_SUBJECT_DIRECTION_STABILITY.csv"
        )
    SOURCE = matches[-1]

print("=" * 72)
print("SAM40 CANDIDATE SUBJECT-LEVEL ANALYSIS")
print("=" * 72)
print("Source:", SOURCE)
print("Mode: READ ONLY")
print("GPU: NOT USED")
print("Model training: NOT USED")

df = pd.read_csv(SOURCE, low_memory=False)

print("\nSource shape:", df.shape)
print("Columns:", df.columns.tolist())

def find_column(candidates):
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(c).lower()): c
        for c in df.columns
    }
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())
        if key in normalized:
            return normalized[key]
    raise ValueError(
        f"Required column missing: {candidates}\n"
        f"Available columns: {df.columns.tolist()}"
    )

REP = find_column(["representation"])
INDEX = find_column(["feature_index_0based", "feature_index"])
SUBJECT = find_column([
    "subject_id", "subject", "subject_code"
])
CORR = find_column(["task_adjusted_r"])

def normalize(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def representation_mask(series, target):
    values = series.map(normalize)

    if target == "Time":
        return values == "time"
    if target == "Frequency":
        return values == "frequency"
    if target == "TimeFrequency":
        return values.str.startswith("timefrequency")

    raise ValueError(target)

CANDIDATES = [
    {
        "name": "Time_154_Skewness_Ch09",
        "representation": "Time",
        "index": 154,
        "feature": "Skewness",
        "channel": "Ch09"
    },
    {
        "name": "Time_401_Minimum_Ch23",
        "representation": "Time",
        "index": 401,
        "feature": "Minimum",
        "channel": "Ch23"
    },
    {
        "name": "Frequency_510_BetaAlpha_Ch32",
        "representation": "Frequency",
        "index": 510,
        "feature": "Beta/Alpha ratio",
        "channel": "Ch32"
    },
    {
        "name": "TF_602_DeltaRelative_Ch31",
        "representation": "TimeFrequency",
        "index": 602,
        "feature": "Delta relative power, 2.5–3 s",
        "channel": "Ch31"
    }
]

df[INDEX] = pd.to_numeric(df[INDEX], errors="coerce")
df[CORR] = pd.to_numeric(df[CORR], errors="coerce")

rng = np.random.default_rng(20261126)
N_BOOT = 10000

subject_records = []
summary_records = []

for candidate in CANDIDATES:

    name = candidate["name"]

    mask = (
        representation_mask(
            df[REP], candidate["representation"]
        )
        & (df[INDEX] == candidate["index"])
    )

    sub = df.loc[mask].copy()

    if sub.empty:
        raise ValueError(
            f"Candidate not found: {name}\n"
            f"Available representations: "
            f"{df[REP].unique().tolist()}"
        )

    sub = sub.dropna(subset=[CORR])

    if sub[SUBJECT].duplicated().any():
        raise ValueError(
            f"Duplicate subject rows for {name}. "
            "Check source table structure before analysis."
        )

    r = sub[CORR].to_numpy(dtype=float)

    if len(r) < 10:
        raise ValueError(
            f"Insufficient subjects for {name}: {len(r)}"
        )

    if not np.all(np.isfinite(r)):
        raise ValueError(f"Non-finite correlations: {name}")

    if np.any(np.abs(r) > 1):
        raise ValueError(f"Invalid correlation outside [-1,1]: {name}")

    # Fisher z transformation
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))

    # Bootstrap subjects, not windows or trials
    boot = np.empty(N_BOOT)

    for i in range(N_BOOT):
        sampled = rng.choice(z, size=len(z), replace=True)
        boot[i] = np.mean(sampled)

    ci_low, ci_high = np.tanh(
        np.quantile(boot, [0.025, 0.975])
    )

    # Exploratory paired-subject sign test
    if np.allclose(z, 0):
        p_value = 1.0
    else:
        p_value = float(
            wilcoxon(
                z,
                alternative="two-sided",
                method="auto"
            ).pvalue
        )

    positive = int(np.sum(r > 0))
    negative = int(np.sum(r < 0))
    zero = int(np.sum(r == 0))

    summary_records.append({
        "candidate": name,
        "representation": candidate["representation"],
        "feature_index": candidate["index"],
        "feature": candidate["feature"],
        "channel": candidate["channel"],
        "n_subjects": len(r),
        "mean_r": np.mean(r),
        "median_r": np.median(r),
        "std_r": np.std(r, ddof=1),
        "q25_r": np.quantile(r, 0.25),
        "q75_r": np.quantile(r, 0.75),
        "min_r": np.min(r),
        "max_r": np.max(r),
        "positive_n": positive,
        "negative_n": negative,
        "zero_n": zero,
        "positive_fraction": positive / len(r),
        "negative_fraction": negative / len(r),
        "fisher_mean_r": np.tanh(np.mean(z)),
        "bootstrap_95ci_low": ci_low,
        "bootstrap_95ci_high": ci_high,
        "wilcoxon_p_nominal": p_value
    })

    for _, row in sub.iterrows():
        value = float(row[CORR])

        subject_records.append({
            "candidate": name,
            "representation": candidate["representation"],
            "feature_index": candidate["index"],
            "subject": row[SUBJECT],
            "task_adjusted_r": value,
            "fisher_z": np.arctanh(
                np.clip(value, -0.999999, 0.999999)
            )
        })

    print(
        f"[PASS] {name}: "
        f"N={len(r)}, "
        f"positive={positive}, "
        f"negative={negative}, "
        f"mean r={np.mean(r):.4f}"
    )

summary = pd.DataFrame(summary_records)

# Benjamini-Hochberg correction across these four candidate tests.
# This does NOT correct the original selection from 1728 features.
p = summary["wilcoxon_p_nominal"].to_numpy()
order = np.argsort(p)
ranked = p[order]

q = np.minimum.accumulate(
    (ranked * len(p) / np.arange(1, len(p) + 1))[::-1]
)[::-1]

q_values = np.empty(len(p))
q_values[order] = np.minimum(q, 1.0)

summary["BH_q_four_candidates"] = q_values

subject_df = pd.DataFrame(subject_records)

# New timestamped output directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs" / "candidate_subject_analysis" / timestamp
OUT.mkdir(parents=True, exist_ok=False)

subject_df.to_csv(
    OUT / "SAM40_CANDIDATE_SUBJECT_CORRELATIONS.csv",
    index=False
)

summary.to_csv(
    OUT / "SAM40_CANDIDATE_SUBJECT_SUMMARY.csv",
    index=False
)

# Distribution figure
fig, ax = plt.subplots(figsize=(11, 6))

groups = [
    subject_df.loc[
        subject_df["candidate"] == c["name"],
        "task_adjusted_r"
    ].to_numpy()
    for c in CANDIDATES
]

labels = [
    "Time: Skewness",
    "Time: Minimum",
    "Frequency: Beta/Alpha",
    "TF: Delta relative"
]

positions = np.arange(1, len(groups) + 1)

ax.boxplot(
    groups,
    tick_labels=labels,
    showfliers=False,
    widths=0.5
)

for i, values in enumerate(groups):
    jitter = rng.uniform(-0.08, 0.08, len(values))
    ax.scatter(
        positions[i] + jitter,
        values,
        alpha=0.65,
        s=28
    )

ax.axhline(0, linestyle="--", linewidth=1)
ax.set_ylabel("Subject-level task-adjusted correlation (r)")
ax.set_title("SAM40: Individual Differences in EEG-Rating Associations")
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=12, ha="right")
fig.tight_layout()

fig.savefig(
    OUT / "SAM40_CANDIDATE_SUBJECT_DISTRIBUTION.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Markdown report
report = [
    "# SAM40 Candidate Subject-Level Analysis",
    "",
    f"- Source: `{SOURCE}`",
    "- Analysis unit: subject",
    "- Bootstrap unit: subject",
    f"- Bootstrap repetitions: {N_BOOT}",
    "- GPU: not used",
    "- Model training: not performed",
    "- Source files modified: no",
    "",
    "## Candidate summary",
    "",
    summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    "",
    "## Interpretation limitations",
    "",
    "1. Each subject has only 9 rated trials across three tasks.",
    "2. Subject-level correlations are exploratory and may be unstable.",
    "3. Candidates were selected using the same dataset; this is not independent validation.",
    "4. BH correction covers only these four candidates, not the original 1728-feature search.",
    "5. Correlation does not establish causation or pressure specificity.",
    "6. No real electrode names are inferred from generic channel IDs.",
    "",
    "## Files",
    "",
    "- `SAM40_CANDIDATE_SUBJECT_CORRELATIONS.csv`",
    "- `SAM40_CANDIDATE_SUBJECT_SUMMARY.csv`",
    "- `SAM40_CANDIDATE_SUBJECT_DISTRIBUTION.png`"
]

(OUT / "SAM40_CANDIDATE_SUBJECT_ANALYSIS.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("SUBJECT ANALYSIS COMPLETE")
print("=" * 72)
print(summary.to_string(index=False))
print("\nOutput:", OUT)
print("Source data modified: False")
print("GPU used: False")
print("=" * 72)
