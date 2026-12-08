import numpy as np
import pandas as pd

from pathlib import Path
from itertools import combinations
from scipy.stats import friedmanchisquare

ROOT = Path(
    "supplementary_experiments/trial_nested_validation/"
    "PAIRWISE_PERMUTATION/TASK_INTERACTION_BASELINE_AUDIT"
)

INPUT = ROOT / "SUBJECT_METRICS.csv"
OUT = ROOT / "TASK_INTERACTION_CONTRASTS"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = [
    "Mental Arithmetic",
    "Mirror Image Recognition",
    "Stroop"
]

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]

rng = np.random.default_rng(20261116)
N_BOOT = 10000


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty(len(p))
    running = 0.0

    for rank, idx in enumerate(order):
        running = max(running, (len(p)-rank)*p[idx])
        result[idx] = min(1.0, running)

    return result


df = pd.read_csv(INPUT)

required = {
    "permutation_id", "representation", "setting",
    "task", "outer_subject", "gain"
}

if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required-set(df.columns)}")

if df.duplicated(
    ["permutation_id", "representation", "setting",
     "task", "outer_subject"]
).any():
    raise ValueError("Duplicate subject-level observations")

PIDS = sorted(df.permutation_id.unique())

if 0 not in PIDS:
    raise ValueError("Original observations P0000 missing")

NULL_PIDS = [p for p in PIDS if p != 0]
B = len(NULL_PIDS)

if B != 21:
    raise ValueError(f"Expected 21 complete permutations, found {B}")

contrasts = {}
omnibus = {}

# Build subject-level repeated-measures data.
for pid in PIDS:
    for rep in REPS:
        for setting in SETTINGS:

            sub = df[
                (df.permutation_id == pid) &
                (df.representation == rep) &
                (df.setting == setting)
            ]

            wide = sub.pivot(
                index="outer_subject",
                columns="task",
                values="gain"
            ).reindex(columns=TASKS)

            complete = wide.dropna(subset=TASKS)

            if len(complete) < 30:
                raise ValueError(
                    f"Insufficient complete subjects: {pid}/{rep}/{setting}"
                )

            statistic = friedmanchisquare(
                *(complete[t].to_numpy() for t in TASKS)
            ).statistic

            omnibus[(pid, rep, setting)] = {
                "statistic": float(statistic),
                "n_subjects": len(complete)
            }

            for a, b in combinations(TASKS, 2):

                pair = wide[[a, b]].dropna()

                diff = pair[a] - pair[b]

                contrasts[(pid, rep, setting, a, b)] = diff


# 1. Omnibus permutation tests.
omnibus_rows = []

for rep in REPS:
    for setting in SETTINGS:

        obs = omnibus[(0, rep, setting)]["statistic"]

        null = np.array([
            omnibus[(p, rep, setting)]["statistic"]
            for p in NULL_PIDS
        ])

        p = (1 + np.sum(null >= obs)) / (B + 1)

        omnibus_rows.append({
            "representation": rep,
            "setting": setting,
            "n_subjects": omnibus[(0, rep, setting)]["n_subjects"],
            "observed_friedman": obs,
            "null_mean": null.mean(),
            "p_permutation": p
        })

omnibus_df = pd.DataFrame(omnibus_rows)

omnibus_df["p_holm6"] = holm(
    omnibus_df.p_permutation
)

# 2. Pairwise task contrasts.
contrast_keys = [
    (rep, setting, a, b)
    for rep in REPS
    for setting in SETTINGS
    for a, b in combinations(TASKS, 2)
]

null_matrix = np.array([
    [
        contrasts[(pid, *key)].mean()
        for key in contrast_keys
    ]
    for pid in NULL_PIDS
])

null_mean = null_matrix.mean(axis=0)
null_sd = null_matrix.std(axis=0, ddof=1)

if np.any(null_sd <= 0):
    raise ValueError("Zero variance in permutation contrast")

null_z = (null_matrix-null_mean)/null_sd
max_abs_z = np.max(np.abs(null_z), axis=1)

rows = []

for j, key in enumerate(contrast_keys):

    rep, setting, task_a, task_b = key

    observed = contrasts[(0, *key)]

    values = observed.to_numpy()
    obs_mean = values.mean()

    null = null_matrix[:, j]
    center = null_mean[j]

    p_two = (
        1 + np.sum(
            np.abs(null-center) >= abs(obs_mean-center)
        )
    ) / (B+1)

    obs_z = abs((obs_mean-center)/null_sd[j])

    p_max = (
        1 + np.sum(max_abs_z >= obs_z)
    ) / (B+1)

    boot = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(N_BOOT)
    ])

    rows.append({
        "representation": rep,
        "setting": setting,
        "task_A": task_a,
        "task_B": task_b,
        "n_subjects": len(values),
        "observed_mean_difference": obs_mean,
        "bootstrap_ci_lower": np.quantile(boot, 0.025),
        "bootstrap_ci_upper": np.quantile(boot, 0.975),
        "null_mean": center,
        "null_sd": null_sd[j],
        "p_two_sided": p_two,
        "p_maxstat18": p_max
    })

contrast_df = pd.DataFrame(rows)

contrast_df["p_holm18"] = holm(
    contrast_df.p_two_sided
)

omnibus_df.to_csv(
    OUT / "TASK_OMNIBUS_TESTS.csv", index=False
)

contrast_df.to_csv(
    OUT / "TASK_PAIRED_CONTRASTS.csv", index=False
)

print("\n========== TASK OMNIBUS ==========")
print(omnibus_df.to_string(index=False))

print("\n========== PAIRED TASK CONTRASTS ==========")
print(
    contrast_df.sort_values("p_two_sided")
    .to_string(index=False)
)

print("\n========== OUTPUT ==========")
print("TASK_OMNIBUS_TESTS.csv")
print("TASK_PAIRED_CONTRASTS.csv")
print(f"Permutations: {B}")

print("\nTASK INTERACTION ANALYSIS COMPLETE")
