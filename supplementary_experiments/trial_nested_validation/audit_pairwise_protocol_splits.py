import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
)

BASE = Path("supplementary_experiments/trial_nested_validation")
SOURCE = BASE / "PAIRWISE_FULL_LOSO/summary/SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
OUT = BASE / "PAIRWISE_PROTOCOL_COMPARISON_V1"

OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
N_SPLITS = 5

# --------------------------------------------------
# 1. Recover the original 295 usable pairs
# --------------------------------------------------

pred = pd.read_csv(SOURCE)
eeg = pred[pred.model == "EEG_pairwise"].copy()

COLS = [
    "pair_id", "subject_id", "task",
    "trial_a", "trial_b", "pair_type", "true_label"
]

for col in COLS[1:]:
    inconsistent = eeg.groupby("pair_id")[col].nunique()
    if (inconsistent != 1).any():
        raise RuntimeError(f"Inconsistent metadata: {col}")

pairs = eeg[COLS].drop_duplicates("pair_id").reset_index(drop=True)

pairs["subject_id"] = pairs["subject_id"].astype(int)
pairs["true_label"] = pairs["true_label"].astype(int)
pairs["subject_task"] = (
    pairs.subject_id.astype(str) + "::" + pairs.task.astype(str)
)

assert len(pairs) == 295
assert pairs.pair_id.is_unique
assert pairs.subject_id.nunique() == 40
assert set(pairs.true_label.unique()) == {0, 1}

print("Original predictions:", len(pred))
print("Unique usable pairs:", len(pairs))
print("Subjects:", pairs.subject_id.nunique())
print("Labels:", pairs.true_label.value_counts().to_dict())

# --------------------------------------------------
# 2. Leakage audit helpers
# --------------------------------------------------

def trial_keys(frame):
    result = set()

    for r in frame.itertuples():
        result.add((r.subject_id, r.task, r.trial_a))
        result.add((r.subject_id, r.task, r.trial_b))

    return result


def audit_split(protocol, seed, fold, train_idx, test_idx):
    tr = pairs.iloc[train_idx].copy()
    te = pairs.iloc[test_idx].copy()

    train_subjects = set(tr.subject_id)
    test_subjects = set(te.subject_id)

    train_groups = set(tr.subject_task)
    test_groups = set(te.subject_task)

    train_trials = trial_keys(tr)
    test_trials = trial_keys(te)

    train_pairs = set(tr.pair_id)
    test_pairs = set(te.pair_id)

    shared_subjects = train_subjects & test_subjects
    shared_groups = train_groups & test_groups
    shared_trials = train_trials & test_trials
    shared_pairs = train_pairs & test_pairs

    if shared_pairs:
        raise RuntimeError(
            f"{protocol}: pair leakage in seed={seed}, fold={fold}"
        )

    return {
        "protocol": protocol,
        "seed": seed,
        "fold": fold,
        "train_pairs": len(tr),
        "test_pairs": len(te),
        "train_subjects": len(train_subjects),
        "test_subjects": len(test_subjects),
        "shared_subjects": len(shared_subjects),
        "shared_subject_task_groups": len(shared_groups),
        "shared_trial_keys": len(shared_trials),
        "shared_pair_ids": len(shared_pairs),
        "train_negative": int((tr.true_label == 0).sum()),
        "train_positive": int((tr.true_label == 1).sum()),
        "test_negative": int((te.true_label == 0).sum()),
        "test_positive": int((te.true_label == 1).sum()),
    }


audit_rows = []
coverage_rows = []

# --------------------------------------------------
# 3. Protocol A: Random Pair Split
# --------------------------------------------------

for seed in SEEDS:

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    counts = np.zeros(len(pairs), dtype=int)

    for fold, (tr, te) in enumerate(
        splitter.split(pairs, pairs.true_label), 1
    ):
        audit_rows.append(
            audit_split("random_pair", seed, fold, tr, te)
        )
        counts[te] += 1

    coverage_rows.append({
        "protocol": "random_pair",
        "seed": seed,
        "pairs": len(pairs),
        "pairs_tested_once": int((counts == 1).sum()),
        "pairs_not_tested": int((counts == 0).sum()),
        "pairs_tested_multiple": int((counts > 1).sum()),
        "min_test_count": int(counts.min()),
        "max_test_count": int(counts.max()),
    })

    assert np.all(counts == 1)


# --------------------------------------------------
# 4. Protocol B: Subject-Task Grouped Split
# --------------------------------------------------

for seed in SEEDS:

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    counts = np.zeros(len(pairs), dtype=int)

    for fold, (tr, te) in enumerate(
        splitter.split(
            pairs,
            pairs.true_label,
            groups=pairs.subject_task,
        ), 1
    ):
        row = audit_split(
            "subject_task_grouped", seed, fold, tr, te
        )

        assert row["shared_subject_task_groups"] == 0
        assert row["shared_trial_keys"] == 0

        audit_rows.append(row)
        counts[te] += 1

    coverage_rows.append({
        "protocol": "subject_task_grouped",
        "seed": seed,
        "pairs": len(pairs),
        "pairs_tested_once": int((counts == 1).sum()),
        "pairs_not_tested": int((counts == 0).sum()),
        "pairs_tested_multiple": int((counts > 1).sum()),
        "min_test_count": int(counts.min()),
        "max_test_count": int(counts.max()),
    })

    assert np.all(counts == 1)


# --------------------------------------------------
# 5. Protocol C: Leave-One-Subject-Out
# --------------------------------------------------

counts = np.zeros(len(pairs), dtype=int)

for sid in sorted(pairs.subject_id.unique()):

    tr = np.flatnonzero(
        pairs.subject_id.to_numpy() != sid
    )

    te = np.flatnonzero(
        pairs.subject_id.to_numpy() == sid
    )

    row = audit_split("loso", 42, int(sid), tr, te)

    assert row["shared_subjects"] == 0
    assert row["shared_subject_task_groups"] == 0
    assert row["shared_trial_keys"] == 0

    audit_rows.append(row)
    counts[te] += 1

coverage_rows.append({
    "protocol": "loso",
    "seed": 42,
    "pairs": len(pairs),
    "pairs_tested_once": int((counts == 1).sum()),
    "pairs_not_tested": int((counts == 0).sum()),
    "pairs_tested_multiple": int((counts > 1).sum()),
    "min_test_count": int(counts.min()),
    "max_test_count": int(counts.max()),
})

assert np.all(counts == 1)


# --------------------------------------------------
# 6. Save and summarize
# --------------------------------------------------

audit = pd.DataFrame(audit_rows)
coverage = pd.DataFrame(coverage_rows)

audit.to_csv(OUT / "SPLIT_AUDIT.csv", index=False)
coverage.to_csv(OUT / "SPLIT_COVERAGE.csv", index=False)

summary = audit.groupby("protocol").agg(
    n_splits=("fold", "count"),
    mean_train_pairs=("train_pairs", "mean"),
    mean_test_pairs=("test_pairs", "mean"),
    mean_shared_subjects=("shared_subjects", "mean"),
    mean_shared_groups=("shared_subject_task_groups", "mean"),
    mean_shared_trials=("shared_trial_keys", "mean"),
    max_shared_pairs=("shared_pair_ids", "max"),
)

print("\n========== SPLIT AUDIT SUMMARY ==========")
print(summary.to_string())

print("\n========== COVERAGE ==========")
print(coverage.to_string(index=False))

assert (coverage.pairs_tested_once == 295).all()
assert (coverage.pairs_not_tested == 0).all()
assert (coverage.pairs_tested_multiple == 0).all()

assert (
    audit[audit.protocol == "subject_task_grouped"]
    .shared_subject_task_groups == 0
).all()

assert (
    audit[audit.protocol == "loso"]
    .shared_subjects == 0
).all()

manifest = {
    "experiment": "SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1",
    "source": str(SOURCE),
    "n_usable_pairs": 295,
    "n_subjects": 40,
    "seeds": SEEDS,
    "n_splits": N_SPLITS,
    "protocols": {
        "random_pair": "Repeated stratified 5-fold pair-level CV",
        "subject_task_grouped": "Repeated stratified 5-fold Subject-Task grouped CV",
        "loso": "40-fold Leave-One-Subject-Out",
    },
    "all_pairs_tested_exactly_once_per_repeat": True,
    "pair_overlap": False,
    "group_leakage_expected": {
        "random_pair": True,
        "subject_task_grouped": False,
        "loso": False,
    },
    "model_training_started": False,
}

with open(OUT / "SPLIT_AUDIT_MANIFEST.json", "w") as f:
    json.dump(manifest, f, indent=2)

print("\nSPLIT AUDIT PASS")
print("Model training: NOT STARTED")
print("Output:", OUT)
