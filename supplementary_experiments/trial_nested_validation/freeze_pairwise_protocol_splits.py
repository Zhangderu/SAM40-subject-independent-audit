import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold,
)

BASE = Path("supplementary_experiments/trial_nested_validation")
SOURCE = BASE / "PAIRWISE_FULL_LOSO/summary/SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
AUDIT_MANIFEST = BASE / "PAIRWISE_PROTOCOL_COMPARISON_V1/SPLIT_AUDIT_MANIFEST.json"

OUT = BASE / "PAIRWISE_PROTOCOL_COMPARISON_V1/FROZEN_PROTOCOLS"

SEEDS = [42, 43, 44, 45, 46]
N_SPLITS = 5
INNER_SPLITS = 5
N_EXPECTED_PAIRS = 295
MASTER_SEED = 20261116

PROTOCOL_CODE = {
    "random_pair": 1,
    "subject_task_grouped": 2,
    "loso": 3,
}

OUTPUT_NAMES = [
    "OUTER_SPLIT_ASSIGNMENTS.csv",
    "INNER_SPLIT_ASSIGNMENTS.csv",
    "OUTER_SPLIT_AUDIT.csv",
    "INNER_SPLIT_AUDIT.csv",
    "SPLIT_VALIDATION_REPORT.md",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_existing():
    manifest_path = OUT / "SPLIT_FREEZE_MANIFEST.json"

    if not manifest_path.exists():
        return False

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest["source_sha256"] != sha256(SOURCE):
        raise RuntimeError("Source file changed after freeze.")

    for name, expected_hash in manifest["output_sha256"].items():
        path = OUT / name
        if not path.exists() or sha256(path) != expected_hash:
            raise RuntimeError(f"Frozen output integrity failure: {name}")

    print("EXISTING FREEZE VERIFIED")
    print("Source SHA-256:", manifest["source_sha256"])
    print("Outer assignments:", manifest["n_outer_assignment_rows"])
    print("Inner assignments:", manifest["n_inner_assignment_rows"])
    return True


def trial_keys(frame):
    result = set()

    for r in frame.itertuples():
        result.add((int(r.subject_id), str(r.task), int(r.trial_a)))
        result.add((int(r.subject_id), str(r.task), int(r.trial_b)))

    return result


def load_pairs():
    pred = pd.read_csv(SOURCE)

    required = {
        "pair_id", "subject_id", "task",
        "trial_a", "trial_b", "pair_type",
        "true_label", "model",
    }

    missing = required - set(pred.columns)
    if missing:
        raise RuntimeError(f"Missing source columns: {missing}")

    eeg = pred[pred.model == "EEG_pairwise"].copy()

    cols = [
        "pair_id", "subject_id", "task",
        "trial_a", "trial_b", "pair_type", "true_label",
    ]

    for col in cols[1:]:
        inconsistent = eeg.groupby("pair_id")[col].nunique(
            dropna=False
        )
        if (inconsistent > 1).any():
            raise RuntimeError(f"Inconsistent pair metadata: {col}")

    pairs = (
        eeg[cols]
        .drop_duplicates("pair_id")
        .sort_values("pair_id")
        .reset_index(drop=True)
    )

    pairs = pairs.rename(columns={"true_label": "label"})

    pairs["subject_id"] = pairs["subject_id"].astype(int)
    pairs["trial_a"] = pairs["trial_a"].astype(int)
    pairs["trial_b"] = pairs["trial_b"].astype(int)
    pairs["label"] = pairs["label"].astype(int)

    if len(pairs) != N_EXPECTED_PAIRS:
        raise RuntimeError(f"Expected 295 pairs, got {len(pairs)}")

    if not pairs.pair_id.is_unique:
        raise RuntimeError("Duplicate pair IDs")

    if set(pairs.label.unique()) != {0, 1}:
        raise RuntimeError("Source labels must contain both classes")

    if pairs.subject_id.nunique() != 40:
        raise RuntimeError("Expected 40 subjects")

    if pairs.isna().any().any():
        raise RuntimeError("Missing pair metadata")

    pairs["subject_task"] = (
        pairs.subject_id.astype(str)
        + "::"
        + pairs.task.astype(str)
    )

    return pairs


def add_assignment_rows(
    destination, pairs, indices, protocol, seed,
    outer_fold, role, inner_fold=None, inner_seed=None
):
    for idx in indices:
        r = pairs.iloc[int(idx)]

        row = {
            "protocol": protocol,
            "repeat_seed": int(seed),
            "outer_fold": str(outer_fold),
            "pair_id": r.pair_id,
            "role": role,
            "subject_id": int(r.subject_id),
            "task": r.task,
            "trial_a": int(r.trial_a),
            "trial_b": int(r.trial_b),
            "pair_type": r.pair_type,
            "label": int(r.label),
        }

        if inner_fold is not None:
            row["inner_fold"] = int(inner_fold)
            row["inner_seed"] = int(inner_seed)

        destination.append(row)


def audit_overlap(train, test):
    return {
        "shared_subjects": len(
            set(train.subject_id) & set(test.subject_id)
        ),
        "shared_subject_task_groups": len(
            set(train.subject_task) & set(test.subject_task)
        ),
        "shared_trial_keys": len(
            trial_keys(train) & trial_keys(test)
        ),
        "shared_pair_ids": len(
            set(train.pair_id) & set(test.pair_id)
        ),
    }


def make_outer_splits(pairs):
    outer_rows = []
    audit_rows = []
    splits = []

    def register(protocol, seed, fold, tr, te):
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)

        if set(tr) & set(te):
            raise RuntimeError("Outer index overlap")

        if len(set(tr) | set(te)) != len(pairs):
            raise RuntimeError("Outer split does not cover all pairs")

        train = pairs.iloc[tr].reset_index(drop=True)
        test = pairs.iloc[te].reset_index(drop=True)

        if set(train.label.unique()) != {0, 1}:
            raise RuntimeError(
                f"{protocol} {fold}: outer training missing a class"
            )

        if protocol != "loso":
            if set(test.label.unique()) != {0, 1}:
                raise RuntimeError(
                    f"{protocol} {fold}: outer test missing a class"
                )

        overlap = audit_overlap(train, test)

        if overlap["shared_pair_ids"] != 0:
            raise RuntimeError("Outer pair leakage")

        if protocol == "subject_task_grouped":
            if overlap["shared_subject_task_groups"] != 0:
                raise RuntimeError("Subject-task leakage")
            if overlap["shared_trial_keys"] != 0:
                raise RuntimeError("Trial leakage")

        if protocol == "loso":
            if overlap["shared_subjects"] != 0:
                raise RuntimeError("Subject leakage")
            if overlap["shared_subject_task_groups"] != 0:
                raise RuntimeError("Subject-task leakage")
            if overlap["shared_trial_keys"] != 0:
                raise RuntimeError("Trial leakage")

        add_assignment_rows(
            outer_rows, pairs, tr,
            protocol, seed, fold, "train"
        )
        add_assignment_rows(
            outer_rows, pairs, te,
            protocol, seed, fold, "test"
        )

        audit_rows.append({
            "protocol": protocol,
            "repeat_seed": seed,
            "outer_fold": fold,
            "train_pairs": len(train),
            "test_pairs": len(test),
            "train_subjects": train.subject_id.nunique(),
            "test_subjects": test.subject_id.nunique(),
            "train_negative": int((train.label == 0).sum()),
            "train_positive": int((train.label == 1).sum()),
            "test_negative": int((test.label == 0).sum()),
            "test_positive": int((test.label == 1).sum()),
            **overlap,
        })

        splits.append((protocol, seed, fold, tr, te))

    # Random Pair
    for seed in SEEDS:
        splitter = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tr, te) in enumerate(
            splitter.split(pairs, pairs.label), 1
        ):
            register(
                "random_pair", seed, f"F{fold:02d}", tr, te
            )

    # Subject-Task Grouped
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tr, te) in enumerate(
            splitter.split(
                pairs,
                pairs.label,
                groups=pairs.subject_task,
            ), 1
        ):
            register(
                "subject_task_grouped",
                seed, f"F{fold:02d}", tr, te
            )

    # LOSO
    for sid in sorted(pairs.subject_id.unique()):
        tr = np.flatnonzero(
            pairs.subject_id.to_numpy() != sid
        )
        te = np.flatnonzero(
            pairs.subject_id.to_numpy() == sid
        )

        register(
            "loso", 42, f"S{sid:02d}", tr, te
        )

    return outer_rows, audit_rows, splits


def make_inner_splits(pairs, outer_splits):
    assignment_rows = []
    audit_rows = []

    for protocol, seed, outer_fold, tr_idx, _ in outer_splits:
        outer_train = (
            pairs.iloc[tr_idx]
            .reset_index(drop=True)
        )

        fold_number = (
            int(str(outer_fold)[1:])
        )

        inner_seed = int(
            np.random.SeedSequence([
                MASTER_SEED,
                PROTOCOL_CODE[protocol],
                int(seed),
                fold_number,
            ]).generate_state(1)[0]
        )

        if protocol == "random_pair":
            splitter = StratifiedKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=inner_seed,
            )
            split_iter = splitter.split(
                outer_train, outer_train.label
            )

        else:
            if protocol == "subject_task_grouped":
                groups = outer_train.subject_task
            else:
                groups = outer_train.subject_id

            splitter = StratifiedGroupKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=inner_seed,
            )

            split_iter = splitter.split(
                outer_train,
                outer_train.label,
                groups=groups,
            )

        validation_counts = np.zeros(len(outer_train), dtype=int)

        for inner_fold, (itr, iva) in enumerate(split_iter, 1):
            train = outer_train.iloc[itr].reset_index(drop=True)
            valid = outer_train.iloc[iva].reset_index(drop=True)

            if set(train.pair_id) & set(valid.pair_id):
                raise RuntimeError("Inner pair overlap")

            if set(train.label.unique()) != {0, 1}:
                raise RuntimeError(
                    f"{protocol}/{outer_fold}/inner{inner_fold}: "
                    "inner training missing a class"
                )

            overlap = audit_overlap(train, valid)

            if protocol == "subject_task_grouped":
                if overlap["shared_subject_task_groups"] != 0:
                    raise RuntimeError("Inner subject-task leakage")
                if overlap["shared_trial_keys"] != 0:
                    raise RuntimeError("Inner trial leakage")

            if protocol == "loso":
                if overlap["shared_subjects"] != 0:
                    raise RuntimeError("Inner subject leakage")
                if overlap["shared_subject_task_groups"] != 0:
                    raise RuntimeError("Inner group leakage")
                if overlap["shared_trial_keys"] != 0:
                    raise RuntimeError("Inner trial leakage")

            add_assignment_rows(
                assignment_rows, outer_train, itr,
                protocol, seed, outer_fold,
                "train", inner_fold, inner_seed,
            )

            add_assignment_rows(
                assignment_rows, outer_train, iva,
                protocol, seed, outer_fold,
                "validation", inner_fold, inner_seed,
            )

            validation_counts[iva] += 1

            audit_rows.append({
                "protocol": protocol,
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "inner_seed": inner_seed,
                "train_pairs": len(train),
                "validation_pairs": len(valid),
                "train_subjects": train.subject_id.nunique(),
                "validation_subjects": valid.subject_id.nunique(),
                "train_negative": int((train.label == 0).sum()),
                "train_positive": int((train.label == 1).sum()),
                "validation_negative": int((valid.label == 0).sum()),
                "validation_positive": int((valid.label == 1).sum()),
                **overlap,
            })

        if not np.all(validation_counts == 1):
            raise RuntimeError(
                f"{protocol}/{outer_fold}: "
                "outer training pairs not validated exactly once"
            )

    return assignment_rows, audit_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if verify_existing():
        return

    expected_paths = [OUT / n for n in OUTPUT_NAMES]
    if any(p.exists() for p in expected_paths):
        raise RuntimeError(
            "Partial freeze outputs exist without a valid manifest. "
            "Inspect manually; do not overwrite."
        )

    pairs = load_pairs()

    print("Source pairs:", len(pairs))
    print("Subjects:", pairs.subject_id.nunique())

    outer_rows, outer_audit, outer_splits = make_outer_splits(pairs)

    print("Outer splits:", len(outer_splits))

    inner_rows, inner_audit = make_inner_splits(
        pairs, outer_splits
    )

    print("Inner splits:", len(inner_audit))

    outer_df = pd.DataFrame(outer_rows)
    inner_df = pd.DataFrame(inner_rows)
    outer_audit_df = pd.DataFrame(outer_audit)
    inner_audit_df = pd.DataFrame(inner_audit)

    # Every pair must be tested exactly once per repeated-CV seed.
    test_rows = outer_df[outer_df.role == "test"]

    for protocol in ["random_pair", "subject_task_grouped"]:
        for seed in SEEDS:
            g = test_rows[
                (test_rows.protocol == protocol)
                & (test_rows.repeat_seed == seed)
            ]
            counts = g.groupby("pair_id").size()

            if len(counts) != N_EXPECTED_PAIRS:
                raise RuntimeError("Incomplete outer test coverage")

            if not (counts == 1).all():
                raise RuntimeError("Repeated outer test coverage error")

    loso_test = test_rows[test_rows.protocol == "loso"]
    loso_counts = loso_test.groupby("pair_id").size()

    if len(loso_counts) != N_EXPECTED_PAIRS:
        raise RuntimeError("LOSO coverage incomplete")

    if not (loso_counts == 1).all():
        raise RuntimeError("LOSO test coverage error")

    outer_df = outer_df.sort_values(
        ["protocol", "repeat_seed", "outer_fold", "pair_id", "role"]
    ).reset_index(drop=True)

    inner_df = inner_df.sort_values(
        ["protocol", "repeat_seed", "outer_fold",
         "inner_fold", "pair_id", "role"]
    ).reset_index(drop=True)

    outputs = {
        "OUTER_SPLIT_ASSIGNMENTS.csv": outer_df,
        "INNER_SPLIT_ASSIGNMENTS.csv": inner_df,
        "OUTER_SPLIT_AUDIT.csv": outer_audit_df,
        "INNER_SPLIT_AUDIT.csv": inner_audit_df,
    }

    for name, df in outputs.items():
        tmp = OUT / (name + ".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(OUT / name)

    report = [
        "# SAM40 Pairwise Protocol Split Freeze",
        "",
        "Status: PASS",
        "",
        f"- Usable pairs: {len(pairs)}",
        f"- Subjects: {pairs.subject_id.nunique()}",
        f"- Outer splits: {len(outer_splits)}",
        f"- Inner splits: {len(inner_audit_df)}",
        f"- Outer assignment rows: {len(outer_df)}",
        f"- Inner assignment rows: {len(inner_df)}",
        "",
        "## Protocols",
        "",
        "- Random Pair: 5 seeds x stratified 5-fold.",
        "- Subject-Task Grouped: 5 seeds x stratified grouped 5-fold.",
        "- LOSO: 40 held-out subjects.",
        "",
        "## Inner validation",
        "",
        "- Random Pair: stratified pair-level 5-fold.",
        "- Subject-Task Grouped: grouped by subject-task.",
        "- LOSO: grouped by subject.",
        "",
        "## Validation",
        "",
        "- Every pair tested exactly once per repeat.",
        "- No pair overlap between train and test.",
        "- Subject-task and trial isolation checked for grouped protocols.",
        "- Subject isolation checked for LOSO and its inner CV.",
        "- Every inner training pair validated exactly once.",
        "- All inner training folds contain both classes.",
        "",
        "## Important interpretation",
        "",
        "The protocols have different training-set sizes. "
        "Performance differences must not be attributed solely "
        "to leakage or partition granularity.",
        "",
        "This freeze contains split assignments only. "
        "No model training was performed.",
    ]

    report_path = OUT / "SPLIT_VALIDATION_REPORT.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    output_hashes = {
        name: sha256(OUT / name)
        for name in OUTPUT_NAMES
    }

    manifest = {
        "experiment": "SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1",
        "status": "FROZEN",
        "source": str(SOURCE),
        "source_sha256": sha256(SOURCE),
        "audit_manifest_sha256": (
            sha256(AUDIT_MANIFEST)
            if AUDIT_MANIFEST.exists() else None
        ),
        "script_sha256": sha256(Path(__file__)),
        "n_pairs": len(pairs),
        "n_subjects": pairs.subject_id.nunique(),
        "outer_split_count": len(outer_splits),
        "inner_split_count": len(inner_audit_df),
        "n_outer_assignment_rows": len(outer_df),
        "n_inner_assignment_rows": len(inner_df),
        "outer_seeds": SEEDS,
        "outer_splits": N_SPLITS,
        "inner_splits": INNER_SPLITS,
        "master_seed": MASTER_SEED,
        "inner_seed_scheme": (
            "SeedSequence([MASTER_SEED, protocol_code, "
            "outer_seed, outer_fold_number])"
        ),
        "protocols": {
            "random_pair": "Repeated stratified 5-fold",
            "subject_task_grouped": (
                "Repeated StratifiedGroupKFold by subject_task"
            ),
            "loso": "40-fold Leave-One-Subject-Out",
        },
        "output_sha256": output_hashes,
        "model_training_started": False,
    }

    manifest_path = OUT / "SPLIT_FREEZE_MANIFEST.json"
    tmp = OUT / "SPLIT_FREEZE_MANIFEST.json.tmp"

    tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(manifest_path)

    print("\n========== FREEZE SUMMARY ==========")
    print("Outer splits:", len(outer_splits))
    print("Inner splits:", len(inner_audit_df))
    print("Outer assignment rows:", len(outer_df))
    print("Inner assignment rows:", len(inner_df))
    print("Status: FROZEN")
    print("Training: NOT STARTED")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
