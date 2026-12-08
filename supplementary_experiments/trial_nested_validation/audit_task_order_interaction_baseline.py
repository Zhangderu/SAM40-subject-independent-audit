import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

BASE = Path("supplementary_experiments/trial_nested_validation")
PERM = BASE / "PAIRWISE_PERMUTATION"

ORIGINAL = (
    BASE / "PAIRWISE_FULL_LOSO/summary/"
    "SAM40_PAIRWISE_OUTER_PREDICTIONS.csv"
)

MANIFEST = PERM / "PERMUTATION_MANIFEST.csv"
OUT = PERM / "TASK_INTERACTION_BASELINE_AUDIT"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["EEG_pairwise"]


def load_data(pid):

    if pid == 0:
        pred = pd.read_csv(ORIGINAL)

        eeg = pred[pred.model == "EEG_pairwise"].copy()

        pairs = (
            eeg[
                ["pair_id", "subject_id", "task",
                 "pair_type", "true_label"]
            ]
            .drop_duplicates("pair_id")
            .rename(columns={"true_label": "label"})
        )

    else:
        folder = PERM / "permutations" / f"P{pid:04d}"

        pairs = pd.read_csv(folder / "USABLE_PAIRS.csv")

        paths = sorted(
            (folder / "configs").glob("*/outer_predictions.csv")
        )

        if len(paths) != 240:
            raise RuntimeError(
                f"P{pid:04d}: expected 240 config files, "
                f"found {len(paths)}"
            )

        pred = pd.concat(
            [pd.read_csv(p) for p in paths],
            ignore_index=True
        )

        eeg = pred[pred.model == "EEG_pairwise"].copy()

    pairs["label"] = pairs["label"].astype(int)
    pairs["subject_id"] = pairs["subject_id"].astype(int)

    if len(pairs) != 295:
        raise RuntimeError(f"P{pid:04d}: invalid pair count")

    if pairs.pair_id.duplicated().any():
        raise RuntimeError(f"P{pid:04d}: duplicate pair IDs")

    eeg["true_label"] = eeg["true_label"].astype(int)

    if eeg.duplicated(
        ["outer_subject", "representation", "setting", "pair_id"]
    ).any():
        raise RuntimeError(f"P{pid:04d}: duplicate EEG predictions")

    label_map = pairs.set_index("pair_id")["label"]

    expected = eeg.pair_id.map(label_map)

    if expected.isna().any():
        raise RuntimeError(f"P{pid:04d}: unknown pair IDs")

    if not np.array_equal(
        expected.to_numpy(),
        eeg.true_label.to_numpy()
    ):
        raise RuntimeError(f"P{pid:04d}: label mismatch")

    return pairs, eeg


def fit_interaction_baseline(pairs):

    rows = []

    for sid in sorted(pairs.subject_id.unique()):

        train = pairs.subject_id != sid
        test = ~train

        tr = pairs.loc[train]
        te = pairs.loc[test]

        train_dicts = [
            {
                "task_pair_type":
                    f"{r.task}::{r.pair_type}"
            }
            for r in tr.itertuples()
        ]

        test_dicts = [
            {
                "task_pair_type":
                    f"{r.task}::{r.pair_type}"
            }
            for r in te.itertuples()
        ]

        vectorizer = DictVectorizer(sparse=True)

        X_train = vectorizer.fit_transform(train_dicts)
        X_test = vectorizer.transform(test_dicts)

        y_train = tr.label.to_numpy(dtype=int)

        if len(np.unique(y_train)) != 2:
            raise RuntimeError(
                f"Subject {sid}: training labels lack a class"
            )

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test).astype(int)

        result = te[
            ["pair_id", "task", "label"]
        ].copy()

        result["outer_subject"] = f"S{sid:02d}"

        result["baseline_interaction_pred"] = predictions

        rows.append(result)

    return pd.concat(rows, ignore_index=True)


def holm_adjust(p):

    p = np.asarray(p, dtype=float)

    order = np.argsort(p)
    adjusted = np.empty(len(p))

    running = 0.0
    m = len(p)

    for rank, idx in enumerate(order):

        running = max(
            running,
            (m - rank) * p[idx]
        )

        adjusted[idx] = min(1.0, running)

    return adjusted


def main():

    manifest = pd.read_csv(MANIFEST)

    complete = manifest.loc[
        manifest.status == "COMPLETE",
        "permutation_id"
    ].astype(int).tolist()

    pids = [0] + sorted(complete)

    print("Permutation count:", len(complete))

    subject_results = []
    prediction_results = []

    for pid in pids:

        print(f"Auditing P{pid:04d}...", flush=True)

        pairs, eeg = load_data(pid)

        baseline = fit_interaction_baseline(pairs)

        merged = eeg.merge(
            baseline[
                [
                    "outer_subject",
                    "pair_id",
                    "baseline_interaction_pred"
                ]
            ],
            on=["outer_subject", "pair_id"],
            how="left",
            validate="many_to_one"
        )

        if merged.baseline_interaction_pred.isna().any():
            raise RuntimeError(
                f"P{pid:04d}: missing baseline predictions"
            )

        merged["eeg_correct"] = (
            merged.predicted_label.astype(int)
            == merged.true_label
        ).astype(int)

        merged["baseline_correct"] = (
            merged.baseline_interaction_pred.astype(int)
            == merged.true_label
        ).astype(int)

        merged["permutation_id"] = pid

        prediction_results.append(
            merged[
                [
                    "permutation_id",
                    "outer_subject",
                    "representation",
                    "setting",
                    "pair_id",
                    "task",
                    "true_label",
                    "predicted_label",
                    "baseline_interaction_pred"
                ]
            ]
        )

        subject = (
            merged.groupby(
                [
                    "permutation_id",
                    "representation",
                    "setting",
                    "task",
                    "outer_subject"
                ]
            )
            .agg(
                n_pairs=("pair_id", "nunique"),
                eeg_accuracy=("eeg_correct", "mean"),
                interaction_baseline_accuracy=(
                    "baseline_correct", "mean"
                )
            )
            .reset_index()
        )

        subject["gain"] = (
            subject.eeg_accuracy
            - subject.interaction_baseline_accuracy
        )

        subject_results.append(subject)

    subject = pd.concat(subject_results, ignore_index=True)

    predictions = pd.concat(
        prediction_results, ignore_index=True
    )

    keys = ["representation", "setting", "task"]

    summary = (
        subject.groupby(["permutation_id"] + keys)
        .agg(
            n_subjects=("outer_subject", "nunique"),
            eeg_accuracy=("eeg_accuracy", "mean"),
            baseline_accuracy=(
                "interaction_baseline_accuracy", "mean"
            ),
            gain=("gain", "mean"),
            median_gain=("gain", "median")
        )
        .reset_index()
    )

    observed = (
        summary[summary.permutation_id == 0]
        .set_index(keys)["gain"]
    )

    null = (
        summary[summary.permutation_id != 0]
        .pivot(
            index="permutation_id",
            columns=keys,
            values="gain"
        )
        .reindex(columns=observed.index)
    )

    B = len(null)

    if B != len(complete):
        raise RuntimeError("Incomplete permutation matrix")

    null_mean = null.mean()
    null_sd = null.std(ddof=1).replace(0, np.nan)

    null_max_z = (
        (null - null_mean) / null_sd
    ).max(axis=1)

    rows = []

    for key, obs in observed.items():

        values = null[key].dropna()

        rows.append({
            "representation": key[0],
            "setting": key[1],
            "task": key[2],
            "B_completed": B,
            "observed_gain": obs,
            "null_mean": values.mean(),
            "null_q025": values.quantile(0.025),
            "null_q975": values.quantile(0.975),
            "p_upper_raw": (
                1 + (values >= obs).sum()
            ) / (len(values) + 1),
            "p_two_sided_raw": (
                1 + (
                    np.abs(values - values.mean())
                    >= abs(obs - values.mean())
                ).sum()
            ) / (len(values) + 1),
            "p_maxstat": (
                1 + (
                    null_max_z >=
                    (obs - null_mean[key]) / null_sd[key]
                ).sum()
            ) / (B + 1)
        })

    tests = pd.DataFrame(rows)

    tests["p_upper_holm18"] = holm_adjust(
        tests.p_upper_raw.to_numpy()
    )

    subject.to_csv(
        OUT / "SUBJECT_METRICS.csv", index=False
    )

    summary.to_csv(
        OUT / "TASK_SUMMARY.csv", index=False
    )

    predictions.to_csv(
        OUT / "BASELINE_PREDICTIONS.csv", index=False
    )

    tests.to_csv(
        OUT / "PERMUTATION_COMPARISON.csv", index=False
    )

    print("\n========== INTERACTION BASELINE ==========")
    print(
        summary[summary.permutation_id == 0]
        .to_string(index=False)
    )

    print("\n========== PERMUTATION TESTS ==========")
    print(
        tests.sort_values("p_upper_raw")
        .to_string(index=False)
    )

    print("\nINTERACTION BASELINE AUDIT COMPLETE")


if __name__ == "__main__":
    main()
