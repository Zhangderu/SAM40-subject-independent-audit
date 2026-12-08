
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM40 Feature Stability Audit
============================================================
Purpose:
    Explore associations between 1,728 EEG features and
    subjective ratings, with emphasis on within-subject
    and within-task consistency.

Input:
    Time:          5280 x 576
    Frequency:     5280 x 512
    Time-Frequency:5280 x 640
    Window metadata: 5280 rows
    Rating audit:    480 rows

Analysis:
    1. Strict window_id alignment
    2. 11-window -> 1-trial aggregation
    3. Independent rating audit matching
    4. Subject-task centered feature-rating correlations
    5. Subject-level direction consistency
    6. Subject-level Wilcoxon tests
    7. Subject-cluster bootstrap 95% CI
    8. Global BH-FDR correction across 1,728 features
    9. Task-stratified descriptive analysis
    10. Optional feature-index mapping

Restrictions:
    - CPU only
    - No GPU
    - No model training
    - No modification of original data
    - Timestamped output directory
    - No overwriting of historical results
============================================================
"""

from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

META_PATH = (
    ROOT / "pipeline_outputs"
    / "SAM40_WINDOW_METADATA.csv"
)

RATING_PATH = (
    ROOT / "audit_outputs"
    / "SAM40_RATING_AUDIT.csv"
)

FEATURE_PATHS = {
    "Time": (
        ROOT / "representation_outputs"
        / "time_domain"
        / "SAM40_TIME_FEATURES.npz"
    ),

    "Frequency": (
        ROOT / "representation_outputs"
        / "frequency_domain"
        / "SAM40_FREQ_FEATURES.npz"
    ),

    "Time-Frequency": (
        ROOT / "representation_outputs"
        / "time_frequency"
        / "SAM40_TF_RELATIVE_FEATURES.npz"
    ),
}

EXPECTED_DIMS = {
    "Time": 576,
    "Frequency": 512,
    "Time-Frequency": 640,
}

EXPECTED_WINDOWS = 5280
EXPECTED_TRIALS = 480
EXPECTED_SUBJECTS = 40
EXPECTED_RATED_TRIALS = 360

EXPECTED_WINDOWS_PER_TRIAL = 11

SEED = 20261117
BOOTSTRAP_N = 2000

OUTPUT_ROOT = (
    ROOT / "outputs"
    / "feature_stability_audit"
)

# Optional feature mapping file.
MAPPING_CANDIDATES = [
    ROOT / "SAM40_COMPLETE_FEATURE_INDEX_MAPPING.csv",

    ROOT / "representation_outputs"
    / "SAM40_COMPLETE_FEATURE_INDEX_MAPPING.csv",

    ROOT / "feature_metadata"
    / "SAM40_COMPLETE_FEATURE_INDEX_MAPPING.csv",
]

# ============================================================
# 2. BASIC UTILITIES
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def safe_float(value):
    if pd.isna(value):
        return None

    return float(value)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def bh_fdr(p_values):
    """
    Benjamini-Hochberg FDR correction.

    NaN values remain NaN.
    """

    p = np.asarray(p_values, dtype=float)

    result = np.full(
        len(p),
        np.nan,
        dtype=float
    )

    valid = np.isfinite(p)

    pv = p[valid]

    if len(pv) == 0:
        return result

    order = np.argsort(pv)

    ranked = pv[order]

    n = len(ranked)

    adjusted = (
        ranked * n
        / np.arange(1, n + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1
    )

    restored = np.empty(n)

    restored[order] = adjusted

    result[valid] = restored

    return result


def safe_correlation(x, y):
    """
    Pearson correlation with constant-vector protection.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    x = x - x.mean()
    y = y - y.mean()

    denominator = (
        np.sqrt(np.sum(x ** 2))
        * np.sqrt(np.sum(y ** 2))
    )

    if denominator <= 1e-15:
        return np.nan

    return float(
        np.sum(x * y) / denominator
    )


def column_correlation(X, y):
    """
    Pearson correlation between y and every column of X.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    xc = X - X.mean(axis=0)
    yc = y - y.mean()

    numerator = np.sum(
        xc * yc[:, None],
        axis=0
    )

    denominator = (
        np.sqrt(np.sum(xc ** 2, axis=0))
        * np.sqrt(np.sum(yc ** 2))
    )

    result = np.full(
        X.shape[1],
        np.nan,
        dtype=float
    )

    valid = denominator > 1e-15

    result[valid] = (
        numerator[valid]
        / denominator[valid]
    )

    return result


def subject_bootstrap_ci(values, rng):
    """
    Bootstrap mean correlation by resampling subjects.

    The independent resampling unit is the subject,
    not the trial or window.
    """

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    n = len(values)

    if n < 10:
        return np.nan, np.nan

    indices = rng.integers(
        0,
        n,
        size=(BOOTSTRAP_N, n)
    )

    bootstrap_means = values[indices].mean(axis=1)

    low, high = np.quantile(
        bootstrap_means,
        [0.025, 0.975]
    )

    return float(low), float(high)


# ============================================================
# 3. LOAD AND VALIDATE WINDOW METADATA
# ============================================================

def load_metadata():

    require(
        META_PATH.exists(),
        f"Missing metadata: {META_PATH}"
    )

    meta = pd.read_csv(META_PATH)

    required = [
        "window_id",
        "trial_id",
        "subject_id",
        "subject_code",
        "task",
        "trial",
        "window_index",
        "rating",
        "rating_available",
        "source_file",
    ]

    missing = [
        c for c in required
        if c not in meta.columns
    ]

    require(
        not missing,
        f"Metadata missing columns: {missing}"
    )

    require(
        len(meta) == EXPECTED_WINDOWS,
        f"Expected {EXPECTED_WINDOWS} windows, got {len(meta)}"
    )

    require(
        meta["window_id"].notna().all(),
        "Missing window_id"
    )

    require(
        meta["window_id"].is_unique,
        "Duplicate window_id in metadata"
    )

    meta["subject_id"] = pd.to_numeric(
        meta["subject_id"],
        errors="raise"
    ).astype(int)

    meta["trial"] = pd.to_numeric(
        meta["trial"],
        errors="raise"
    ).astype(int)

    meta["window_index"] = pd.to_numeric(
        meta["window_index"],
        errors="raise"
    ).astype(int)

    meta["rating"] = pd.to_numeric(
        meta["rating"],
        errors="coerce"
    )

    require(
        meta["subject_id"].nunique() == EXPECTED_SUBJECTS,
        "Unexpected number of subjects"
    )

    keys = [
        "subject_id",
        "task",
        "trial"
    ]

    grouped = meta.groupby(
        keys,
        sort=True
    )

    require(
        grouped.ngroups == EXPECTED_TRIALS,
        f"Expected 480 trials, got {grouped.ngroups}"
    )

    sizes = grouped.size()

    require(
        (sizes == EXPECTED_WINDOWS_PER_TRIAL).all(),
        "Some trials do not contain exactly 11 windows"
    )

    for key, group in grouped:

        indices = sorted(
            group["window_index"].tolist()
        )

        require(
            indices == list(range(1, 12)),
            f"Invalid window indices in trial {key}"
        )

        require(
            group["trial_id"].nunique() == 1,
            f"Multiple trial_id values in {key}"
        )

        require(
            group["source_file"].nunique() == 1,
            f"Multiple source files in {key}"
        )

        rating_values = group["rating"].dropna().unique()

        require(
            len(rating_values) <= 1,
            f"Inconsistent metadata ratings in {key}"
        )

    print(
        f"[PASS] Metadata: {len(meta)} windows, "
        f"{grouped.ngroups} trials, "
        f"{meta.subject_id.nunique()} subjects"
    )

    return meta


# ============================================================
# 4. LOAD FEATURE MATRICES AND ALIGN BY WINDOW ID
# ============================================================

def load_feature_matrices(meta):

    meta_ids = meta["window_id"].astype(str).to_numpy()

    matrices = {}

    alignment_report = {}

    for name, path in FEATURE_PATHS.items():

        print(f"\nLoading {name}...")

        require(
            path.exists(),
            f"Missing feature file: {path}"
        )

        archive = np.load(
            path,
            allow_pickle=False
        )

        require(
            "X" in archive.files,
            f"{name}: missing X"
        )

        require(
            "window_id" in archive.files,
            f"{name}: missing window_id"
        )

        X = archive["X"]

        ids = archive["window_id"].astype(str)

        expected_shape = (
            EXPECTED_WINDOWS,
            EXPECTED_DIMS[name]
        )

        require(
            X.shape == expected_shape,
            f"{name}: expected {expected_shape}, got {X.shape}"
        )

        require(
            len(set(ids.tolist())) == len(ids),
            f"{name}: duplicate window IDs"
        )

        require(
            set(ids.tolist()) == set(meta_ids.tolist()),
            f"{name}: window ID mismatch"
        )

        require(
            np.isfinite(X).all(),
            f"{name}: non-finite feature values"
        )

        # Explicit alignment, never rely on row order.
        lookup = {
            wid: i
            for i, wid in enumerate(ids)
        }

        order = np.array([
            lookup[wid]
            for wid in meta_ids
        ])

        aligned = X[order].astype(
            np.float64,
            copy=False
        )

        require(
            aligned.shape == expected_shape,
            f"{name}: alignment shape error"
        )

        matrices[name] = aligned

        alignment_report[name] = {
            "path": str(path),
            "shape": list(X.shape),
            "window_count": len(ids),
            "unique_window_ids": len(set(ids.tolist())),
            "window_id_exact_match": True,
            "finite": True,
            "explicit_reordering": True,
            "sha256": sha256_file(path),
        }

        print(
            f"[PASS] {name}: "
            f"{aligned.shape}, "
            f"window IDs exactly matched"
        )

    total_dimensions = sum(
        x.shape[1]
        for x in matrices.values()
    )

    require(
        total_dimensions == 1728,
        f"Expected 1728 features, got {total_dimensions}"
    )

    return matrices, alignment_report


# ============================================================
# 5. LOAD INDEPENDENT RATING AUDIT
# ============================================================

def load_rating_audit():

    require(
        RATING_PATH.exists(),
        f"Missing rating audit: {RATING_PATH}"
    )

    ratings = pd.read_csv(RATING_PATH)

    required = [
        "subject",
        "task",
        "trial",
        "rating",
        "mapping_confidence",
    ]

    missing = [
        c for c in required
        if c not in ratings.columns
    ]

    require(
        not missing,
        f"Rating audit missing columns: {missing}"
    )

    ratings["subject"] = pd.to_numeric(
        ratings["subject"],
        errors="raise"
    ).astype(int)

    ratings["trial"] = pd.to_numeric(
        ratings["trial"],
        errors="raise"
    ).astype(int)

    ratings["rating"] = pd.to_numeric(
        ratings["rating"],
        errors="coerce"
    )

    keys = [
        "subject",
        "task",
        "trial"
    ]

    require(
        not ratings.duplicated(keys).any(),
        "Duplicate subject-task-trial in rating audit"
    )

    valid = ratings["rating"].notna()

    require(
        int(valid.sum()) == EXPECTED_RATED_TRIALS,
        f"Expected 360 ratings, got {int(valid.sum())}"
    )

    require(
        ratings.loc[valid, "rating"].between(1, 10).all(),
        "Rating outside expected 1-10 range"
    )

    print(
        f"[PASS] Rating audit: "
        f"{valid.sum()} rated, "
        f"{(~valid).sum()} unrated"
    )

    return ratings


# ============================================================
# 6. AGGREGATE 11 WINDOWS INTO 1 TRIAL
# ============================================================

def build_trial_features(meta, matrices, ratings):

    keys = [
        "subject_id",
        "task",
        "trial"
    ]

    grouped = meta.groupby(
        keys,
        sort=True
    )

    trial_records = []

    feature_blocks = {
        name: []
        for name in matrices
    }

    for key, indices in grouped.indices.items():

        indices = np.asarray(
            indices,
            dtype=int
        )

        group = meta.iloc[indices]

        require(
            len(indices) == 11,
            f"Trial {key} does not have 11 windows"
        )

        first = group.iloc[0]

        record = {
            "subject_id": int(key[0]),
            "task": str(key[1]),
            "trial": int(key[2]),
            "trial_id": str(first["trial_id"]),
            "subject_code": str(first["subject_code"]),
            "source_file": str(first["source_file"]),
            "n_windows": len(indices),
            "rating_metadata": safe_float(
                group["rating"].iloc[0]
            ),
        }

        trial_records.append(record)

        for name, X in matrices.items():

            trial_vector = X[indices].mean(axis=0)

            require(
                np.isfinite(trial_vector).all(),
                f"Non-finite trial feature: {key}, {name}"
            )

            feature_blocks[name].append(
                trial_vector
            )

    trial_meta = pd.DataFrame(trial_records)

    require(
        len(trial_meta) == EXPECTED_TRIALS,
        "Trial aggregation did not produce 480 rows"
    )

    require(
        trial_meta["trial_id"].is_unique,
        "Duplicate trial_id after aggregation"
    )

    for name in feature_blocks:

        feature_blocks[name] = np.vstack(
            feature_blocks[name]
        )

        require(
            feature_blocks[name].shape[0] == EXPECTED_TRIALS,
            f"{name}: trial feature count mismatch"
        )

    # --------------------------------------------------------
    # Independent rating matching.
    # --------------------------------------------------------

    rating_keys = ratings.rename(
        columns={
            "subject": "subject_id",
            "rating": "rating_audit",
            "mapping_confidence": "rating_mapping_confidence",
        }
    )

    rating_keys = rating_keys[
        [
            "subject_id",
            "task",
            "trial",
            "rating_audit",
            "rating_mapping_confidence",
        ]
    ]

    trial_meta = trial_meta.merge(
        rating_keys,
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    require(
        (trial_meta["_merge"] == "both").all(),
        "Some Trial records did not match rating audit keys"
    )

    trial_meta.drop(
        columns=["_merge"],
        inplace=True
    )

    # Compare independent rating with window metadata.
    metadata_rating = pd.to_numeric(
        trial_meta["rating_metadata"],
        errors="coerce"
    ).to_numpy()

    audit_rating = pd.to_numeric(
        trial_meta["rating_audit"],
        errors="coerce"
    ).to_numpy()

    both = (
        np.isfinite(metadata_rating)
        & np.isfinite(audit_rating)
    )

    mismatch = (
        np.abs(
            metadata_rating[both]
            - audit_rating[both]
        ) > 1e-10
    )

    require(
        not mismatch.any(),
        "Rating mismatch between metadata and rating audit"
    )

    trial_meta["rating"] = audit_rating

    rated_mask = trial_meta["rating"].notna().to_numpy()

    require(
        int(rated_mask.sum()) == EXPECTED_RATED_TRIALS,
        "Expected exactly 360 rated trials"
    )

    require(
        trial_meta.loc[
            rated_mask, "subject_id"
        ].nunique() == EXPECTED_SUBJECTS,
        "Rated trials do not cover 40 subjects"
    )

    require(
        trial_meta.loc[
            rated_mask
        ].groupby(
            ["subject_id", "task"]
        ).size().eq(3).all(),
        "Expected 3 rated trials per subject-task"
    )

    rated_meta = (
        trial_meta.loc[rated_mask]
        .reset_index(drop=True)
    )

    rated_features = {
        name: X[rated_mask]
        for name, X in feature_blocks.items()
    }

    print(
        f"\n[PASS] Trial aggregation: "
        f"{len(trial_meta)} trials"
    )

    print(
        f"[PASS] Independent rating match: "
        f"{len(rated_meta)} rated trials"
    )

    return (
        trial_meta,
        feature_blocks,
        rated_meta,
        rated_features,
    )


# ============================================================
# 7. OPTIONAL FEATURE INDEX MAPPING
# ============================================================

def load_feature_mapping():

    mapping_path = None

    for path in MAPPING_CANDIDATES:
        if path.exists():
            mapping_path = path
            break

    if mapping_path is None:

        print(
            "[INFO] Feature index mapping not found locally. "
            "Generic feature indices will be retained."
        )

        return None, None

    mapping = pd.read_csv(mapping_path)

    required = [
        "representation",
        "feature_index_0based",
    ]

    if not all(
        c in mapping.columns
        for c in required
    ):
        warnings.warn(
            "Feature mapping schema incomplete; "
            "generic indices will be retained."
        )

        return None, None

    mapping["feature_index_0based"] = pd.to_numeric(
        mapping["feature_index_0based"],
        errors="raise"
    ).astype(int)

    require(
        not mapping.duplicated(
            ["representation", "feature_index_0based"]
        ).any(),
        "Duplicate feature mapping keys"
    )

    print(
        "[PASS] Feature mapping:",
        mapping_path
    )

    return mapping, mapping_path


def enrich_feature_results(df, mapping):

    if mapping is None:
        return df

    return df.merge(
        mapping,
        on=[
            "representation",
            "feature_index_0based"
        ],
        how="left",
        validate="many_to_one",
    )


# ============================================================
# 8. MAIN WITHIN-SUBJECT FEATURE ANALYSIS
# ============================================================

def analyze_representation(
    name,
    X,
    meta,
    rng
):

    subjects = sorted(
        meta["subject_id"].unique()
    )

    tasks = sorted(
        meta["task"].unique()
    )

    n_features = X.shape[1]

    raw_correlations = np.full(
        (len(subjects), n_features),
        np.nan
    )

    adjusted_correlations = np.full(
        (len(subjects), n_features),
        np.nan
    )

    subject_records = []

    # Each subject contributes 9 rated trials:
    # 3 tasks x 3 trials.
    for si, subject in enumerate(subjects):

        mask = (
            meta["subject_id"].to_numpy()
            == subject
        )

        sub = meta.loc[mask].reset_index(drop=True)

        xs = X[mask]

        ys = sub["rating"].to_numpy(
            dtype=float
        )

        require(
            len(sub) == 9,
            f"Subject {subject}: expected 9 rated trials"
        )

        # Raw within-subject correlation.
        raw_correlations[si] = column_correlation(
            xs,
            ys
        )

        # ----------------------------------------------------
        # Remove subject-task means from features and ratings.
        #
        # This isolates within-subject, within-task variation.
        # ----------------------------------------------------

        xr = xs.copy()
        yr = ys.copy()

        task_array = sub["task"].to_numpy()

        for task in tasks:

            task_mask = (
                task_array == task
            )

            require(
                task_mask.sum() == 3,
                f"Subject {subject}, task {task}: "
                "expected 3 trials"
            )

            xr[task_mask] -= (
                xs[task_mask].mean(axis=0)
            )

            yr[task_mask] -= (
                ys[task_mask].mean()
            )

        adjusted_correlations[si] = column_correlation(
            xr,
            yr
        )

        for fi in range(n_features):

            subject_records.append({
                "representation": name,
                "subject_id": subject,
                "feature_index_0based": fi,
                "raw_r": raw_correlations[si, fi],
                "task_adjusted_r": adjusted_correlations[si, fi],
            })

    # --------------------------------------------------------
    # Subject-level inference.
    # --------------------------------------------------------

    association_records = []

    for fi in range(n_features):

        raw = raw_correlations[:, fi]

        adjusted = adjusted_correlations[:, fi]

        valid = np.isfinite(adjusted)

        values = adjusted[valid]

        n = len(values)

        if n >= 10:

            if np.any(np.abs(values) > 1e-12):

                test = wilcoxon(
                    values,
                    alternative="two-sided",
                    method="auto"
                )

                p = float(test.pvalue)

            else:
                p = 1.0

            ci_low, ci_high = subject_bootstrap_ci(
                values,
                rng
            )

        else:

            p = np.nan
            ci_low = np.nan
            ci_high = np.nan

        association_records.append({

            "representation": name,

            "feature_index_0based": fi,

            "n_subjects": n,

            "mean_raw_r": (
                float(np.nanmean(raw))
                if np.isfinite(raw).any()
                else np.nan
            ),

            "median_raw_r": (
                float(np.nanmedian(raw))
                if np.isfinite(raw).any()
                else np.nan
            ),

            "mean_task_adjusted_r": (
                float(np.mean(values))
                if n > 0
                else np.nan
            ),

            "median_task_adjusted_r": (
                float(np.median(values))
                if n > 0
                else np.nan
            ),

            "positive_subject_fraction": (
                float(np.mean(values > 0))
                if n > 0
                else np.nan
            ),

            "negative_subject_fraction": (
                float(np.mean(values < 0))
                if n > 0
                else np.nan
            ),

            "bootstrap_95ci_low": ci_low,

            "bootstrap_95ci_high": ci_high,

            "wilcoxon_p": p,

        })

    associations = pd.DataFrame(
        association_records
    )

    # FDR within each representation.
    associations["representation_fdr_q"] = bh_fdr(
        associations["wilcoxon_p"].to_numpy()
    )

    # --------------------------------------------------------
    # Task-stratified descriptive results.
    #
    # Three trials per subject are insufficient for reliable
    # subject-specific inferential testing within a task.
    # Therefore these are descriptive pooled correlations.
    # --------------------------------------------------------

    task_records = []

    for task in tasks:

        mask = (
            meta["task"].to_numpy()
            == task
        )

        mt = meta.loc[mask].reset_index(drop=True)

        xt = X[mask].copy()

        yt = mt["rating"].to_numpy(
            dtype=float,
            copy=True
        )

        # Center within subject.
        for subject in subjects:

            sm = (
                mt["subject_id"].to_numpy()
                == subject
            )

            require(
                sm.sum() == 3,
                f"Task-stratified: invalid trial count "
                f"for subject {subject}, task {task}"
            )

            xt[sm] -= xt[sm].mean(axis=0)

            yt[sm] -= yt[sm].mean()

        pooled_r = column_correlation(
            xt,
            yt
        )

        for fi, value in enumerate(pooled_r):

            task_records.append({

                "representation": name,

                "task": task,

                "feature_index_0based": fi,

                "subject_centered_pooled_r": value,

                "n_trials": int(mask.sum()),

                "n_subjects": len(subjects),

                "inferential_status": "DESCRIPTIVE_ONLY",

            })

    print(
        f"[PASS] {name}: "
        f"{n_features} features analyzed"
    )

    return (
        associations,
        pd.DataFrame(subject_records),
        pd.DataFrame(task_records),
    )


# ============================================================
# 9. FEATURE FAMILY SUMMARY
# ============================================================

def build_representation_summary(associations):

    records = []

    for name, group in associations.groupby(
        "representation"
    ):

        valid = group[
            "mean_task_adjusted_r"
        ].dropna()

        records.append({

            "representation": name,

            "feature_count": len(group),

            "valid_feature_count": len(valid),

            "mean_absolute_effect": (
                float(valid.abs().mean())
                if len(valid)
                else np.nan
            ),

            "median_absolute_effect": (
                float(valid.abs().median())
                if len(valid)
                else np.nan
            ),

            "features_global_fdr_lt_005": int(
                (group["global_fdr_q"] < 0.05).sum()
            ),

            "features_global_fdr_lt_010": int(
                (group["global_fdr_q"] < 0.10).sum()
            ),

            "features_direction_consistency_ge_075": int(
                (
                    group["positive_subject_fraction"].ge(0.75)
                    | group["negative_subject_fraction"].ge(0.75)
                ).sum()
            ),

        })

    return pd.DataFrame(records)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    start = time.time()

    print("=" * 72)
    print("SAM40 FEATURE STABILITY AUDIT")
    print("=" * 72)

    print("Root:", ROOT)
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("SciPy:", scipy.__version__)
    print("GPU: NOT USED")
    print("Model training: NOT USED")
    print("Source modification: PROHIBITED")
    print()

    # --------------------------------------------------------
    # A. Load and validate source data.
    # --------------------------------------------------------

    meta = load_metadata()

    ratings = load_rating_audit()

    matrices, alignment_report = load_feature_matrices(
        meta
    )

    (
        all_trial_meta,
        all_trial_features,
        rated_meta,
        rated_features,
    ) = build_trial_features(
        meta,
        matrices,
        ratings
    )

    # --------------------------------------------------------
    # B. Output directory.
    # --------------------------------------------------------

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = OUTPUT_ROOT / timestamp

    suffix = 1

    while output_dir.exists():

        output_dir = OUTPUT_ROOT / (
            f"{timestamp}_{suffix}"
        )

        suffix += 1

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\nOutput:", output_dir)

    # --------------------------------------------------------
    # C. Load optional feature mapping.
    # --------------------------------------------------------

    mapping, mapping_path = load_feature_mapping()

    # --------------------------------------------------------
    # D. Save all 480 Trial-level feature vectors.
    # --------------------------------------------------------

    trial_output = all_trial_meta.copy()

    for name, X in all_trial_features.items():

        prefix = name.replace("-", "_")

        for fi in range(X.shape[1]):

            trial_output[
                f"{prefix}_f{fi:04d}"
            ] = X[:, fi]

    trial_output.to_csv(
        output_dir / "SAM40_TRIAL_LEVEL_FEATURES.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "[PASS] Saved 480 Trial-level feature vectors"
    )

    # --------------------------------------------------------
    # E. Analyze 1,728 features.
    # --------------------------------------------------------

    rng = np.random.default_rng(SEED)

    association_frames = []
    subject_frames = []
    task_frames = []

    for name in [
        "Time",
        "Frequency",
        "Time-Frequency"
    ]:

        print("\n" + "-" * 65)

        print(
            f"ANALYZING REPRESENTATION: {name}"
        )

        print(
            "Matrix:",
            rated_features[name].shape
        )

        assoc, subj, task = analyze_representation(
            name,
            rated_features[name],
            rated_meta,
            rng
        )

        association_frames.append(assoc)
        subject_frames.append(subj)
        task_frames.append(task)

    associations = pd.concat(
        association_frames,
        ignore_index=True
    )

    subjects = pd.concat(
        subject_frames,
        ignore_index=True
    )

    tasks = pd.concat(
        task_frames,
        ignore_index=True
    )

    # --------------------------------------------------------
    # F. Global multiple testing correction.
    # --------------------------------------------------------

    require(
        len(associations) == 1728,
        f"Expected 1728 feature tests, got {len(associations)}"
    )

    associations["global_fdr_q"] = bh_fdr(
        associations["wilcoxon_p"].to_numpy()
    )

    # Add optional semantic feature mapping.
    associations = enrich_feature_results(
        associations,
        mapping
    )

    subjects = enrich_feature_results(
        subjects,
        mapping
    )

    tasks = enrich_feature_results(
        tasks,
        mapping
    )

    # --------------------------------------------------------
    # G. Save statistical outputs.
    # --------------------------------------------------------

    associations.to_csv(
        output_dir
        / "SAM40_FEATURE_RATING_ASSOCIATIONS.csv",
        index=False,
        encoding="utf-8-sig"
    )

    subjects.to_csv(
        output_dir
        / "SAM40_SUBJECT_DIRECTION_STABILITY.csv",
        index=False,
        encoding="utf-8-sig"
    )

    tasks.to_csv(
        output_dir
        / "SAM40_TASK_STRATIFIED_RESULTS.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = build_representation_summary(
        associations
    )

    summary.to_csv(
        output_dir
        / "SAM40_REPRESENTATION_SUMMARY.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # H. Audit report.
    # --------------------------------------------------------

    global_significant = int(
        (associations["global_fdr_q"] < 0.05).sum()
    )

    global_q10 = int(
        (associations["global_fdr_q"] < 0.10).sum()
    )

    direction_stable = int(
        (
            associations["positive_subject_fraction"].ge(0.75)
            | associations["negative_subject_fraction"].ge(0.75)
        ).sum()
    )

    best = associations.sort_values(
        "wilcoxon_p",
        na_position="last"
    ).head(10)

    elapsed = time.time() - start

    audit = {

        "status": "COMPLETED",

        "timestamp": datetime.now().isoformat(),

        "seed": SEED,

        "bootstrap_replicates": BOOTSTRAP_N,

        "gpu_used": False,

        "model_training": False,

        "source_files_modified": False,

        "window_count": len(meta),

        "trial_count": len(all_trial_meta),

        "rated_trial_count": len(rated_meta),

        "unrated_trial_count": (
            len(all_trial_meta) - len(rated_meta)
        ),

        "subject_count": int(
            rated_meta["subject_id"].nunique()
        ),

        "feature_count": len(associations),

        "feature_alignment": alignment_report,

        "feature_mapping": (
            str(mapping_path)
            if mapping_path is not None
            else None
        ),

        "global_fdr_lt_005": global_significant,

        "global_fdr_lt_010": global_q10,

        "direction_consistency_ge_075": direction_stable,

        "elapsed_seconds": elapsed,

        "output_directory": str(output_dir),

    }

    with open(
        output_dir / "SAM40_FEATURE_AUDIT_REPORT.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # I. Human-readable report.
    # --------------------------------------------------------

    lines = [

        "# SAM40 Feature Stability Audit",

        "",

        "## 1. Execution",

        f"- Timestamp: {audit['timestamp']}",

        f"- Python: {sys.version.split()[0]}",

        f"- NumPy: {np.__version__}",

        f"- Pandas: {pd.__version__}",

        f"- SciPy: {scipy.__version__}",

        "- GPU: NOT USED",

        "- Model training: NOT USED",

        "- Original source files modified: NO",

        "",

        "## 2. Dataset",

        f"- Window count: {len(meta)}",

        f"- Trial count: {len(all_trial_meta)}",

        f"- Rated trials: {len(rated_meta)}",

        f"- Unrated trials: {len(all_trial_meta) - len(rated_meta)}",

        f"- Subjects: {rated_meta.subject_id.nunique()}",

        "- Window aggregation: arithmetic mean of 11 windows",

        "- Feature alignment: exact window_id matching",

        "",

        "## 3. Feature dimensions",

        "| Representation | Dimensions |",

        "|---|---:|",

        "| Time | 576 |",

        "| Frequency | 512 |",

        "| Time-Frequency | 640 |",

        "| Total | 1728 |",

        "",

        "## 4. Statistical design",

        "- Unit of analysis: subject-level repeated trials",

        "- Raw association: within-subject Pearson correlation",

        "- Primary association: within-subject and within-task centered correlation",

        "- Subject-level inference: Wilcoxon signed-rank test",

        "- Confidence interval: subject-cluster bootstrap 95% CI",

        "- Multiple testing: global BH-FDR across 1,728 features",

        "- Task-stratified results: descriptive only",

        "",

        "## 5. Results",

        f"- Global FDR q < 0.05: {global_significant}/1728",

        f"- Global FDR q < 0.10: {global_q10}/1728",

        f"- Features with >=75% subject directional consistency: {direction_stable}/1728",

        "",

        "## 6. Representation summary",

        summary.to_string(index=False),

        "",

        "## 7. Top 10 unadjusted feature associations",

        best.to_string(index=False),

        "",

        "## 8. Interpretation restrictions",

        "- Exploratory analysis only.",

        "- No causal claims.",

        "- No claim of validated biomarkers.",

        "- Task-stratified results are descriptive.",

        "- Feature correlations are not independent.",

        "- A stable direction does not establish predictive generalization.",

        "- External or nested subject-held-out validation is still required.",

        "",

        "## 9. Decision",

        "The results are candidate feature associations only.",

        "Features must not be selected and evaluated on the same held-out subjects.",

        "No new model training was performed.",

        "",

        "## 10. Output inventory",

        "- SAM40_TRIAL_LEVEL_FEATURES.csv",

        "- SAM40_FEATURE_RATING_ASSOCIATIONS.csv",

        "- SAM40_SUBJECT_DIRECTION_STABILITY.csv",

        "- SAM40_TASK_STRATIFIED_RESULTS.csv",

        "- SAM40_REPRESENTATION_SUMMARY.csv",

        "- SAM40_FEATURE_AUDIT_REPORT.json",

        "- SAM40_FEATURE_AUDIT_REPORT.md",

        "",

        f"- Runtime: {elapsed:.2f} seconds",

    ]

    report_path = (
        output_dir
        / "SAM40_FEATURE_AUDIT_REPORT.md"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # J. Final console summary.
    # --------------------------------------------------------

    print("\n" + "=" * 72)

    print("SAM40 FEATURE STABILITY AUDIT COMPLETE")

    print("=" * 72)

    print("Window count:", len(meta))

    print("Trial count:", len(all_trial_meta))

    print("Rated trials:", len(rated_meta))

    print(
        "Subjects:",
        rated_meta.subject_id.nunique()
    )

    print("Feature count:", len(associations))

    print(
        "Global FDR q < 0.05:",
        global_significant
    )

    print(
        "Global FDR q < 0.10:",
        global_q10
    )

    print(
        "Direction consistency >= 75%:",
        direction_stable
    )

    print("Elapsed seconds:", round(elapsed, 2))

    print("Output:", output_dir)

    print("GPU used: False")

    print("Training performed: False")

    print("Source data modified: False")

    print("=" * 72)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\n" + "=" * 72)
        print("AUDIT FAILED")
        print("=" * 72)

        print(type(exc).__name__, str(exc))

        raise
