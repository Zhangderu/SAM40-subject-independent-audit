#!/usr/bin/env python3
"""
SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1
Frozen-split nested pairwise training runner.

Place beside day10_pairwise_dryrun.py in:
  supplementary_experiments/trial_nested_validation/

Commands:
  python train_pairwise_protocol_comparison.py --mode preflight
  python train_pairwise_protocol_comparison.py --mode smoke
  python train_pairwise_protocol_comparison.py --mode full

Smoke and full share TRAINING_V1. Completed smoke configurations are reused
by full mode; completed checkpoints are skipped after interruption.
Frozen split files are read-only and SHA-256 checked before and after training.
"""

from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import hashlib
import importlib.util
import json
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ENGINE_PATH = BASE / "day10_pairwise_dryrun.py"
PROJECT_DIR = BASE / "PAIRWISE_PROTOCOL_COMPARISON_V1"
FROZEN_DIR = PROJECT_DIR / "FROZEN_PROTOCOLS"
FREEZE_MANIFEST = FROZEN_DIR / "SPLIT_FREEZE_MANIFEST.json"
OUT = PROJECT_DIR / "TRAINING_V1"

KEYS = ["protocol", "repeat_seed", "outer_fold"]
PROTOCOLS = ["random_pair", "subject_task_grouped", "loso"]
REPRESENTATIONS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
EEG_MODEL = "EEG_pairwise"
BASELINE_MODEL = "Task_trial_order_baseline"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_engine():
    require(ENGINE_PATH.exists(), f"Missing validated engine: {ENGINE_PATH}")
    spec = importlib.util.spec_from_file_location("sam40_pairwise_engine", ENGINE_PATH)
    require(spec is not None and spec.loader is not None,
            "Cannot import day10_pairwise_dryrun.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_frozen_files():
    required = [
        FREEZE_MANIFEST,
        FROZEN_DIR / "OUTER_SPLIT_ASSIGNMENTS.csv",
        FROZEN_DIR / "INNER_SPLIT_ASSIGNMENTS.csv",
        FROZEN_DIR / "OUTER_SPLIT_AUDIT.csv",
        FROZEN_DIR / "INNER_SPLIT_AUDIT.csv",
        FROZEN_DIR / "SPLIT_VALIDATION_REPORT.md",
    ]
    for path in required:
        require(path.exists(), f"Missing frozen input: {path}")

    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    require(manifest.get("experiment") == "SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1",
            "Wrong experiment in freeze manifest")
    require(manifest.get("status") == "FROZEN", "Split manifest is not FROZEN")
    require(manifest.get("n_pairs") == 295, "Expected 295 usable pairs")
    require(manifest.get("n_subjects") == 40, "Expected 40 subjects")
    require(manifest.get("outer_split_count") == 90, "Expected 90 outer splits")
    require(manifest.get("inner_split_count") == 450, "Expected 450 inner splits")
    require(manifest.get("n_outer_assignment_rows") == 26550,
            "Unexpected outer assignment row count")
    require(manifest.get("n_inner_assignment_rows") == 116525,
            "Unexpected inner assignment row count")

    for filename, expected_hash in manifest.get("output_sha256", {}).items():
        path = FROZEN_DIR / filename
        require(path.exists(), f"Frozen artifact missing: {filename}")
        actual_hash = sha256(path)
        require(actual_hash == expected_hash,
                f"SHA-256 mismatch for frozen artifact {filename}")

    source_path = ROOT / manifest["source"]
    require(source_path.exists(), f"Frozen source prediction file missing: {source_path}")
    require(sha256(source_path) == manifest["source_sha256"],
            "Frozen source prediction SHA-256 mismatch")
    return manifest, sha256(FREEZE_MANIFEST)


def load_data(engine):
    meta = engine.load_metadata()
    ratings = engine.load_ratings()

    placeholder = {
        (int(r.subject), str(r.task), int(r.trial)): np.zeros(1)
        for r in ratings.itertuples()
    }
    all_candidates, pair_frame, _, y_reference, _ = engine.build_pairs(
        ratings, placeholder
    )
    require(len(all_candidates) == 360, "Expected 360 candidate pairs")
    require(len(pair_frame) == 295, "Expected 295 usable pairs")
    require(int((pair_frame["label"] == 1).sum()) == 151,
            "Expected 151 positive pairs")
    require(int((pair_frame["label"] == 0).sum()) == 144,
            "Expected 144 negative pairs")

    pair_frame = pair_frame.reset_index(drop=True).copy()
    pair_frame["pair_id"] = pair_frame["pair_id"].astype(str)
    pair_pos = {pid: i for i, pid in enumerate(pair_frame["pair_id"])}
    y = pair_frame["label"].to_numpy(dtype=int)
    subjects = pair_frame["subject_id"].to_numpy(dtype=int)

    outer = pd.read_csv(FROZEN_DIR / "OUTER_SPLIT_ASSIGNMENTS.csv")
    inner = pd.read_csv(FROZEN_DIR / "INNER_SPLIT_ASSIGNMENTS.csv")
    outer_audit = pd.read_csv(FROZEN_DIR / "OUTER_SPLIT_AUDIT.csv")
    inner_audit = pd.read_csv(FROZEN_DIR / "INNER_SPLIT_AUDIT.csv")

    require(set(outer["protocol"].unique()) == set(PROTOCOLS),
            "Unexpected protocol names in outer assignments")
    require(set(inner["protocol"].unique()) == set(PROTOCOLS),
            "Unexpected protocol names in inner assignments")
    require(set(outer["role"].unique()) == {"train", "test"},
            f"Unexpected outer roles: {sorted(outer['role'].unique())}")
    require(set(inner["role"].unique()) == {"train", "validation"},
            f"Unexpected inner roles: {sorted(inner['role'].unique())}")

    expected_pair_ids = set(pair_frame["pair_id"])
    require(set(outer["pair_id"].astype(str)) == expected_pair_ids,
            "Outer assignment pair IDs differ from current Rating-derived pairs")
    require(set(inner["pair_id"].astype(str)).issubset(expected_pair_ids),
            "Inner assignments contain unknown pair IDs")

    label_map = dict(zip(pair_frame["pair_id"], y))
    for row in outer[["pair_id", "label"]].drop_duplicates().itertuples(index=False):
        require(label_map[str(row.pair_id)] == int(row.label),
                f"Frozen outer label mismatch: {row.pair_id}")
    for row in inner[["pair_id", "label"]].drop_duplicates().itertuples(index=False):
        require(label_map[str(row.pair_id)] == int(row.label),
                f"Frozen inner label mismatch: {row.pair_id}")

    feature_matrices = {}
    for rep in REPRESENTATIONS:
        print(f"Loading frozen feature store: {rep}", flush=True)
        feature_map = engine.load_trial_features(meta, rep)
        _, rep_pairs, X, rep_y, _ = engine.build_pairs(ratings, feature_map)
        require(rep_pairs["pair_id"].astype(str).tolist()
                == pair_frame["pair_id"].tolist(),
                f"{rep}: pair identity/order mismatch")
        require(np.array_equal(np.asarray(rep_y, dtype=int), y_reference),
                f"{rep}: pair labels mismatch")
        require(np.isfinite(X).all(), f"{rep}: non-finite pair features")
        feature_matrices[rep] = np.asarray(X, dtype=np.float64)
        print(f"  PASS {rep}: {feature_matrices[rep].shape}", flush=True)

    return {
        "pair_frame": pair_frame,
        "pair_pos": pair_pos,
        "y": y,
        "subjects": subjects,
        "features": feature_matrices,
        "outer": outer,
        "inner": inner,
        "outer_audit": outer_audit,
        "inner_audit": inner_audit,
    }


def get_indices(ids, pair_pos, label):
    ids = [str(x) for x in ids]
    require(len(ids) == len(set(ids)), f"Duplicate pair IDs in {label}")
    missing = set(ids) - set(pair_pos)
    require(not missing, f"Unknown pair IDs in {label}: {list(missing)[:5]}")
    return np.asarray([pair_pos[x] for x in ids], dtype=int)


def audit_row(df, key, extra=None):
    mask = pd.Series(True, index=df.index)
    for col, value in zip(KEYS, key):
        mask &= df[col].astype(str) == str(value)
    if extra:
        for col, value in extra.items():
            mask &= df[col].astype(str) == str(value)
    rows = df.loc[mask]
    require(len(rows) == 1, f"Expected one audit row for {key} {extra}, got {len(rows)}")
    return rows.iloc[0]


def validate_all_splits(data):
    outer = data["outer"]
    inner = data["inner"]
    oa = data["outer_audit"]
    ia = data["inner_audit"]

    require(len(outer) == 26550, "Outer assignment row count mismatch")
    require(len(inner) == 116525, "Inner assignment row count mismatch")
    require(len(oa) == 90, "Outer audit must contain 90 rows")
    require(len(ia) == 450, "Inner audit must contain 450 rows")

    outer_groups = list(outer.groupby(KEYS, sort=True))
    require(len(outer_groups) == 90, f"Expected 90 outer groups, got {len(outer_groups)}")

    counts = {p: 0 for p in PROTOCOLS}
    validated_inner = 0

    for key, og in outer_groups:
        protocol, seed, outer_fold = key
        counts[protocol] += 1

        require(len(og) == 295, f"{key}: expected 295 outer rows, got {len(og)}")
        require(og["pair_id"].astype(str).is_unique,
                f"{key}: duplicate outer pair assignment")

        train_ids = set(og.loc[og["role"] == "train", "pair_id"].astype(str))
        test_ids = set(og.loc[og["role"] == "test", "pair_id"].astype(str))
        require(train_ids and test_ids, f"{key}: empty train/test partition")
        require(not (train_ids & test_ids), f"{key}: outer pair leakage")
        require(train_ids | test_ids == set(data["pair_pos"]),
                f"{key}: outer split does not cover all 295 pairs")

        inner_group = inner[
            (inner["protocol"].astype(str) == str(protocol))
            & (inner["repeat_seed"].astype(str) == str(seed))
            & (inner["outer_fold"].astype(str) == str(outer_fold))
        ].copy()

        require(not inner_group.empty, f"{key}: missing inner assignments")
        require(inner_group["inner_fold"].nunique() == 5,
                f"{key}: expected 5 inner folds")
        require(set(inner_group["pair_id"].astype(str)) == train_ids,
                f"{key}: inner assignments include outer-test pairs or omit train pairs")

        train_appearances = {}
        validation_appearances = {}

        for fold, fg in inner_group.groupby("inner_fold", sort=True):
            ids = fg["pair_id"].astype(str)
            require(ids.is_unique, f"{key} inner {fold}: duplicate pair rows")
            require(set(ids) == train_ids,
                    f"{key} inner {fold}: does not cover outer-training pairs once")

            tr_ids = set(fg.loc[fg["role"] == "train", "pair_id"].astype(str))
            va_ids = set(fg.loc[fg["role"] == "validation", "pair_id"].astype(str))
            require(tr_ids and va_ids, f"{key} inner {fold}: empty train/validation")
            require(not (tr_ids & va_ids), f"{key} inner {fold}: pair overlap")
            require(tr_ids | va_ids == train_ids,
                    f"{key} inner {fold}: train/validation union mismatch")

            tr_idx = get_indices(tr_ids, data["pair_pos"], "inner train")
            va_idx = get_indices(va_ids, data["pair_pos"], "inner validation")
            require(len(np.unique(data["y"][tr_idx])) == 2,
                    f"{key} inner {fold}: training partition lacks a class")
            require(len(np.unique(data["y"][va_idx])) == 2,
                    f"{key} inner {fold}: validation partition lacks a class")

            for pid in tr_ids:
                train_appearances[pid] = train_appearances.get(pid, 0) + 1
            for pid in va_ids:
                validation_appearances[pid] = validation_appearances.get(pid, 0) + 1

            ia_row = audit_row(
                ia, key, {"inner_fold": fold}
            )
            require(int(ia_row["train_pairs"]) == len(tr_ids),
                    f"{key} inner {fold}: train_pairs audit mismatch")
            require(int(ia_row["validation_pairs"]) == len(va_ids),
                    f"{key} inner {fold}: validation_pairs audit mismatch")
            require(int(ia_row["shared_pair_ids"]) == 0,
                    f"{key} inner {fold}: frozen audit reports pair overlap")
            seed_values = fg["inner_seed"].dropna().unique()
            require(len(seed_values) == 1,
                    f"{key} inner {fold}: inconsistent inner_seed")
            validated_inner += 1

        require(set(train_appearances) == train_ids,
                f"{key}: inner train appearances do not cover outer train")
        require(set(validation_appearances) == train_ids,
                f"{key}: inner validation appearances do not cover outer train")
        require(set(train_appearances.values()) == {4},
                f"{key}: each outer-training pair must train in four inner folds")
        require(set(validation_appearances.values()) == {1},
                f"{key}: each outer-training pair must validate once")

        oa_row = audit_row(oa, key)
        require(int(oa_row["train_pairs"]) == len(train_ids),
                f"{key}: outer train_pairs audit mismatch")
        require(int(oa_row["test_pairs"]) == len(test_ids),
                f"{key}: outer test_pairs audit mismatch")
        require(int(oa_row["shared_pair_ids"]) == 0,
                f"{key}: frozen outer audit reports pair overlap")
        if protocol == "loso":
            require(int(oa_row["test_subjects"]) == 1,
                    f"{key}: LOSO test partition must contain one subject")
            require(int(oa_row["shared_subjects"]) == 0,
                    f"{key}: LOSO has subject overlap")
        elif protocol == "subject_task_grouped":
            require(int(oa_row["shared_subject_task_groups"]) == 0,
                    f"{key}: grouped protocol has subject-task overlap")

    require(counts == {
        "random_pair": 25,
        "subject_task_grouped": 25,
        "loso": 40,
    }, f"Unexpected outer protocol counts: {counts}")
    require(validated_inner == 450,
            f"Expected 450 validated inner folds, got {validated_inner}")

    print("SPLIT PREFLIGHT PASS", flush=True)
    print("  Outer splits:", len(outer_groups), counts, flush=True)
    print("  Inner folds:", validated_inner, flush=True)
    print("  Pair-level outer leakage: 0", flush=True)
    print("  Inner OOF coverage: every training pair validated exactly once", flush=True)


def subject_macro_accuracy(y_true, y_pred, subject_ids):
    values = []
    for sid in sorted(np.unique(subject_ids)):
        mask = subject_ids == sid
        values.append(float(accuracy_score(y_true[mask], y_pred[mask])))
    require(bool(values), "Cannot calculate subject-macro accuracy on empty data")
    return float(np.mean(values))


def make_metric(model_name, y_true, y_pred, subject_ids, scores=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    subject_ids = np.asarray(subject_ids, dtype=int)
    both = len(np.unique(y_true)) == 2
    return {
        "model": model_name,
        "n_test_pairs": int(len(y_true)),
        "n_test_subjects": int(len(np.unique(subject_ids))),
        "pair_accuracy": float(accuracy_score(y_true, y_pred)),
        "subject_macro_accuracy": subject_macro_accuracy(
            y_true, y_pred, subject_ids
        ),
        "pair_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "pair_auroc": (
            float(roc_auc_score(y_true, scores))
            if scores is not None and both else np.nan
        ),
        "test_has_both_classes": bool(both),
    }


def config_dir(protocol, seed, fold, rep, setting):
    return (OUT / "configs" / protocol / f"seed_{int(seed)}"
            / str(fold) / f"{rep}_{setting}")


def baseline_dir(protocol, seed, fold):
    return OUT / "baseline" / protocol / f"seed_{int(seed)}" / str(fold)


def valid_config(folder: Path, n_test: int):
    try:
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        inner = pd.read_csv(folder / "inner_cv.csv")
        metrics = pd.read_csv(folder / "outer_metrics.csv")
        preds = pd.read_csv(folder / "outer_predictions.csv")
        return (
            status.get("status") == "COMPLETE"
            and audit.get("status") == "PASS"
            and len(inner) == 24
            and len(metrics) == 1
            and len(preds) == n_test
            and preds["pair_id"].is_unique
            and set(preds["model"].unique()) == {EEG_MODEL}
        )
    except Exception:
        return False


def valid_baseline(folder: Path, n_test: int):
    try:
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(folder / "outer_metrics.csv")
        preds = pd.read_csv(folder / "outer_predictions.csv")
        return (
            status.get("status") == "COMPLETE"
            and audit.get("status") == "PASS"
            and len(metrics) == 1
            and len(preds) == n_test
            and preds["pair_id"].is_unique
            and set(preds["model"].unique()) == {BASELINE_MODEL}
        )
    except Exception:
        return False


def run_baseline(key, train_idx, test_idx, data):
    protocol, seed, fold = key
    folder = baseline_dir(protocol, seed, fold)
    n_test = len(test_idx)
    if valid_baseline(folder, n_test):
        print(f"  BASELINE SKIP {protocol}/{seed}/{fold}", flush=True)
        return

    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "status.json", {
        "status": "RUNNING", "started_at": datetime.now().isoformat(timespec="seconds")
    })
    try:
        frame = data["pair_frame"]
        train_rows = frame.iloc[train_idx]
        test_rows = frame.iloc[test_idx]
        train_dicts = [
            {"task": str(r.task), "pair_type": str(r.pair_type)}
            for r in train_rows.itertuples()
        ]
        test_dicts = [
            {"task": str(r.task), "pair_type": str(r.pair_type)}
            for r in test_rows.itertuples()
        ]
        dv = DictVectorizer(sparse=True)
        B_train = dv.fit_transform(train_dicts)
        B_test = dv.transform(test_dicts)
        model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        model.fit(B_train, data["y"][train_idx])
        pred = model.predict(B_test).astype(int)

        metric = make_metric(
            BASELINE_MODEL, data["y"][test_idx], pred,
            data["subjects"][test_idx]
        )
        metric.update({
            "protocol": protocol, "repeat_seed": int(seed), "outer_fold": str(fold)
        })

        pred_rows = []
        for j, row in enumerate(test_rows.itertuples(index=False)):
            pred_rows.append({
                "protocol": protocol, "repeat_seed": int(seed),
                "outer_fold": str(fold), "pair_id": str(row.pair_id),
                "subject_id": int(row.subject_id), "task": str(row.task),
                "trial_a": int(row.trial_a), "trial_b": int(row.trial_b),
                "pair_type": str(row.pair_type),
                "true_label": int(data["y"][test_idx[j]]),
                "model": BASELINE_MODEL, "predicted_label": int(pred[j]),
            })

        atomic_csv(folder / "outer_metrics.csv", pd.DataFrame([metric]))
        atomic_csv(folder / "outer_predictions.csv", pd.DataFrame(pred_rows))
        atomic_json(folder / "audit.json", {
            "status": "PASS", "protocol": protocol,
            "repeat_seed": int(seed), "outer_fold": str(fold),
            "train_pairs": int(len(train_idx)), "test_pairs": int(n_test),
            "features": ["task", "pair_type"], "uses_eeg": False,
        })
        atomic_json(folder / "status.json", {
            "status": "COMPLETE",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        require(valid_baseline(folder, n_test), "Baseline post-write validation failed")
        print(
            f"  BASELINE PASS {protocol}/{seed}/{fold}: "
            f"acc={metric['pair_accuracy']:.4f}",
            flush=True,
        )
    except Exception as exc:
        atomic_json(folder / "status.json", {"status": "FAILED", "error": repr(exc)})
        atomic_json(folder / "failure.json", {
            "error": repr(exc), "traceback": traceback.format_exc()
        })
        raise


def run_config(key, rep, setting, train_idx, test_idx, folds, data, engine):
    protocol, seed, fold = key
    folder = config_dir(protocol, seed, fold, rep, setting)
    n_test = len(test_idx)
    if valid_config(folder, n_test):
        print(f"  CONFIG SKIP {protocol}/{seed}/{fold}/{rep}/{setting}", flush=True)
        return

    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "status.json", {
        "status": "RUNNING", "started_at": datetime.now().isoformat(timespec="seconds")
    })

    try:
        X = data["features"][rep]
        y = data["y"]
        subjects = data["subjects"]
        pair_frame = data["pair_frame"]
        train_ids = pair_frame.iloc[train_idx]["pair_id"].astype(str).tolist()
        inner_rows = []
        candidate_scores = {}

        for C in engine.C_VALUES:
            oof = {}
            for inner_fold, fg in folds:
                tr_ids = fg.loc[fg["role"] == "train", "pair_id"].astype(str).tolist()
                va_ids = fg.loc[fg["role"] == "validation", "pair_id"].astype(str).tolist()
                tr_idx = get_indices(tr_ids, data["pair_pos"], "inner train")
                va_idx = get_indices(va_ids, data["pair_pos"], "inner validation")

                model = engine.make_pipeline(setting, float(C))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(X[tr_idx], y[tr_idx])
                    pred = model.predict(X[va_idx]).astype(int)
                n_warn = sum(
                    issubclass(w.category, ConvergenceWarning) for w in caught
                )
                for pid, value in zip(va_ids, pred):
                    require(pid not in oof, f"Duplicate OOF prediction: {pid}")
                    oof[pid] = int(value)

                inner_rows.append({
                    "protocol": protocol, "repeat_seed": int(seed),
                    "outer_fold": str(fold), "representation": rep,
                    "setting": setting, "C": float(C),
                    "inner_fold": int(inner_fold),
                    "train_pairs": int(len(tr_idx)),
                    "validation_pairs": int(len(va_idx)),
                    "train_subjects": int(len(np.unique(subjects[tr_idx]))),
                    "validation_subjects": int(len(np.unique(subjects[va_idx]))),
                    "convergence_warnings": int(n_warn),
                    "pair_overlap": 0, "outer_test_in_inner": False,
                })

            require(set(oof) == set(train_ids),
                    f"C={C}: OOF predictions do not cover outer train pairs")
            ordered_oof = np.asarray([oof[pid] for pid in train_ids], dtype=int)
            oof_idx = get_indices(train_ids, data["pair_pos"], "OOF summary")
            score = subject_macro_accuracy(y[oof_idx], ordered_oof, subjects[oof_idx])
            candidate_scores[float(C)] = score
            inner_rows.append({
                "protocol": protocol, "repeat_seed": int(seed),
                "outer_fold": str(fold), "representation": rep,
                "setting": setting, "C": float(C), "inner_fold": "OOF_SUMMARY",
                "train_pairs": int(len(train_ids)),
                "validation_pairs": int(len(ordered_oof)),
                "train_subjects": int(len(np.unique(subjects[oof_idx]))),
                "validation_subjects": int(len(np.unique(subjects[oof_idx]))),
                "subject_macro_oof_accuracy": float(score),
                "convergence_warnings": "",
                "pair_overlap": 0, "outer_test_in_inner": False,
            })

        selected_C = sorted(candidate_scores, key=lambda c: (-candidate_scores[c], c))[0]
        final_model = engine.make_pipeline(setting, float(selected_C))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            final_model.fit(X[train_idx], y[train_idx])
            pred = final_model.predict(X[test_idx]).astype(int)
            decision = final_model.decision_function(X[test_idx])
        outer_warnings = sum(
            issubclass(w.category, ConvergenceWarning) for w in caught
        )

        metric = make_metric(
            EEG_MODEL, y[test_idx], pred, subjects[test_idx], decision
        )
        metric.update({
            "protocol": protocol, "repeat_seed": int(seed),
            "outer_fold": str(fold), "representation": rep,
            "setting": setting, "selected_C": float(selected_C),
            "inner_selection_score": float(candidate_scores[selected_C]),
        })

        test_rows = pair_frame.iloc[test_idx]
        pred_rows = []
        for j, row in enumerate(test_rows.itertuples(index=False)):
            pred_rows.append({
                "protocol": protocol, "repeat_seed": int(seed),
                "outer_fold": str(fold), "representation": rep,
                "setting": setting, "pair_id": str(row.pair_id),
                "subject_id": int(row.subject_id), "task": str(row.task),
                "trial_a": int(row.trial_a), "trial_b": int(row.trial_b),
                "pair_type": str(row.pair_type),
                "true_label": int(y[test_idx[j]]), "model": EEG_MODEL,
                "predicted_label": int(pred[j]),
                "decision_score": float(decision[j]),
            })

        audit = {
            "status": "PASS", "protocol": protocol,
            "repeat_seed": int(seed), "outer_fold": str(fold),
            "representation": rep, "setting": setting,
            "train_pairs": int(len(train_idx)), "test_pairs": int(n_test),
            "train_subjects": int(len(np.unique(subjects[train_idx]))),
            "test_subjects": int(len(np.unique(subjects[test_idx]))),
            "inner_splits": int(len(folds)),
            "candidate_C_values": [float(c) for c in engine.C_VALUES],
            "candidate_subject_macro_oof_accuracy": {
                str(k): float(v) for k, v in candidate_scores.items()
            },
            "selected_C": float(selected_C),
            "inner_oof_pairs": int(len(oof)),
            "inner_oof_coverage_once": True,
            "outer_test_in_inner_cv": False,
            "scaler_fit_on_training_only": True,
            "pca_fit_on_training_only": setting == "pca64",
            "convergence_warnings_outer_fit": int(outer_warnings),
        }

        atomic_csv(folder / "inner_cv.csv", pd.DataFrame(inner_rows))
        atomic_csv(folder / "outer_metrics.csv", pd.DataFrame([metric]))
        atomic_csv(folder / "outer_predictions.csv", pd.DataFrame(pred_rows))
        atomic_json(folder / "audit.json", audit)
        atomic_json(folder / "status.json", {
            "status": "COMPLETE",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        require(valid_config(folder, n_test), "EEG config post-write validation failed")

        print(
            f"  EEG PASS {protocol}/{seed}/{fold}/{rep}/{setting}; "
            f"C={selected_C}; acc={metric['pair_accuracy']:.4f}; "
            f"subject_macro={metric['subject_macro_accuracy']:.4f}; "
            f"AUROC={metric['pair_auroc']}",
            flush=True,
        )
    except Exception as exc:
        atomic_json(folder / "status.json", {"status": "FAILED", "error": repr(exc)})
        atomic_json(folder / "failure.json", {
            "error": repr(exc), "traceback": traceback.format_exc()
        })
        raise


def select_outer_groups(data, mode):
    groups = list(data["outer"].groupby(KEYS, sort=True))
    if mode == "smoke":
        selected = []
        for protocol in PROTOCOLS:
            selected.append(next(item for item in groups if item[0][0] == protocol))
        return selected
    return groups


def write_manifests(selected_groups):
    config_rows, baseline_rows = [], []
    for key, og in selected_groups:
        protocol, seed, fold = key
        n_test = int((og["role"] == "test").sum())
        bf = baseline_dir(protocol, seed, fold)
        baseline_rows.append({
            "protocol": protocol, "repeat_seed": int(seed),
            "outer_fold": str(fold), "test_pairs": n_test,
            "status": "COMPLETE" if valid_baseline(bf, n_test) else "INCOMPLETE",
        })
        for rep in REPRESENTATIONS:
            for setting in SETTINGS:
                cf = config_dir(protocol, seed, fold, rep, setting)
                config_rows.append({
                    "protocol": protocol, "repeat_seed": int(seed),
                    "outer_fold": str(fold), "representation": rep,
                    "setting": setting, "test_pairs": n_test,
                    "status": "COMPLETE" if valid_config(cf, n_test) else "INCOMPLETE",
                })

    atomic_csv(OUT / "RUN_MANIFEST.csv", pd.DataFrame(config_rows))
    atomic_csv(OUT / "BASELINE_MANIFEST.csv", pd.DataFrame(baseline_rows))
    return config_rows, baseline_rows


def consolidate(config_rows, baseline_rows):
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    collections = {
        "inner": [], "metrics": [], "predictions": [],
        "baseline_metrics": [], "baseline_predictions": [], "audits": [],
    }
    for row in config_rows:
        if row["status"] != "COMPLETE":
            continue
        folder = config_dir(
            row["protocol"], row["repeat_seed"], row["outer_fold"],
            row["representation"], row["setting"],
        )
        collections["inner"].append(pd.read_csv(folder / "inner_cv.csv"))
        collections["metrics"].append(pd.read_csv(folder / "outer_metrics.csv"))
        collections["predictions"].append(pd.read_csv(folder / "outer_predictions.csv"))
        collections["audits"].append(json.loads(
            (folder / "audit.json").read_text(encoding="utf-8")
        ))

    for row in baseline_rows:
        if row["status"] != "COMPLETE":
            continue
        folder = baseline_dir(row["protocol"], row["repeat_seed"], row["outer_fold"])
        collections["baseline_metrics"].append(pd.read_csv(folder / "outer_metrics.csv"))
        collections["baseline_predictions"].append(
            pd.read_csv(folder / "outer_predictions.csv")
        )

    filenames = {
        "inner": "SAM40_THREE_PROTOCOL_INNER_CV.csv",
        "metrics": "SAM40_THREE_PROTOCOL_OUTER_METRICS.csv",
        "predictions": "SAM40_THREE_PROTOCOL_OUTER_PREDICTIONS.csv",
        "baseline_metrics": "SAM40_THREE_PROTOCOL_BASELINE_METRICS.csv",
        "baseline_predictions": "SAM40_THREE_PROTOCOL_BASELINE_PREDICTIONS.csv",
    }
    for key, filename in filenames.items():
        if collections[key]:
            atomic_csv(summary / filename,
                       pd.concat(collections[key], ignore_index=True))
    if collections["audits"]:
        atomic_csv(summary / "SAM40_THREE_PROTOCOL_AUDIT.csv",
                   pd.DataFrame(collections["audits"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preflight", "smoke", "full"],
                        default="preflight")
    args = parser.parse_args()

    freeze_manifest, freeze_hash = verify_frozen_files()
    engine = load_engine()
    data = load_data(engine)
    validate_all_splits(data)

    if args.mode == "preflight":
        print("PREFLIGHT ONLY: no model fitting and no output files modified.", flush=True)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    run_manifest_path = OUT / "TRAINING_RUN_MANIFEST.json"
    identity = {
        "experiment": "SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1",
        "freeze_manifest_sha256": freeze_hash,
        "source_sha256": freeze_manifest["source_sha256"],
        "representations": REPRESENTATIONS,
        "settings": SETTINGS,
        "C_values": [float(c) for c in engine.C_VALUES],
        "selection_metric": "subject-macro accuracy on frozen inner OOF predictions",
        "baseline": "LogisticRegression(task + pair_type), no EEG features",
        "frozen_split_files_read_only": True,
    }
    if run_manifest_path.exists():
        old = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        for k, v in identity.items():
            require(old.get(k) == v, f"Existing run identity mismatch: {k}")
    else:
        atomic_json(run_manifest_path, {
            **identity, "created_at": datetime.now().isoformat(timespec="seconds")
        })

    audit_path = OUT / "RUN_AUDIT.json"
    previous = {}
    if audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
    require(previous.get("freeze_manifest_sha256", freeze_hash) == freeze_hash,
            "Existing training audit references a different frozen manifest")

    if args.mode == "full":
        require(previous.get("smoke_status") == "PASS",
                "Full training is blocked until --mode smoke completes with PASS")

    selected_groups = select_outer_groups(data, args.mode)
    expected_configs = len(selected_groups) * 6
    print("=" * 72, flush=True)
    print("SAM40 THREE-PROTOCOL PAIRWISE TRAINING", flush=True)
    print("Mode:", args.mode, flush=True)
    print("Outer splits selected:", len(selected_groups), flush=True)
    print("EEG configurations:", expected_configs, flush=True)
    print("Output:", OUT, flush=True)
    print("=" * 72, flush=True)

    for n, (key, og) in enumerate(selected_groups, 1):
        protocol, seed, fold = key
        train_ids = og.loc[og["role"] == "train", "pair_id"].astype(str).tolist()
        test_ids = og.loc[og["role"] == "test", "pair_id"].astype(str).tolist()
        train_idx = get_indices(train_ids, data["pair_pos"], "outer train")
        test_idx = get_indices(test_ids, data["pair_pos"], "outer test")

        inner_group = data["inner"][
            (data["inner"]["protocol"].astype(str) == str(protocol))
            & (data["inner"]["repeat_seed"].astype(str) == str(seed))
            & (data["inner"]["outer_fold"].astype(str) == str(fold))
        ].copy()
        folds = [
            (int(inner_fold), fg.copy())
            for inner_fold, fg in inner_group.groupby("inner_fold", sort=True)
        ]

        print(
            f"\nOUTER [{n}/{len(selected_groups)}] "
            f"{protocol} seed={seed} fold={fold}; "
            f"train={len(train_idx)} test={len(test_idx)}",
            flush=True,
        )
        run_baseline(key, train_idx, test_idx, data)
        for rep in REPRESENTATIONS:
            for setting in SETTINGS:
                run_config(
                    key, rep, setting, train_idx, test_idx,
                    folds, data, engine,
                )

        config_rows, baseline_rows = write_manifests(selected_groups)
        done = sum(r["status"] == "COMPLETE" for r in config_rows)
        base_done = sum(r["status"] == "COMPLETE" for r in baseline_rows)
        progress = {
            "mode": args.mode, "freeze_manifest_sha256": freeze_hash,
            "completed_eeg_configs": done, "expected_eeg_configs": expected_configs,
            "completed_baselines": base_done,
            "expected_baselines": len(selected_groups),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_json(OUT / "RUN_PROGRESS.json", progress)
        print(
            f"CHECKPOINT: EEG {done}/{expected_configs}; "
            f"baseline {base_done}/{len(selected_groups)}",
            flush=True,
        )

    config_rows, baseline_rows = write_manifests(selected_groups)
    consolidate(config_rows, baseline_rows)
    completed = sum(r["status"] == "COMPLETE" for r in config_rows)
    baseline_completed = sum(r["status"] == "COMPLETE" for r in baseline_rows)

    status = "PASS" if (
        completed == expected_configs
        and baseline_completed == len(selected_groups)
    ) else "INCOMPLETE"

    result = {
        "mode": args.mode,
        "status": status,
        "freeze_manifest_sha256": freeze_hash,
        "outer_splits_selected": len(selected_groups),
        "expected_eeg_configs": expected_configs,
        "completed_eeg_configs": completed,
        "expected_baselines": len(selected_groups),
        "completed_baselines": baseline_completed,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "frozen_split_files_modified": False,
    }
    if args.mode == "smoke":
        result["smoke_status"] = status
        result["smoke_configs_complete"] = completed
    else:
        result["smoke_status"] = previous.get("smoke_status")
        result["smoke_configs_complete"] = previous.get("smoke_configs_complete")
        result["full_status"] = status
    atomic_json(audit_path, result)

    # Final immutable-input check.
    _, final_freeze_hash = verify_frozen_files()
    require(final_freeze_hash == freeze_hash,
            "Frozen manifest changed during training")

    print("\n" + "=" * 72, flush=True)
    print(f"{args.mode.upper()} RESULT: {status}", flush=True)
    print(f"EEG configurations: {completed}/{expected_configs}", flush=True)
    print(f"Baselines: {baseline_completed}/{len(selected_groups)}", flush=True)
    print("Output:", OUT, flush=True)
    print("=" * 72, flush=True)
    if status != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nRUNNER STOPPED:", repr(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)
