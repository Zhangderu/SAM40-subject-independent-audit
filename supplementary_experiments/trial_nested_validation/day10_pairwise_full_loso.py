#!/usr/bin/env python3
"""
SAM40 within-task pairwise stress-ranking: formal 40-subject nested LOSO runner.

Reuses the validated model/data functions from day10_pairwise_dryrun.py.
Runs 40 outer subjects x 3 representations x 2 feature settings = 240 configs.
Each config is saved independently and can be resumed after interruption.

This is the primary observed-rating experiment plus task/trial-order baseline.
The single shuffled-rating operation in the dry-run script is only a construction
smoke test; it is NOT treated as an inferential permutation control.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SOURCE = BASE / "day10_pairwise_dryrun.py"
OUT = BASE / "PAIRWISE_FULL_LOSO"
CONFIGS = OUT / "configs"
SUMMARY = OUT / "summary"

REPRESENTATIONS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
SUBJECTS = list(range(1, 41))
TOTAL = len(SUBJECTS) * len(REPRESENTATIONS) * len(SETTINGS)


def load_engine():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Validated dry-run source not found: {SOURCE}")
    spec = importlib.util.spec_from_file_location("day10_pairwise_engine", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load day10_pairwise_dryrun.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.OUTER_SUBJECTS = SUBJECTS
    return module


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid_config(folder: Path, sid: int, rep: str, setting: str) -> bool:
    try:
        status = read_json(folder / "status.json")
        audit = read_json(folder / "audit.json")
        if status.get("status") != "COMPLETE" or audit.get("status") != "PASS":
            return False
        if audit.get("outer_subject") != sid:
            return False
        if audit.get("representation") != rep or audit.get("setting") != setting:
            return False
        if audit.get("train_subjects") != 39 or audit.get("test_subjects") != 1:
            return False
        if audit.get("inner_splits") != 5 or audit.get("inner_group_overlap") != 0:
            return False
        if audit.get("outer_subject_in_inner_cv") is not False:
            return False
        if audit.get("scaler_fit_on_training_only") is not True:
            return False
        if audit.get("pca_fit_on_training_only") is not (setting == "pca64"):
            return False

        required = {
            "inner_cv_audit.csv": 24,  # 4 C values x (5 folds + OOF summary)
            "outer_metrics.csv": 2,    # EEG model + task/order baseline
        }
        for name, expected in required.items():
            p = folder / name
            if not p.exists():
                return False
            frame = pd.read_csv(p)
            if len(frame) != expected:
                return False

        pred_path = folder / "outer_predictions.csv"
        if not pred_path.exists():
            return False
        pred = pd.read_csv(pred_path)
        if len(pred) != 2 * int(audit["test_pairs"]):
            return False
        if set(pred["model"].unique()) != {
            "EEG_pairwise", "Task_trial_order_baseline"
        }:
            return False
        if pred.groupby("model")["pair_id"].nunique().nunique() != 1:
            return False
        return True
    except Exception:
        return False


def manifest_records(engine):
    records = []
    for sid in SUBJECTS:
        for rep in REPRESENTATIONS:
            for setting in SETTINGS:
                tag = f"S{sid:02d}_{rep}_{setting}"
                folder = CONFIGS / tag
                if valid_config(folder, sid, rep, setting):
                    state = "COMPLETE"
                elif not folder.exists():
                    state = "NOT_RUN"
                else:
                    try:
                        state = read_json(folder / "status.json").get(
                            "status", "INCOMPLETE"
                        )
                    except Exception:
                        state = "INCOMPLETE"
                records.append({
                    "configuration": tag,
                    "outer_subject": f"S{sid:02d}",
                    "representation": rep,
                    "setting": setting,
                    "status": state,
                })
    return records


def write_manifest(engine):
    records = manifest_records(engine)
    write_rows(OUT / "RUN_MANIFEST.csv", records)
    return records


def consolidate(engine):
    SUMMARY.mkdir(parents=True, exist_ok=True)
    candidate_frames, metric_frames, prediction_frames, audit_rows = [], [], [], []

    for sid in SUBJECTS:
        for rep in REPRESENTATIONS:
            for setting in SETTINGS:
                tag = f"S{sid:02d}_{rep}_{setting}"
                folder = CONFIGS / tag
                if not valid_config(folder, sid, rep, setting):
                    continue
                candidate_frames.append(pd.read_csv(folder / "inner_cv_audit.csv"))
                metric_frames.append(pd.read_csv(folder / "outer_metrics.csv"))
                prediction_frames.append(pd.read_csv(folder / "outer_predictions.csv"))
                audit = read_json(folder / "audit.json")
                audit_rows.append({
                    "configuration": tag,
                    **audit,
                })

    def save_concat(frames, name):
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                SUMMARY / name, index=False, encoding="utf-8"
            )

    save_concat(candidate_frames, "SAM40_PAIRWISE_INNER_CV.csv")
    save_concat(metric_frames, "SAM40_PAIRWISE_OUTER_METRICS.csv")
    save_concat(prediction_frames, "SAM40_PAIRWISE_OUTER_PREDICTIONS.csv")
    write_rows(SUMMARY / "SAM40_PAIRWISE_AUDIT.csv", audit_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    SUMMARY.mkdir(parents=True, exist_ok=True)

    engine = load_engine()
    print("=" * 72, flush=True)
    print("SAM40 WITHIN-TASK PAIRWISE STRESS-RANKING: FORMAL NESTED LOSO", flush=True)
    print(f"Configurations: {TOTAL}", flush=True)
    print(f"Output: {OUT}", flush=True)
    print("Resume: enabled; completed configurations will be validated and skipped.", flush=True)
    print("=" * 72, flush=True)

    # Load and validate shared inputs once.
    meta = engine.load_metadata()
    rating = engine.load_ratings()
    placeholder = {
        (int(r.subject), str(r.task), int(r.trial)): np.zeros(1)
        for r in rating.itertuples()
    }
    all_pairs, rating_pairs, _, y_reference, _ = engine.build_pairs(
        rating, placeholder
    )
    engine.require(len(all_pairs) == 360 and len(rating_pairs) == 295,
                   "Unexpected original-rating pair counts")
    engine.require(int((rating_pairs["label"] == 1).sum()) == 151,
                   "Original-rating positive pair count is not 151")
    engine.require(int((rating_pairs["label"] == 0).sum()) == 144,
                   "Original-rating negative pair count is not 144")

    print(
        f"INPUT PASS: {len(meta)} windows; {len(rating)} rated trials; "
        f"{len(all_pairs)} candidate pairs; {len(rating_pairs)} usable pairs",
        flush=True,
    )

    done = 0
    for rep in REPRESENTATIONS:
        print(f"\nLOAD FEATURES: {rep}", flush=True)
        feature_map = engine.load_trial_features(meta, rep)
        pairs_rep, X_pair, y, groups = None, None, None, None
        _, pairs_rep, X_pair, y, groups = engine.build_pairs(rating, feature_map)
        engine.require(
            pairs_rep["pair_id"].tolist() == rating_pairs["pair_id"].tolist(),
            f"{rep}: pair identity/order differs from rating audit",
        )
        engine.require(np.array_equal(y, y_reference), f"{rep}: pair labels differ")

        for sid in SUBJECTS:
            for setting in SETTINGS:
                tag = f"S{sid:02d}_{rep}_{setting}"
                folder = CONFIGS / tag

                if valid_config(folder, sid, rep, setting):
                    done += 1
                    print(f"SKIP [{done}/{TOTAL}] {tag} (validated COMPLETE)", flush=True)
                    continue

                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / "status.json", {
                    "status": "RUNNING",
                    "configuration": tag,
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                })
                print(f"\nSTART [{done + 1}/{TOTAL}] {tag}", flush=True)

                try:
                    c_rows, m_rows, p_rows, audit = engine.evaluate_config(
                        sid, rep, setting, pairs_rep, X_pair, y, groups
                    )
                    audit.update({
                        "status": "PASS",
                        "configuration": tag,
                        "rating_pairs_total": int(len(all_pairs)),
                        "rating_pairs_usable": int(len(rating_pairs)),
                        "rating_ties_excluded": int(len(all_pairs) - len(rating_pairs)),
                        "rating_positive_pairs": int((rating_pairs["label"] == 1).sum()),
                        "rating_negative_pairs": int((rating_pairs["label"] == 0).sum()),
                    })

                    metric_rows = []
                    for m in m_rows:
                        metric_rows.append({
                            "configuration": tag,
                            "outer_subject": f"S{sid:02d}",
                            "representation": rep,
                            "setting": setting,
                            **m,
                        })

                    write_rows(folder / "inner_cv_audit.csv", c_rows)
                    write_rows(folder / "outer_metrics.csv", metric_rows)
                    write_rows(folder / "outer_predictions.csv", p_rows)
                    write_json(folder / "audit.json", audit)
                    write_json(folder / "status.json", {
                        "status": "COMPLETE",
                        "configuration": tag,
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                    })

                    if not valid_config(folder, sid, rep, setting):
                        raise RuntimeError(
                            f"{tag}: output files failed post-write validation"
                        )

                    done += 1
                    print(
                        f"COMPLETE [{done}/{TOTAL}] {tag}; "
                        f"selected_C={audit['selected_C']}; "
                        f"test_pairs={audit['test_pairs']}; "
                        f"EEG_acc={m_rows[0]['pair_accuracy']:.4f}; "
                        f"task_order_acc={m_rows[1]['pair_accuracy']:.4f}; "
                        f"outer_convergence_warnings="
                        f"{audit['convergence_warnings_outer_fit']}",
                        flush=True,
                    )
                    write_manifest(engine)

                except Exception as exc:
                    write_json(folder / "status.json", {
                        "status": "FAILED",
                        "configuration": tag,
                        "error": repr(exc),
                        "failed_at": datetime.now().isoformat(timespec="seconds"),
                    })
                    write_json(folder / "failure.json", {
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    })
                    write_manifest(engine)
                    print(f"\nFAILED: {tag}\n{traceback.format_exc()}", flush=True)
                    sys.exit(1)

    records = write_manifest(engine)
    consolidate(engine)
    complete = sum(r["status"] == "COMPLETE" for r in records)
    audit_summary = {
        "status": "PASS" if complete == TOTAL else "INCOMPLETE",
        "total_configurations": TOTAL,
        "completed_configurations": complete,
        "failed_or_incomplete": TOTAL - complete,
        "subjects": 40,
        "representations": REPRESENTATIONS,
        "settings": SETTINGS,
        "rated_trials": int(len(rating)),
        "candidate_pairs": int(len(all_pairs)),
        "usable_pairs": int(len(rating_pairs)),
        "tied_pairs_excluded": int(len(all_pairs) - len(rating_pairs)),
        "positive_pairs": int((rating_pairs["label"] == 1).sum()),
        "negative_pairs": int((rating_pairs["label"] == 0).sum()),
        "inner_cv": "5-fold StratifiedGroupKFold grouped by subject",
        "primary_selection_metric": "equal-weight mean subject-level OOF pair accuracy",
        "baseline": "task identity + trial-pair position; no EEG features",
        "shuffle_control_note": (
            "The one shuffled-rating operation in the dry run is a construction "
            "smoke test only. It is not an inferential permutation test."
        ),
        "manifest": str(OUT / "RUN_MANIFEST.csv"),
        "summary_directory": str(SUMMARY),
    }
    write_json(OUT / "RUN_AUDIT.json", audit_summary)

    print("\n" + "=" * 72, flush=True)
    print("FORMAL PAIRWISE NESTED LOSO FINISHED", flush=True)
    print(f"Completed: {complete}/{TOTAL}", flush=True)
    print(f"Manifest: {OUT / 'RUN_MANIFEST.csv'}", flush=True)
    print(f"Summary: {SUMMARY}", flush=True)
    print("=" * 72, flush=True)

    if complete != TOTAL:
        sys.exit(1)


if __name__ == "__main__":
    main()
