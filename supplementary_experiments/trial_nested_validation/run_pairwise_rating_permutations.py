#!/usr/bin/env python3
"""Formal within-subject/task Rating permutation test for SAM40 pairwise LOSO.

Each permutation shuffles the three *trial-level Ratings* separately within each
of the 120 subject x rated-task cells, then rebuilds pairs and retrains every
one of the 40 x 3 x 2 nested-LOSO configurations.  No observed-rating model is
reused.  Outputs are atomic enough to support safe configuration-level resume.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

BASE = Path(__file__).resolve().parent
ENGINE_SOURCE = BASE / "day10_pairwise_dryrun.py"
OUT = BASE / "PAIRWISE_PERMUTATION"
PERMS = OUT / "permutations"
REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
SUBJECTS = list(range(1, 41))
BASE_SEED = 20261112
N_CONFIGS = 240


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def load_engine():
    spec = importlib.util.spec_from_file_location("pairwise_permutation_engine", ENGINE_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import validated pairwise engine")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.OUTER_SUBJECTS = SUBJECTS
    return module


def permute_ratings(rating, permutation_id):
    """Return trial-level shuffled Ratings and a row-level reproducibility audit."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, permutation_id]))
    shuffled = rating.copy()
    audit = []
    for (sid, task), indices in shuffled.groupby(["subject", "task"], sort=True).groups.items():
        idx = list(indices)
        group = shuffled.loc[idx].sort_values("trial")
        original = group.rating.to_numpy(float)
        assigned = rng.permutation(original)
        shuffled.loc[group.index, "rating"] = assigned
        for trial, before, after in zip(group.trial, original, assigned):
            audit.append({"permutation_id": permutation_id, "subject": int(sid), "task": str(task),
                          "trial": int(trial), "original_rating": float(before), "permuted_rating": float(after),
                          "unit_seed_scheme": f"SeedSequence([{BASE_SEED},{permutation_id}])"})
        if not np.array_equal(np.sort(original), np.sort(assigned)):
            raise RuntimeError(f"P{permutation_id:04d} S{sid} {task}: rating multiset changed")
    if len(audit) != 360:
        raise RuntimeError("Expected 360 trial-level Rating assignments")
    return shuffled, audit


def valid_config(folder, sid, rep, setting):
    try:
        status = json.loads((folder / "status.json").read_text())
        audit = json.loads((folder / "audit.json").read_text())
        if status["status"] != "COMPLETE" or audit["status"] != "PASS": return False
        if audit["outer_subject"] != sid or audit["representation"] != rep or audit["setting"] != setting: return False
        if audit["train_subjects"] != 39 or audit["test_subjects"] != 1: return False
        if audit["inner_splits"] != 5 or audit["inner_group_overlap"] != 0: return False
        if audit["outer_subject_in_inner_cv"] is not False or audit["scaler_fit_on_training_only"] is not True: return False
        if audit["pca_fit_on_training_only"] is not (setting == "pca64"): return False
        inner, metrics, pred = (pd.read_csv(folder / x) for x in ("inner_cv_audit.csv", "outer_metrics.csv", "outer_predictions.csv"))
        return len(inner) == 24 and len(metrics) == 2 and len(pred) == 2 * int(audit["test_pairs"])
    except Exception:
        return False


def build_and_audit(engine, perm_rating, feature_placeholder, perm_id, out):
    all_pairs, usable, _, y, _ = engine.build_pairs(perm_rating, feature_placeholder)
    unit = all_pairs.groupby(["subject_id", "task"], sort=True).agg(
        candidate_pairs=("pair_id", "size"), ties=("included", lambda x: int((~x).sum())),
        usable_pairs=("included", "sum"),
    ).reset_index()
    if len(all_pairs) != 360 or len(unit) != 120 or not (unit.candidate_pairs == 3).all():
        raise RuntimeError("Pair reconstruction did not produce 360 pairs / 120 units / 3 candidate pairs")
    # Ties must be invariant because each unit's rating multiset was retained.
    original_all, _, _, _, _ = engine.build_pairs(engine.load_ratings(), feature_placeholder)
    original_ties = original_all.groupby(["subject_id", "task"], sort=True).included.apply(lambda x: int((~x).sum()))
    perm_ties = all_pairs.groupby(["subject_id", "task"], sort=True).included.apply(lambda x: int((~x).sum()))
    if not original_ties.equals(perm_ties): raise RuntimeError("Within-unit tied-pair count changed")
    write_csv(out / "PAIR_CONSTRUCTION_AUDIT.csv", unit.assign(permutation_id=perm_id).to_dict("records"))
    write_csv(out / "ALL_CANDIDATE_PAIRS.csv", all_pairs.to_dict("records"))
    write_csv(out / "USABLE_PAIRS.csv", usable.to_dict("records"))
    return all_pairs, usable, y, unit


def run_permutation(engine, perm_id):
    pdir = PERMS / f"P{perm_id:04d}"
    configs = pdir / "configs"
    pdir.mkdir(parents=True, exist_ok=True); configs.mkdir(exist_ok=True)
    rating = engine.load_ratings()
    placeholder = {(int(r.subject), str(r.task), int(r.trial)): np.zeros(1) for r in rating.itertuples()}
    perm_rating, rating_audit = permute_ratings(rating, perm_id)
    write_csv(pdir / "RATING_PERMUTATION.csv", rating_audit)
    all_pairs, usable, y_ref, unit = build_and_audit(engine, perm_rating, placeholder, perm_id, pdir)
    write_json(pdir / "permutation_config.json", {
        "permutation_id": perm_id, "base_seed": BASE_SEED, "seed_scheme": "SeedSequence([base_seed, permutation_id])",
        "unit": "independent subject x task trial-level Rating shuffle", "units": 120, "trials_per_unit": 3,
        "candidate_pairs": len(all_pairs), "ties_excluded": int((~all_pairs.included).sum()),
        "usable_pairs": len(usable), "positive_labels": int((y_ref == 1).sum()), "negative_labels": int((y_ref == 0).sum()),
        "protocol": "40 outer LOSO; 5-fold StratifiedGroupKFold; C=[0.01,0.1,1,10]; raw/PCA64; all three representations",
    })
    write_json(pdir / "status.json", {"status": "RUNNING", "permutation_id": perm_id, "started_at": datetime.now().isoformat(timespec="seconds")})

    complete = 0
    for rep in REPS:
        features = engine.load_trial_features(engine.load_metadata(), rep)
        _, pair_df, X, y, groups = engine.build_pairs(perm_rating, features)
        if pair_df.pair_id.tolist() != usable.pair_id.tolist() or not np.array_equal(y, y_ref):
            raise RuntimeError(f"P{perm_id:04d} {rep}: feature/label pair alignment failed")
        for sid in SUBJECTS:
            for setting in SETTINGS:
                tag = f"S{sid:02d}_{rep}_{setting}"; folder = configs / tag
                if valid_config(folder, sid, rep, setting): complete += 1; continue
                folder.mkdir(exist_ok=True)
                write_json(folder / "status.json", {"status":"RUNNING", "configuration":tag, "started_at":datetime.now().isoformat(timespec="seconds")})
                try:
                    cr, mr, pr, audit = engine.evaluate_config(sid, rep, setting, pair_df, X, y, groups)
                    audit.update({"status":"PASS", "permutation_id":perm_id, "configuration":tag,
                                  "rating_pairs_total":len(all_pairs), "rating_pairs_usable":len(usable),
                                  "rating_ties_excluded":int((~all_pairs.included).sum())})
                    metrics = [{"permutation_id":perm_id, "configuration":tag, "outer_subject":f"S{sid:02d}", "representation":rep, "setting":setting, **x} for x in mr]
                    write_csv(folder / "inner_cv_audit.csv", cr); write_csv(folder / "outer_metrics.csv", metrics); write_csv(folder / "outer_predictions.csv", pr)
                    write_json(folder / "audit.json", audit); write_json(folder / "status.json", {"status":"COMPLETE", "configuration":tag, "completed_at":datetime.now().isoformat(timespec="seconds")})
                    if not valid_config(folder, sid, rep, setting): raise RuntimeError("post-write validation failed")
                    complete += 1
                except Exception as exc:
                    write_json(folder / "status.json", {"status":"FAILED", "configuration":tag, "error":repr(exc)})
                    write_json(folder / "failure.json", {"error":repr(exc), "traceback":traceback.format_exc()})
                    raise
    metric_frames=[]; audit_rows=[]
    for rep in REPS:
        for sid in SUBJECTS:
            for setting in SETTINGS:
                f=configs / f"S{sid:02d}_{rep}_{setting}"
                if not valid_config(f,sid,rep,setting): raise RuntimeError("Incomplete configuration during consolidation")
                metric_frames.append(pd.read_csv(f / "outer_metrics.csv")); audit_rows.append(json.loads((f / "audit.json").read_text()))
    write_csv(pdir / "PERMUTATION_METRICS.csv", pd.concat(metric_frames, ignore_index=True).to_dict("records"))
    write_csv(pdir / "PERMUTATION_AUDIT.csv", audit_rows)
    write_json(pdir / "status.json", {"status":"COMPLETE", "permutation_id":perm_id, "completed_at":datetime.now().isoformat(timespec="seconds"), "completed_configurations":complete})


def manifest(target):
    rows=[]
    for i in range(1,target+1):
        p=PERMS/f"P{i:04d}"; status="NOT_RUN"; n=0
        try:
            info=json.loads((p/"status.json").read_text()); status=info.get("status","INCOMPLETE"); n=info.get("completed_configurations",0)
        except Exception: pass
        rows.append({"permutation_id":i,"seed_scheme":f"SeedSequence([{BASE_SEED},{i}])","status":status,"completed_configurations":n,"path":str(p)})
    write_csv(OUT / "PERMUTATION_MANIFEST.csv", rows)
    completed=[]; audits=[]
    for r in rows:
        if r["status"] == "COMPLETE":
            p=Path(r["path"]); completed.append(pd.read_csv(p/"PERMUTATION_METRICS.csv"))
            audits.append(pd.read_csv(p/"PERMUTATION_AUDIT.csv"))
    if completed: write_csv(OUT / "PERMUTATION_METRICS.csv", pd.concat(completed,ignore_index=True).to_dict("records"))
    if audits: write_csv(OUT / "PERMUTATION_AUDIT.csv", pd.concat(audits,ignore_index=True).to_dict("records"))
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--start",type=int,required=True); ap.add_argument("--end",type=int,required=True); ap.add_argument("--target",type=int,default=999); ap.add_argument("--defer-manifest", action="store_true")
    a=ap.parse_args(); assert 1 <= a.start <= a.end <= a.target
    OUT.mkdir(exist_ok=True); PERMS.mkdir(exist_ok=True)
    engine=load_engine()
    for i in range(a.start,a.end+1):
        s=PERMS/f"P{i:04d}"/"status.json"
        if s.exists() and json.loads(s.read_text()).get("status") == "COMPLETE":
            print(f"SKIP P{i:04d}: validated complete",flush=True); continue
        print(f"START P{i:04d}",flush=True)
        run_permutation(engine,i)
        print(f"COMPLETE P{i:04d}",flush=True)
        if not a.defer_manifest:
            manifest(a.target)
    if not a.defer_manifest:
        manifest(a.target)

if __name__ == "__main__": main()
