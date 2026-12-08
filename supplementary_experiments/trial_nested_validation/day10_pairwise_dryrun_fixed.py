#!/usr/bin/env python3
"""
SAM40 within-task pairwise stress-ranking dry run.

Uses the frozen 5,280-window feature stores and metadata, averages 11 windows
per trial, joins the 360 rated trials, constructs within-subject/task pairs,
and runs 18 smoke configurations:
S01/S20/S40 x 3 representations x RAW/PCA64.

No existing experiment output or source feature file is modified.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import json
import traceback
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
RATING_PATH = ROOT / "audit_outputs/SAM40_RATING_AUDIT.csv"
META_PATH = ROOT / "pipeline_outputs/SAM40_WINDOW_METADATA.csv"

FEATURES = {
    "time": (ROOT / "representation_outputs/time_domain/SAM40_TIME_FEATURES.npz", 576),
    "frequency": (ROOT / "representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz", 512),
    "time_frequency": (ROOT / "representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz", 640),
}
OUTER_SUBJECTS = [1, 20, 40]
REPRESENTATIONS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
C_VALUES = [0.01, 0.1, 1.0, 10.0]
N_SPLITS = 5
SEED = 42
EXPECTED_TASKS = {"Mental Arithmetic", "Mirror Image Recognition", "Stroop"}
EXPECTED_PAIR_COUNTS = {
    "Mental Arithmetic": 98,
    "Mirror Image Recognition": 100,
    "Stroop": 97,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def load_metadata():
    require(META_PATH.exists(), f"Missing metadata: {META_PATH}")
    meta = pd.read_csv(META_PATH)
    required = {"subject_id", "task", "trial", "trial_id", "window_id"}
    require(required.issubset(meta.columns),
            f"Metadata missing columns: {sorted(required - set(meta.columns))}")
    require(len(meta) == 5280, f"Expected 5280 windows, found {len(meta)}")
    require(meta["window_id"].notna().all() and meta["window_id"].is_unique,
            "Null or duplicate window_id in metadata")
    meta["subject_id"] = pd.to_numeric(meta["subject_id"], errors="raise").astype(int)
    meta["trial"] = pd.to_numeric(meta["trial"], errors="raise").astype(int)
    counts = meta.groupby(["subject_id", "task", "trial"]).size()
    require(len(counts) == 480 and (counts == 11).all(),
            f"Expected 480 trials x 11 windows; got {len(counts)} trials")
    require(meta["subject_id"].nunique() == 40
            and set(meta["subject_id"].unique()) == set(range(1, 41)),
            "Subject IDs are not exactly 1..40")
    return meta


def load_ratings():
    require(RATING_PATH.exists(), f"Missing Rating audit: {RATING_PATH}")
    rating = pd.read_csv(RATING_PATH)
    required = {"subject", "task", "trial", "rating", "mapping_confidence"}
    require(required.issubset(rating.columns),
            f"Rating audit missing columns: {sorted(required - set(rating.columns))}")
    rating = rating.dropna(subset=["rating"]).copy()
    rating["subject"] = pd.to_numeric(rating["subject"], errors="raise").astype(int)
    rating["trial"] = pd.to_numeric(rating["trial"], errors="raise").astype(int)
    rating["rating"] = pd.to_numeric(rating["rating"], errors="raise").astype(float)
    require(len(rating) == 360 and rating["subject"].nunique() == 40,
            "Expected 360 rated trials from 40 subjects")
    require(set(rating["task"].unique()) == EXPECTED_TASKS,
            f"Unexpected rated tasks: {sorted(rating['task'].unique())}")
    require((rating["mapping_confidence"] == "high").all(),
            "A retained rating is not high-confidence")
    require(rating["rating"].between(1, 10).all(),
            "Rating outside 1..10")
    require(not rating.duplicated(["subject", "task", "trial"]).any(),
            "Duplicate subject/task/trial Rating")
    group = rating.groupby(["subject", "task"])
    require(len(group) == 120 and (group.size() == 3).all(),
            "Expected 120 subject-task groups with 3 trials each")
    require(group["trial"].apply(
        lambda x: sorted(x.tolist()) == [1, 2, 3]
    ).all(), "A subject-task group does not contain trials 1,2,3")
    return rating


def load_trial_features(meta, representation):
    path, dim = FEATURES[representation]
    require(path.exists(), f"Missing feature store: {path}")
    with np.load(path, allow_pickle=False) as z:
        require({"X", "window_id"}.issubset(z.files),
                f"{path.name} must contain X and window_id")
        X = np.asarray(z["X"], dtype=np.float64)
        window_ids = z["window_id"].astype(str).tolist()

    require(X.shape == (5280, dim),
            f"{representation}: expected (5280,{dim}), got {X.shape}")
    require(window_ids == meta["window_id"].astype(str).tolist(),
            f"{representation}: feature window_id order differs from metadata")
    require(np.isfinite(X).all(), f"{representation}: non-finite features")

    trial_features = {}
    for key, indices in meta.groupby(
        ["subject_id", "task", "trial"], sort=True
    ).indices.items():
        indices = np.asarray(indices, dtype=int)
        require(len(indices) == 11,
                f"{representation}: {key} has {len(indices)} windows")
        trial_features[(int(key[0]), str(key[1]), int(key[2]))] = X[indices].mean(axis=0)

    require(len(trial_features) == 480,
            f"{representation}: expected 480 trial feature vectors")
    return trial_features


def build_pairs(rating, trial_features, shuffle_seed=None):
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    records, vectors = [], []

    for (subject, task), group in rating.groupby(["subject", "task"], sort=True):
        group = group.sort_values("trial").copy()
        values = group["rating"].to_numpy(dtype=float)
        if rng is not None:
            values = rng.permutation(values)

        rows = group.to_dict("records")
        for (i, a), (j, b) in combinations(enumerate(rows), 2):
            ta, tb = int(a["trial"]), int(b["trial"])
            require(ta < tb, "Pair orientation must follow trial order")
            ra, rb = float(values[i]), float(values[j])
            delta = rb - ra
            included = not np.isclose(delta, 0.0)
            pair_id = (
                f"S{int(subject):02d}_{str(task).upper().replace(' ', '_')}"
                f"_T{ta}_T{tb}"
            )
            records.append({
                "pair_id": pair_id, "subject_id": int(subject), "task": str(task),
                "trial_a": ta, "trial_b": tb, "pair_type": f"T{ta}_vs_T{tb}",
                "rating_a": ra, "rating_b": rb, "delta_rating": delta,
                "included": bool(included),
                "label": int(delta > 0) if included else np.nan,
            })
            if included:
                xa = trial_features[(int(subject), str(task), ta)]
                xb = trial_features[(int(subject), str(task), tb)]
                vectors.append((pair_id, xb - xa))

    all_pairs = pd.DataFrame(records)
    usable = all_pairs[all_pairs["included"]].copy().reset_index(drop=True)
    vector_map = {key: value for key, value in vectors}

    require(len(all_pairs) == 360, f"Expected 360 candidate pairs, got {len(all_pairs)}")
    require(len(usable) == 295, f"Expected 295 non-tied pairs, got {len(usable)}")
    require(int((~all_pairs["included"]).sum()) == 65, "Expected 65 tied pairs")
    require(usable["pair_id"].is_unique, "Duplicate pair IDs")
    require(set(usable["pair_id"]) == set(vector_map),
            "Pair metadata and pair feature vectors do not align")
    require(usable.groupby("task").size().to_dict() == EXPECTED_PAIR_COUNTS,
            f"Unexpected per-task pair counts: {usable.groupby('task').size().to_dict()}")
    require(usable["subject_id"].nunique() == 40,
            "Not all 40 subjects contribute usable pairs")
    require(set(usable["label"].astype(int).unique()).issubset({0, 1}),
            "Pairwise labels contain values outside {0,1}")
    require(usable["label"].notna().all(),
            "Usable pair table contains missing labels")

    X_pair = np.vstack([vector_map[key] for key in usable["pair_id"]])
    require(np.isfinite(X_pair).all(), "Non-finite pairwise features")
    return all_pairs, usable, X_pair, usable["label"].to_numpy(dtype=int), usable["subject_id"].to_numpy(dtype=int)


def make_pipeline(setting, C):
    steps = [("scale", StandardScaler())]
    if setting == "pca64":
        steps.append(("pca", PCA(n_components=64, random_state=SEED)))
    steps.append(("svm", LinearSVC(
        C=float(C), class_weight="balanced", max_iter=10000, random_state=SEED
    )))
    return Pipeline(steps)


def subject_mean_accuracy(y_true, y_pred, subject_ids):
    values = []
    for sid in sorted(np.unique(subject_ids)):
        mask = subject_ids == sid
        values.append(float(accuracy_score(y_true[mask], y_pred[mask])))
    return float(np.mean(values))


def evaluate_config(outer_subject, representation, setting, pair_df, X, y, groups):
    train_mask = groups != outer_subject
    test_mask = groups == outer_subject
    X_train, y_train, g_train = X[train_mask], y[train_mask], groups[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    test_rows = pair_df.loc[test_mask].reset_index(drop=True)

    train_subjects = set(g_train.tolist())
    require(len(train_subjects) == 39 and outer_subject not in train_subjects,
            "Outer LOSO subject split is invalid")
    require(set(groups[test_mask].tolist()) == {outer_subject} and len(y_test) > 0,
            "Outer test partition is invalid")
    require(set(np.unique(y_train)) == {0, 1},
            "Outer training pairs do not contain both classes")

    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X_train, y_train, g_train))
    validation_subjects = []

    for fold, (tr, va) in enumerate(splits, 1):
        tr_subjects, va_subjects = set(g_train[tr]), set(g_train[va])
        require(not (tr_subjects & va_subjects), f"Inner fold {fold}: subject overlap")
        require(outer_subject not in tr_subjects | va_subjects,
                f"Inner fold {fold}: outer subject leakage")
        require(set(np.unique(y_train[tr])) == {0, 1},
                f"Inner fold {fold}: training split has one class")
        validation_subjects.extend(va_subjects)

    require(sorted(validation_subjects) == sorted(train_subjects),
            "Inner folds do not validate every training subject exactly once")

    candidate_rows, candidate_scores = [], {}
    for C in C_VALUES:
        oof_y, oof_pred, oof_groups = [], [], []
        for fold, (tr, va) in enumerate(splits, 1):
            model = make_pipeline(setting, C)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X_train[tr], y_train[tr])
                pred = model.predict(X_train[va]).astype(int)
            n_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            oof_y.extend(y_train[va].tolist())
            oof_pred.extend(pred.tolist())
            oof_groups.extend(g_train[va].tolist())
            candidate_rows.append({
                "outer_subject": f"S{outer_subject:02d}",
                "representation": representation, "setting": setting,
                "C": C, "fold": fold,
                "train_subjects": len(set(g_train[tr])),
                "validation_subjects": len(set(g_train[va])),
                "validation_pairs": len(va),
                "convergence_warnings": n_warn,
                "subject_overlap": 0, "outer_test_in_inner": False,
            })

        oof_y = np.asarray(oof_y, dtype=int)
        oof_pred = np.asarray(oof_pred, dtype=int)
        oof_groups = np.asarray(oof_groups, dtype=int)
        require(len(oof_y) == len(y_train), f"C={C}: incomplete OOF predictions")
        score = subject_mean_accuracy(oof_y, oof_pred, oof_groups)
        candidate_scores[C] = score
        candidate_rows.append({
            "outer_subject": f"S{outer_subject:02d}",
            "representation": representation, "setting": setting,
            "C": C, "fold": "OOF_SUMMARY",
            "train_subjects": 39, "validation_subjects": 39,
            "validation_pairs": len(oof_y),
            "subject_mean_pair_accuracy": score,
            "convergence_warnings": "",
            "subject_overlap": 0, "outer_test_in_inner": False,
        })

    selected_C = sorted(C_VALUES, key=lambda c: (-candidate_scores[c], c))[0]
    final_model = make_pipeline(setting, selected_C)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(X_train, y_train)
        eeg_pred = final_model.predict(X_test).astype(int)
        eeg_score = final_model.decision_function(X_test)
    outer_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)

    # Baseline uses task identity and trial-pair position only, never EEG.
    train_dicts = [
        {"task": str(r.task), "pair_type": str(r.pair_type)}
        for r in pair_df.loc[train_mask].itertuples()
    ]
    test_dicts = [
        {"task": str(r.task), "pair_type": str(r.pair_type)}
        for r in test_rows.itertuples()
    ]
    dv = DictVectorizer(sparse=True)
    B_train, B_test = dv.fit_transform(train_dicts), dv.transform(test_dicts)
    baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    baseline.fit(B_train, y_train)
    base_pred = baseline.predict(B_test).astype(int)

    def metrics(name, pred, score=None):
        return {
            "model": name,
            "n_test_pairs": len(y_test),
            "pair_accuracy": float(accuracy_score(y_test, pred)),
            "pair_balanced_accuracy": (
                float(balanced_accuracy_score(y_test, pred))
                if len(np.unique(y_test)) == 2 else np.nan
            ),
            "pair_auroc": (
                float(roc_auc_score(y_test, score))
                if score is not None and len(np.unique(y_test)) == 2 else np.nan
            ),
        }

    result_rows = [metrics("EEG_pairwise", eeg_pred, eeg_score),
                   metrics("Task_trial_order_baseline", base_pred)]
    prediction_rows = []
    for i, row in test_rows.iterrows():
        common = {
            "outer_subject": f"S{outer_subject:02d}",
            "representation": representation, "setting": setting,
            "pair_id": row["pair_id"], "subject_id": int(row["subject_id"]),
            "task": row["task"], "trial_a": int(row["trial_a"]),
            "trial_b": int(row["trial_b"]), "pair_type": row["pair_type"],
            "true_label": int(y_test[i]),
        }
        prediction_rows.append({
            **common, "model": "EEG_pairwise",
            "predicted_label": int(eeg_pred[i]), "decision_score": float(eeg_score[i]),
        })
        prediction_rows.append({
            **common, "model": "Task_trial_order_baseline",
            "predicted_label": int(base_pred[i]), "decision_score": np.nan,
        })

    audit = {
        "outer_subject": outer_subject, "representation": representation,
        "setting": setting, "train_subjects": len(train_subjects),
        "test_subjects": 1, "train_pairs": int(train_mask.sum()),
        "test_pairs": int(test_mask.sum()), "inner_splits": N_SPLITS,
        "candidate_C_values": C_VALUES, "selected_C": float(selected_C),
        "inner_group_overlap": 0, "outer_subject_in_inner_cv": False,
        "scaler_fit_on_training_only": True,
        "pca_fit_on_training_only": setting == "pca64",
        "convergence_warnings_outer_fit": int(outer_warnings),
        "status": "PASS",
    }
    return candidate_rows, result_rows, prediction_rows, audit


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "supplementary_experiments/trial_nested_validation" / f"PAIRWISE_DRYRUN_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    print("=" * 68, flush=True)
    print("SAM40 WITHIN-TASK PAIRWISE STRESS-RANKING DRY RUN", flush=True)
    print("Output:", out, flush=True)
    print("=" * 68, flush=True)

    try:
        print("\n[1/5] Validate metadata and Rating audit", flush=True)
        meta = load_metadata()
        rating = load_ratings()
        print(f"PASS: {len(meta)} windows; 480 trials; {len(rating)} rated trials; 40 subjects")

        print("\n[2/5] Validate Rating-derived pair construction", flush=True)
        # A zero-vector map validates labels/counts independently of EEG features.
        placeholder = {
            (int(r.subject), str(r.task), int(r.trial)): np.zeros(1)
            for r in rating.itertuples()
        }
        pair_table, pair_df, _, y_pair, _ = build_pairs(rating, placeholder)
        # Exact class counts are properties of the original, unshuffled ratings.
        require(int((pair_df["label"] == 1).sum()) == 151,
                "Original ratings: expected 151 positive pairs")
        require(int((pair_df["label"] == 0).sum()) == 144,
                "Original ratings: expected 144 negative pairs")
        write_csv(out / "PAIRWISE_ALL_CANDIDATE_PAIRS.csv", pair_table.to_dict("records"))
        write_csv(out / "PAIRWISE_USABLE_PAIRS.csv", pair_df.to_dict("records"))
        subject_counts = []
        for sid, g in pair_df.groupby("subject_id"):
            subject_counts.append({
                "subject_id": int(sid), "n_pairs": len(g),
                "positive": int((g["label"] == 1).sum()),
                "negative": int((g["label"] == 0).sum()),
            })
        write_csv(out / "PAIRWISE_SUBJECT_COUNTS.csv", subject_counts)
        print("PASS: 360 candidates; 295 usable; 65 ties; labels 151 positive / 144 negative")

        print("\n[3/5] Smoke-test within-subject/task shuffled-rating control", flush=True)
        shuffled_all, shuffled_usable, _, shuffled_y, _ = build_pairs(
            rating, placeholder, shuffle_seed=SEED
        )
        require(len(shuffled_all) == 360 and len(shuffled_usable) == 295,
                "Shuffled-rating construction changed pair/tie counts")
        require(int((~shuffled_all["included"]).sum()) == 65,
                "Shuffled-rating construction changed the number of ties")
        # Shuffling changes pair directions, so the original 151/144 class
        # balance must NOT be imposed on this negative-control construction.
        write_csv(out / "SHUFFLED_RATING_SMOKE.csv", [{
            "seed": SEED, "candidate_pairs": len(shuffled_all),
            "usable_pairs": len(shuffled_usable),
            "ties": int((~shuffled_all["included"]).sum()),
            "positive_labels": int((shuffled_y == 1).sum()),
            "negative_labels": int((shuffled_y == 0).sum()),
            "note": "One pipeline smoke permutation; not inferential evidence.",
        }])
        print("PASS: one within-subject/task shuffle preserves pair construction")

        print("\n[4/5] Load frozen feature stores and aggregate windows to trials", flush=True)
        feature_maps = {}
        for rep in REPRESENTATIONS:
            feature_maps[rep] = load_trial_features(meta, rep)
            print(f"PASS: {rep}: {len(feature_maps[rep])} trial vectors x {FEATURES[rep][1]}")

        print("\n[5/5] Execute 18 smoke configurations", flush=True)
        candidate_out, metric_out, prediction_out, audits = [], [], [], []
        total = len(OUTER_SUBJECTS) * len(REPRESENTATIONS) * len(SETTINGS)
        done = 0

        for rep in REPRESENTATIONS:
            _, pairs_rep, X_pair, y, groups = build_pairs(rating, feature_maps[rep])
            require(pairs_rep["pair_id"].tolist() == pair_df["pair_id"].tolist(),
                    f"{rep}: pair identity/order differs from Rating audit")
            require(np.array_equal(y, y_pair), f"{rep}: pair labels differ")

            for sid in OUTER_SUBJECTS:
                for setting in SETTINGS:
                    done += 1
                    tag = f"S{sid:02d}_{rep}_{setting}"
                    print(f"\nSTART [{done}/{total}] {tag}", flush=True)
                    c_rows, m_rows, p_rows, audit = evaluate_config(
                        sid, rep, setting, pairs_rep, X_pair, y, groups
                    )
                    candidate_out.extend(c_rows)
                    for m in m_rows:
                        metric_out.append({
                            "configuration": tag, "outer_subject": f"S{sid:02d}",
                            "representation": rep, "setting": setting, **m,
                        })
                    prediction_out.extend(p_rows)
                    audits.append(audit)
                    print(
                        f"PASS [{done}/{total}] {tag}; C={audit['selected_C']}; "
                        f"test_pairs={audit['test_pairs']}; "
                        f"EEG_acc={m_rows[0]['pair_accuracy']:.4f}; "
                        f"order_acc={m_rows[1]['pair_accuracy']:.4f}",
                        flush=True,
                    )

        write_csv(out / "INNER_CV_AUDIT.csv", candidate_out)
        write_csv(out / "OUTER_SMOKE_METRICS.csv", metric_out)
        write_csv(out / "OUTER_SMOKE_PREDICTIONS.csv", prediction_out)

        require(len(audits) == 18 and all(x["status"] == "PASS" for x in audits),
                "Not all 18 smoke configurations passed")
        summary = {
            "status": "PASS", "dry_run_configurations": len(audits),
            "outer_subjects": OUTER_SUBJECTS, "representations": REPRESENTATIONS,
            "settings": SETTINGS, "rated_trials": len(rating),
            "candidate_pairs": len(pair_table), "usable_pairs": len(pair_df),
            "tied_pairs": int((~pair_table["included"]).sum()),
            "positive_pairs": int((pair_df["label"] == 1).sum()),
            "negative_pairs": int((pair_df["label"] == 0).sum()),
            "feature_stores_aligned": True,
            "inner_splits_subject_disjoint": True,
            "outer_test_excluded_from_inner_cv": True,
            "scaler_and_pca_training_only": True,
            "full_40_fold_experiment_started": False,
            "configuration_audits": audits,
        }
        (out / "DRYRUN_AUDIT.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\n" + "=" * 68, flush=True)
        print("PAIRWISE DRY RUN PASS", flush=True)
        print(f"Configurations: {len(audits)}/{total}", flush=True)
        print("Full 40-fold experiment was NOT started.", flush=True)
        print("Output:", out, flush=True)
        print("=" * 68, flush=True)

    except Exception as exc:
        (out / "DRYRUN_FAILURE.json").write_text(json.dumps({
            "status": "FAILED", "error": repr(exc),
            "traceback": traceback.format_exc(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
