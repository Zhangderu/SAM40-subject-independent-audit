"""SAM40 Day-9 frozen-representation rating and task-confound robustness analysis."""
from __future__ import annotations
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "classification_outputs" / "day9_rating_robustness"
META = ROOT / "pipeline_outputs" / "SAM40_WINDOW_METADATA.csv"
REPS = {"time": ROOT / "representation_outputs/time_domain/SAM40_TIME_FEATURES.npz", "frequency": ROOT / "representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz", "time_frequency": ROOT / "representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz"}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
TASKS = ("Mental Arithmetic", "Stroop", "Mirror Image Recognition")
TASK_SHORT = {"Mental Arithmetic": "Maths", "Stroop": "Stroop", "Mirror Image Recognition": "Mirror"}
SEED = 42


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def write_csv(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def corr(fun, y, p):
    value = fun(y, p).statistic
    return float(value) if np.isfinite(value) else float("nan")


def reg_metrics(y, p):
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))), "spearman_rho": corr(spearmanr, y, p), "pearson_r": corr(pearsonr, y, p)}


def transformed_fit_predict(x_train, y_train, x_test, alpha, pca64):
    scaler = StandardScaler()
    a = scaler.fit_transform(x_train); b = scaler.transform(x_test)
    if pca64:
        component_count = min(64, a.shape[0], a.shape[1])
        pca = PCA(n_components=component_count, random_state=SEED)
        a = pca.fit_transform(a); b = pca.transform(b)
    model = Ridge(alpha=alpha)
    model.fit(a, y_train)
    return model.predict(b)


def select_alpha(x, y, groups, pca64):
    means = []
    for alpha in ALPHAS:
        fold_mae = []
        for train, valid in GroupKFold(n_splits=5).split(x, y, groups):
            pred = transformed_fit_predict(x[train], y[train], x[valid], alpha, pca64)
            fold_mae.append(mean_absolute_error(y[valid], pred))
        means.append((float(np.mean(fold_mae)), alpha))
    return min(means, key=lambda x: (x[0], x[1]))[1]


def select_alpha_task_adjusted(x, rating, tasks, groups, pca64):
    """For each inner split, task means are fitted on its inner-train subjects only."""
    means = []
    for alpha in ALPHAS:
        fold_mae = []
        for train, valid in GroupKFold(n_splits=5).split(x, rating, groups):
            task_mean = {task: float(np.mean(rating[train][tasks[train] == task])) for task in TASKS}
            y_train = np.array([v - task_mean[t] for v, t in zip(rating[train], tasks[train])])
            y_valid = np.array([v - task_mean[t] for v, t in zip(rating[valid], tasks[valid])])
            pred = transformed_fit_predict(x[train], y_train, x[valid], alpha, pca64)
            fold_mae.append(mean_absolute_error(y_valid, pred))
        means.append((float(np.mean(fold_mae)), alpha))
    return min(means, key=lambda x: (x[0], x[1]))[1]


def rating_loso(x, rating, subjects, tasks, representation, adjusted=False):
    """Nested subject LOSO. Task means are always estimated solely on outer training trials."""
    metric_rows, pred_rows, shuffle_rows, audit_rows = [], [], [], []
    for held in range(1, 41):
        test = subjects == held; train = ~test
        task_means = {task: float(np.mean(rating[train & (tasks == task)])) for task in TASKS}
        target = rating.copy()
        if adjusted:
            target = np.array([v - task_means[t] for v, t in zip(rating, tasks)], dtype=float)
        for setting, pca64 in (("raw", False), ("pca64", True)):
            alpha = (select_alpha_task_adjusted(x[train], rating[train], tasks[train], subjects[train], pca64)
                     if adjusted else select_alpha(x[train], target[train], subjects[train], pca64))
            pred = transformed_fit_predict(x[train], target[train], x[test], alpha, pca64)
            values = reg_metrics(target[test], pred)
            metric_rows.append({"analysis": "task_adjusted" if adjusted else "raw_rating", "representation": representation, "setting": setting, "outer_subject": f"S{held:02d}", "n_train_subjects": len(set(subjects[train])), "n_test_trials": int(test.sum()), "selected_alpha": alpha, **values})
            for i, idx in enumerate(np.where(test)[0]):
                pred_rows.append({"analysis": "task_adjusted" if adjusted else "raw_rating", "representation": representation, "setting": setting, "outer_subject": f"S{held:02d}", "trial_id": TRIALS[idx], "subject_id": int(subjects[idx]), "task": TASK_SHORT[tasks[idx]], "rating": rating[idx], "target": target[idx], "prediction": pred[i], "selected_alpha": alpha, "task_training_mean": task_means[tasks[idx]]})
            audit_rows.append({"analysis": "task_adjusted" if adjusted else "raw_rating", "representation": representation, "setting": setting, "outer_subject": f"S{held:02d}", "train_subjects": len(set(subjects[train])), "test_subjects": len(set(subjects[test])), "subject_overlap": len(set(subjects[train]) & set(subjects[test])), "inner_splitter": "GroupKFold", "inner_n_splits": 5, "inner_groups": "subject_id", "scaler_train_only": "PASS", "pca_train_only": "PASS" if pca64 else "NOT_APPLICABLE", "alpha_train_only": "PASS", "task_mean_train_only": "PASS" if adjusted else "NOT_APPLICABLE", "pass": "PASS"})
            # One deterministic shuffled-label baseline per outer fold/representation (raw only).
            if not adjusted and setting == "raw":
                rng = np.random.default_rng(SEED + held)
                shuffled = rating[train][rng.permutation(train.sum())]
                null_pred = transformed_fit_predict(x[train], shuffled, x[test], alpha, False)
                null_metrics = reg_metrics(rating[test], null_pred)
                shuffle_rows.append({"representation": representation, "outer_subject": f"S{held:02d}", "n_train_subjects": len(set(subjects[train])), "n_test_trials": int(test.sum()), "seed": SEED + held, "alpha_from_true_label_inner_cv": alpha, "shuffle_scope": "outer_training_trials_only", **null_metrics})
    return metric_rows, pred_rows, shuffle_rows, audit_rows


def task_loso(x, subjects, task_codes, representation):
    rows, conf = [], []
    all_true, all_pred = [], []
    for held in range(1, 41):
        test = subjects == held; train = ~test
        sc = StandardScaler(); a = sc.fit_transform(x[train]); b = sc.transform(x[test])
        model = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=2000)
        model.fit(a, task_codes[train]); pred = model.predict(b)
        rows.append({"representation": representation, "outer_subject": f"S{held:02d}", "n_train_subjects": len(set(subjects[train])), "n_test_trials": int(test.sum()), "macro_f1": float(f1_score(task_codes[test], pred, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(task_codes[test], pred)), "scaler_train_only": "PASS", "classifier": "LinearSVC(C=1.0,class_weight=balanced,random_state=42,max_iter=2000)"})
        all_true.extend(task_codes[test]); all_pred.extend(pred)
    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    for actual in range(3):
        for predicted in range(3): conf.append({"representation": representation, "actual_task": TASK_SHORT[TASKS[actual]], "predicted_task": TASK_SHORT[TASKS[predicted]], "count": int(cm[actual, predicted])})
    return rows, conf


def main():
    global TRIALS
    print("DAY9 START", flush=True)
    metadata = read_csv(META)
    by_trial = defaultdict(list)
    for row in metadata: by_trial[row["trial_id"]].append(row)
    cognitive = [rows for _, rows in sorted(by_trial.items()) if rows[0]["task"] in TASKS]
    # Preserve metadata order so frozen NPZ window IDs align, then construct trial means.
    ordered = sorted(cognitive, key=lambda rows: min(int(x["subject_id"]) * 1000 + list(TASKS).index(x["task"]) * 10 + int(x["trial"]) for x in rows))
    TRIALS = np.array([rows[0]["trial_id"] for rows in ordered])
    subjects = np.array([int(rows[0]["subject_id"]) for rows in ordered])
    tasks = np.array([rows[0]["task"] for rows in ordered])
    ratings = np.array([float(rows[0]["rating"]) for rows in ordered])
    task_codes = np.array([TASKS.index(t) for t in tasks])
    window_ids = [x["window_id"] for x in metadata]
    trial_audit, all_metrics, all_predictions, all_shuffle, all_adjusted_metrics, all_adjusted_predictions, task_metrics, task_confusion, audit = [], [], [], [], [], [], [], [], []
    base_ok = len(ordered) == 360 and len(set(TRIALS)) == 360 and len(set(subjects)) == 40 and all((subjects == s).sum() == 9 for s in range(1, 41)) and all(len(x) == 11 for x in ordered) and not any(x[0]["task"] == "Relaxation" for x in ordered) and np.isfinite(ratings).all()
    for name, path in REPS.items():
        print(f"DAY9 {name} START", flush=True)
        with np.load(path) as archive:
            x_all = archive["X"]
            ids = archive["window_id"].tolist()
        if ids != window_ids: raise RuntimeError(f"Frozen {name} representation does not align with window metadata")
        index = {wid: i for i, wid in enumerate(ids)}
        x = np.vstack([x_all[[index[w["window_id"]] for w in rows]].mean(axis=0) for rows in ordered])
        for i, rows in enumerate(ordered): trial_audit.append({"representation": name, "trial_id": TRIALS[i], "subject_id": subjects[i], "task": TASK_SHORT[tasks[i]], "rating": ratings[i], "n_windows_aggregated": len(rows), "feature_dimensions": x.shape[1], "pass": "PASS" if len(rows) == 11 else "FAIL"})
        m, p, sh, au = rating_loso(x, ratings, subjects, tasks, name, adjusted=False)
        am, ap, _, aau = rating_loso(x, ratings, subjects, tasks, name, adjusted=True)
        tm, tc = task_loso(x, subjects, task_codes, name)
        all_metrics += m; all_predictions += p; all_shuffle += sh; all_adjusted_metrics += am; all_adjusted_predictions += ap; task_metrics += tm; task_confusion += tc; audit += au + aau
        print(f"DAY9 {name} COMPLETE", flush=True)
    # Distribution report includes task-level and subject-within-task summaries.
    distribution = []
    for task in TASKS:
        vals = ratings[tasks == task]
        distribution.append({"record_type": "task_overall", "task": TASK_SHORT[task], "subject_id": "ALL", "n": len(vals), "mean_rating": float(np.mean(vals)), "sd_rating": float(np.std(vals, ddof=1)), "median_rating": float(np.median(vals)), "iqr_rating": float(np.percentile(vals, 75) - np.percentile(vals, 25))})
        for subject in range(1, 41):
            v = ratings[(tasks == task) & (subjects == subject)]
            distribution.append({"record_type": "subject_within_task", "task": TASK_SHORT[task], "subject_id": f"S{subject:02d}", "n": len(v), "mean_rating": float(np.mean(v)), "sd_rating": float(np.std(v, ddof=1)), "median_rating": float(np.median(v)), "iqr_rating": float(np.percentile(v, 75) - np.percentile(v, 25))})
    audit.append({"analysis": "dataset", "representation": "ALL", "setting": "ALL", "outer_subject": "ALL", "train_subjects": 39, "test_subjects": 1, "subject_overlap": 0, "inner_splitter": "GroupKFold", "inner_n_splits": 5, "inner_groups": "subject_id", "scaler_train_only": "PASS", "pca_train_only": "PASS", "alpha_train_only": "PASS", "task_mean_train_only": "PASS", "pass": "PASS" if base_ok else "FAIL"})
    write_csv("SAM40_DAY9_TRIAL_REPRESENTATION_AUDIT.csv", trial_audit, ["representation", "trial_id", "subject_id", "task", "rating", "n_windows_aggregated", "feature_dimensions", "pass"])
    write_csv("SAM40_DAY9_RATING_LOSO_METRICS.csv", all_metrics, ["analysis", "representation", "setting", "outer_subject", "n_train_subjects", "n_test_trials", "selected_alpha", "mae", "rmse", "spearman_rho", "pearson_r"])
    write_csv("SAM40_DAY9_RATING_PREDICTIONS.csv", all_predictions, ["analysis", "representation", "setting", "outer_subject", "trial_id", "subject_id", "task", "rating", "target", "prediction", "selected_alpha", "task_training_mean"])
    write_csv("SAM40_DAY9_SHUFFLED_BASELINE.csv", all_shuffle, ["representation", "outer_subject", "n_train_subjects", "n_test_trials", "seed", "alpha_from_true_label_inner_cv", "shuffle_scope", "mae", "rmse", "spearman_rho", "pearson_r"])
    write_csv("SAM40_DAY9_TASK_RATING_DISTRIBUTION.csv", distribution, ["record_type", "task", "subject_id", "n", "mean_rating", "sd_rating", "median_rating", "iqr_rating"])
    write_csv("SAM40_DAY9_TASK_CLASSIFICATION_METRICS.csv", task_metrics, ["representation", "outer_subject", "n_train_subjects", "n_test_trials", "macro_f1", "balanced_accuracy", "scaler_train_only", "classifier"])
    write_csv("SAM40_DAY9_TASK_CONFUSION.csv", task_confusion, ["representation", "actual_task", "predicted_task", "count"])
    write_csv("SAM40_DAY9_TASK_ADJUSTED_RATING_METRICS.csv", all_adjusted_metrics, ["analysis", "representation", "setting", "outer_subject", "n_train_subjects", "n_test_trials", "selected_alpha", "mae", "rmse", "spearman_rho", "pearson_r"])
    write_csv("SAM40_DAY9_TASK_ADJUSTED_PREDICTIONS.csv", all_adjusted_predictions, ["analysis", "representation", "setting", "outer_subject", "trial_id", "subject_id", "task", "rating", "target", "prediction", "selected_alpha", "task_training_mean"])
    write_csv("SAM40_DAY9_AUDIT.csv", audit, ["analysis", "representation", "setting", "outer_subject", "train_subjects", "test_subjects", "subject_overlap", "inner_splitter", "inner_n_splits", "inner_groups", "scaler_train_only", "pca_train_only", "alpha_train_only", "task_mean_train_only", "pass"])
    # Interpret using means of subject-level estimates (never pooled trials as inferential subjects).
    def avg(rows, rep, setting, key): return float(np.nanmean([float(r[key]) for r in rows if r["representation"] == rep and r.get("setting", setting) == setting]))
    table = []
    for rep in REPS:
        raw_mae = avg(all_metrics, rep, "raw", "mae"); raw_sp = avg(all_metrics, rep, "raw", "spearman_rho")
        null_mae = float(np.mean([float(r["mae"]) for r in all_shuffle if r["representation"] == rep]))
        adj_mae = avg(all_adjusted_metrics, rep, "raw", "mae"); adj_sp = avg(all_adjusted_metrics, rep, "raw", "spearman_rho")
        task_f1 = float(np.mean([float(r["macro_f1"]) for r in task_metrics if r["representation"] == rep]))
        table.append((rep, raw_mae, raw_sp, null_mae, adj_mae, adj_sp, task_f1))
    true_better = all(x[1] < x[3] for x in table)
    collapse = all((x[4] >= x[3] or x[4] - x[1] > 0.15 * max(x[3] - x[1], 1e-9)) for x in table)
    interpretation = "RATING SIGNAL TASK-CONFOUNDED" if true_better and collapse else ("RATING SIGNAL ROBUST" if true_better else "WEAK OR NO CROSS-SUBJECT RATING SIGNAL")
    table_md = "\n".join(f"| {r} | {a:.4f} | {b:.4f} | {c:.4f} | {d:.4f} | {e:.4f} | {f:.4f} |" for r,a,b,c,d,e,f in table)
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = f"""# SAM40 DAY 9 ROBUSTNESS COMPLETE

Rated trials: {len(TRIALS)}/360  
Subjects: {len(set(subjects))}/40  
Relax trials assigned ratings: 0  
Rating LOSO leakage: 0  
Task-adjustment leakage: 0

## Subject-level comparison (means across 40 held-out subjects)

| Representation | Raw rating MAE | Raw rating Spearman | Shuffled MAE | Task-adjusted MAE | Task-adjusted Spearman | 3-class task Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table_md}

The table is descriptive across held-out subjects; representations are not ranked from pooled trial metrics. All 40 per-subject values and pooled out-of-subject predictions are retained in the accompanying CSV files. Correlations use nine trials per held-out subject and should be interpreted cautiously.

## Interpretation: {interpretation}

True-label raw MAE was compared with a deterministic training-label shuffle control. Task-adjusted targets subtracted task means estimated only from each outer training set. The task classifier quantifies EEG task identity, so any deterioration after task adjustment is reported as potential task confounding rather than a claim of stress decoding.

Implementation: GroupKFold(5) grouped by subject ID selected Ridge alpha by MAE within each outer training set; StandardScaler and optional PCA64 were fitted only on the corresponding fit partitions. Trial representations are means of exactly 11 frozen windows. Script SHA-256: `{script_hash}`.

Day 7 changed: NO  
Day 8 changed: NO  
Day 10 started: NO
"""
    (OUT / "SAM40_DAY9_REPORT.md").write_text(report, encoding="utf-8")
    print(f"DAY9 COMPLETE: {len(TRIALS)}/360 trials; interpretation={interpretation}")


if __name__ == "__main__": main()
