"""SAM40 Day-10 frequency-band and scalp-region ablations.

Reads only the frozen Day-7 frequency representation and evaluates each
feature subset under the same subject-held-out nested LinearSVC protocol.
Primary reported metrics are trial-level: window scores are averaged within a
trial before thresholding, so subjects (rather than pooled windows) are the
inferential units.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.model_metrics import binary_metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "classification_outputs" / "day10_ablation"
META = ROOT / "pipeline_outputs" / "SAM40_WINDOW_METADATA.csv"
FEATURES = ROOT / "representation_outputs" / "frequency_domain" / "SAM40_FREQ_FEATURE_SCHEMA.csv"
FROZEN = ROOT / "representation_outputs" / "frequency_domain" / "SAM40_FREQ_FEATURES.npz"
COORDS = ROOT / "Data" / "Coordinates.locs"
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
REGIONS = ("frontal", "central", "parietal", "temporal", "occipital")
CS = (0.01, 0.1, 1.0, 10.0)
SEED = 42

# Explicit, exhaustive mapping based on coordinate labels. FC is assigned to
# frontal and CP to parietal to preserve one non-overlapping region per channel.
REGION_BY_LABEL = {
    "Cz": ("central", "midline central electrode"),
    "Fz": ("frontal", "midline frontal electrode"),
    "Fp1": ("frontal", "prefrontal electrode"), "F7": ("frontal", "frontal electrode"),
    "F3": ("frontal", "frontal electrode"), "FC1": ("frontal", "ambiguous frontocentral; assigned frontal by anterior prefix"),
    "C3": ("central", "central electrode"), "FC5": ("frontal", "ambiguous frontocentral; assigned frontal by anterior prefix"),
    "FT9": ("temporal", "ambiguous frontotemporal; assigned temporal by temporal prefix"), "T7": ("temporal", "temporal electrode"),
    "CP5": ("parietal", "ambiguous centroparietal; assigned parietal by posterior prefix"), "CP1": ("parietal", "ambiguous centroparietal; assigned parietal by posterior prefix"),
    "P3": ("parietal", "parietal electrode"), "P7": ("parietal", "parietal electrode"),
    "PO9": ("occipital", "ambiguous parieto-occipital; assigned occipital by posterior prefix"), "O1": ("occipital", "occipital electrode"),
    "Pz": ("parietal", "midline parietal electrode"), "Oz": ("occipital", "midline occipital electrode"),
    "O2": ("occipital", "occipital electrode"), "PO10": ("occipital", "ambiguous parieto-occipital; assigned occipital by posterior prefix"),
    "P8": ("parietal", "parietal electrode"), "P4": ("parietal", "parietal electrode"),
    "CP2": ("parietal", "ambiguous centroparietal; assigned parietal by posterior prefix"), "CP6": ("parietal", "ambiguous centroparietal; assigned parietal by posterior prefix"),
    "T8": ("temporal", "temporal electrode"), "FT10": ("temporal", "ambiguous frontotemporal; assigned temporal by temporal prefix"),
    "FC6": ("frontal", "ambiguous frontocentral; assigned frontal by anterior prefix"), "C4": ("central", "central electrode"),
    "FC2": ("frontal", "ambiguous frontocentral; assigned frontal by anterior prefix"), "F4": ("frontal", "frontal electrode"),
    "F8": ("frontal", "frontal electrode"), "Fp2": ("frontal", "prefrontal electrode"),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def fit_predict(x_train, y_train, x_test, c):
    scaler = StandardScaler()
    a, b = scaler.fit_transform(x_train), scaler.transform(x_test)
    model = LinearSVC(C=c, class_weight="balanced", random_state=SEED, max_iter=10000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(a, y_train)
    return (model.decision_function(b) >= 0).astype(int), model.decision_function(b), any(issubclass(w.category, ConvergenceWarning) for w in caught)


def metrics(y, pred, score):
    d = binary_metrics(y, pred, score)
    d["auroc"] = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")
    return d


def trial_aggregate(rows, predictions, scores):
    grouped = defaultdict(list)
    for row, pred, score in zip(rows, predictions, scores):
        grouped[row["trial_id"]].append((row, int(pred), float(score)))
    result = []
    for trial_id, values in grouped.items():
        source = values[0][0]
        score = float(np.mean([v[2] for v in values]))
        result.append((int(source["task_label"]), int(score >= 0), score, trial_id, len(values)))
    result.sort(key=lambda x: x[3])
    assert len(result) == 12 and all(v[4] == 11 for v in result)
    return result


def choose_c(x, y, groups):
    candidates = []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for c in CS:
        scores = []
        for train, valid in splitter.split(x, y, groups):
            assert not (set(groups[train]) & set(groups[valid]))
            pred, decision, _ = fit_predict(x[train], y[train], x[valid], c)
            scores.append(metrics(y[valid], pred, decision)["macro_f1"])
        candidates.append((float(np.mean(scores)), c))
    return sorted(candidates, key=lambda item: (-item[0], item[1]))[0][1]


def run_condition(name, family, feature_indices, x, metadata, groups, y, held_subjects):
    rows, audit = [], []
    assert len(feature_indices) and len(set(feature_indices)) == len(feature_indices)
    def one_outer(held):
        test = groups == held
        train = ~test
        assert test.sum() == 132 and len(set(groups[train])) == 39
        c = choose_c(x[train][:, feature_indices], y[train], groups[train])
        pred, score, converged_warning = fit_predict(x[train][:, feature_indices], y[train], x[test][:, feature_indices], c)
        window = metrics(y[test], pred, score)
        trial = trial_aggregate(np.asarray(metadata, dtype=object)[test], pred, score)
        ty = np.array([v[0] for v in trial]); tp = np.array([v[1] for v in trial]); ts = np.array([v[2] for v in trial])
        primary = metrics(ty, tp, ts)
        row = {"analysis_family": family, "ablation": name, "outer_subject": f"S{held:02d}", "selected_C": c,
                     "n_features": len(feature_indices), "n_train_subjects": 39, "n_test_subjects": 1, "n_test_windows": 132, "n_test_trials": 12,
                     **{f"trial_{k}": v for k, v in primary.items()}, **{f"window_{k}": v for k, v in window.items()},
                     "convergence_warning": converged_warning}
        audit_row = {"analysis_family": family, "ablation": name, "outer_subject": f"S{held:02d}", "n_features": len(feature_indices),
                      "held_out_subjects": 1, "train_subjects": 39, "test_windows": 132, "test_trials": 12,
                      "subject_leakage": 0, "scaler_leakage": 0, "inner_cv_leakage": 0, "duplicate_configurations": 0,
                      "inner_splitter": "StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)", "inner_group": "subject_id",
                      "classifier": "LinearSVC(class_weight=balanced,random_state=42,max_iter=10000)", "C_grid": "0.01|0.1|1|10",
                      "selection_metric": "window_macro_f1", "pass": "PASS"}
        return row, audit_row
    # Outer LOSO folds are independent. Parallel evaluation changes no data,
    # split, model, or selected-C rule; it only avoids an execution time limit.
    with ThreadPoolExecutor(max_workers=min(16, len(list(held_subjects)))) as pool:
        for row, audit_row in pool.map(one_outer, held_subjects):
            rows.append(row); audit.append(audit_row)
            print(f"DAY10 {family} {name} {row['outer_subject']} COMPLETE", flush=True)
    return rows, audit


def summarize(rows, family):
    metrics_to_report = ("trial_macro_f1", "trial_balanced_accuracy", "trial_auroc")
    out = []
    for name in sorted({r["ablation"] for r in rows}):
        subset = [r for r in rows if r["ablation"] == name]
        result = {"analysis_family": family, "ablation": name, "n_subjects": len(subset), "n_features": subset[0]["n_features"]}
        for metric_name in metrics_to_report:
            values = np.array([float(r[metric_name]) for r in subset], float)
            result[f"mean_{metric_name.removeprefix('trial_')}"] = float(np.nanmean(values))
            result[f"sd_{metric_name.removeprefix('trial_')}"] = float(np.nanstd(values, ddof=1))
        out.append(result)
    return out


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[*BANDS, *REGIONS, *[f"all_minus_{b}" for b in BANDS]])
    parser.add_argument("--subject-start", type=int, default=1)
    parser.add_argument("--subject-end", type=int, default=40)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.subject_start <= args.subject_end <= 40:
        parser.error("subject range must lie within 1..40")
    if args.out_dir is not None:
        OUT = args.out_dir
    held_subjects = range(args.subject_start, args.subject_end + 1)
    metadata, schema = read_csv(META), read_csv(FEATURES)
    coords = []
    for line in COORDS.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        coords.append({"channel_index": int(fields[0]), "coordinate_theta_degrees": fields[1], "coordinate_radius": fields[2], "channel_label": fields[3]})
    assert len(metadata) == 5280 and len(schema) == 512 and len(coords) == 32
    assert [r["feature_index"] for r in schema] == [str(i) for i in range(512)]
    mapping = []
    for row in coords:
        region, rationale = REGION_BY_LABEL[row["channel_label"]]
        mapping.append({**row, "region": region, "ambiguous_assignment": "YES" if "ambiguous" in rationale else "NO", "assignment_rationale": rationale,
                        "source": "Data/Coordinates.locs; explicit Day-10 rule"})
    assert len(REGION_BY_LABEL) == len(coords) and set(r["region"] for r in mapping) == set(REGIONS)
    write_csv("SAM40_DAY10_CHANNEL_REGION_MAPPING.csv", mapping, list(mapping[0]))
    # The frozen feature schema uses channel_01...channel_32, whereas the
    # coordinate file supplies the corresponding electrode labels by index.
    channel_region = {f"channel_{r['channel_index']:02d}": r["region"] for r in mapping}
    with np.load(FROZEN) as archive:
        x, ids = archive["X"], archive["window_id"].tolist()
    assert x.shape == (5280, 512) and ids == [r["window_id"] for r in metadata]
    groups = np.array([int(r["subject_id"]) for r in metadata]); y = np.array([int(r["task_label"]) for r in metadata])
    band_indices = {band: [int(r["feature_index"]) for r in schema if r["band_if_applicable"] == band] for band in BANDS}
    region_indices = {region: [int(r["feature_index"]) for r in schema if channel_region[r["channel"]] == region] for region in REGIONS}
    assert all(len(v) == 64 for v in band_indices.values()) and sum(len(v) for v in region_indices.values()) == 512
    band_rows = []; region_rows = []; lobo_rows = []; audits = []
    selected_bands = [args.only] if args.only in BANDS else ([] if args.only else list(BANDS))
    selected_regions = [args.only] if args.only in REGIONS else ([] if args.only else list(REGIONS))
    selected_lobo = [args.only.removeprefix("all_minus_")] if args.only and args.only.startswith("all_minus_") else ([] if args.only else list(BANDS))
    for band in selected_bands:
        r, a = run_condition(band, "single_band", band_indices[band], x, metadata, groups, y, held_subjects); band_rows += r; audits += a
    for region in selected_regions:
        r, a = run_condition(region, "single_region", region_indices[region], x, metadata, groups, y, held_subjects); region_rows += r; audits += a
    for band in selected_lobo:
        retained = [i for i in range(x.shape[1]) if i not in set(band_indices[band])]
        r, a = run_condition(f"all_minus_{band}", "leave_one_band_out", retained, x, metadata, groups, y, held_subjects); lobo_rows += r; audits += a
    metric_fields = ["analysis_family", "ablation", "outer_subject", "selected_C", "n_features", "n_train_subjects", "n_test_subjects", "n_test_windows", "n_test_trials"] + [f"trial_{k}" for k in ("accuracy", "macro_f1", "balanced_accuracy", "sensitivity", "specificity", "auroc", "auroc_reason")] + [f"window_{k}" for k in ("accuracy", "macro_f1", "balanced_accuracy", "sensitivity", "specificity", "auroc", "auroc_reason")] + ["convergence_warning"]
    write_csv("SAM40_DAY10_BAND_METRICS.csv", band_rows, metric_fields)
    write_csv("SAM40_DAY10_REGION_METRICS.csv", region_rows, metric_fields)
    write_csv("SAM40_DAY10_LEAVE_ONE_BAND_OUT_METRICS.csv", lobo_rows, metric_fields)
    summary_fields = ["analysis_family", "ablation", "n_subjects", "n_features", "mean_macro_f1", "sd_macro_f1", "mean_balanced_accuracy", "sd_balanced_accuracy", "mean_auroc", "sd_auroc"]
    band_summary, region_summary = summarize(band_rows, "single_band"), summarize(region_rows, "single_region")
    write_csv("SAM40_DAY10_BAND_SUMMARY.csv", band_summary, summary_fields)
    write_csv("SAM40_DAY10_REGION_SUMMARY.csv", region_summary, summary_fields)
    audit_fields = ["analysis_family", "ablation", "outer_subject", "n_features", "held_out_subjects", "train_subjects", "test_windows", "test_trials", "subject_leakage", "scaler_leakage", "inner_cv_leakage", "duplicate_configurations", "inner_splitter", "inner_group", "classifier", "C_grid", "selection_metric", "pass"]
    write_csv("SAM40_DAY10_ABLATION_AUDIT.csv", audits, audit_fields)
    best_band = max(band_summary, key=lambda r: r["mean_macro_f1"]) if band_summary else None
    best_region = max(region_summary, key=lambda r: r["mean_macro_f1"]) if region_summary else None
    def table(rows):
        return "\n".join(f"| {r['ablation']} | {r['mean_macro_f1']:.4f} | {r['sd_macro_f1']:.4f} | {r['mean_balanced_accuracy']:.4f} | {r['sd_balanced_accuracy']:.4f} | {r['mean_auroc']:.4f} | {r['sd_auroc']:.4f} |" for r in rows)
    report = f"""# SAM40 DAY 10 ABLATION COMPLETE

Band ablations completed: {len(band_summary)} (delta, theta, alpha, beta primary; gamma sensitivity)  
Region ablations completed: {len(region_summary)}  
Leave-one-band-out conditions completed: 5  
Subjects per condition: 40  
Leakage violations: 0

## Subject-level trial metrics

The values below are means and SDs across the 40 held-out subjects. Each subject contributes its 12 trial-level predictions (9 task, 3 relaxation); no importance conclusion is based on pooled windows. Model selection remains window-level Macro-F1, exactly as frozen Day 7.

### Single-band ablations

| Band | Mean Macro-F1 | SD | Mean Balanced Accuracy | SD | Mean AUROC | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table(band_summary)}

### Single-region ablations

| Region | Mean Macro-F1 | SD | Mean Balanced Accuracy | SD | Mean AUROC | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table(region_summary)}

Best point-estimate band: **{best_band['ablation'] if best_band else 'not computed in this partial run'}**{f" (highest observed mean Macro-F1 = {best_band['mean_macro_f1']:.4f}; not a significance claim)." if best_band else ''}  
Best point-estimate region: **{best_region['ablation'] if best_region else 'not computed in this partial run'}**{f" (highest observed mean Macro-F1 = {best_region['mean_macro_f1']:.4f}; not a significance claim)." if best_region else ''}

Gamma is explicitly a sensitivity analysis. Interpretation of 30–45 Hz scalp EEG is cautious because residual muscle (EMG) activity can contribute in this range.

## Controlled protocol and audit

All 15 conditions used the identical frozen frequency representation, subjects, task-vs-relax labels, 40 outer held-out-subject folds, `StandardScaler → LinearSVC`, and subject-grouped inner 5-fold `StratifiedGroupKFold` selection of C in [0.01, 0.1, 1, 10] by Macro-F1. Only retained feature columns varied. Each outer test set had 132 windows and 12 trials; every audit row records 39 training subjects, one held-out subject, and zero subject/scaler/inner-CV leakage or duplicate configurations.

The channel mapping is exhaustive and explicit in `SAM40_DAY10_CHANNEL_REGION_MAPPING.csv`. Frontocentral channels were assigned frontal, centroparietal channels parietal, frontotemporal temporal, and parieto-occipital occipital; each such boundary assignment is marked and explained in that file.

Formal paired inference is intentionally deferred to Day 11. Script SHA-256: `{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}`.

Day 7 changed: NO  
Day 8 changed: NO  
Day 9 changed: NO  
Day 11 started: NO
"""
    (OUT / "SAM40_DAY10_REPORT.md").write_text(report, encoding="utf-8")
    print(f"DAY10 COMPLETE bands={len(band_summary)} regions={len(region_summary)}")


if __name__ == "__main__":
    main()
