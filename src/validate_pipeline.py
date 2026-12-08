"""Day-2 build: filter each raw trial locally, generate only window/QC metadata and split manifests."""
from __future__ import annotations
import csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from config import *
from data_loader import discover_raw_trials,load_trial
from preprocessing import design_filter,filter_parameters,filter_trial
from segmentation import window_bounds,extract_window
from metadata import rating_lookup,metadata_row
from loso_split import make_loso_audit

def write_csv(path:Path,rows:list[dict]):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []); w.writeheader(); w.writerows(rows)

def quality(window:np.ndarray,row:dict)->dict:
    nan=int(np.isnan(window).sum()); inf=int(np.isinf(window).sum())
    variances=np.var(window,axis=1); flags=[]
    if nan: flags.append('NAN')
    if inf: flags.append('INF')
    if np.any(variances==0): flags.append('ZERO_VARIANCE')
    finite=window[np.isfinite(window)]; maxabs=float(np.max(np.abs(finite))) if finite.size else float('nan')
    if finite.size and maxabs>EXTREME_ABS_THRESHOLD: flags.append('EXTREME_VALUE')
    return {"window_id":row["window_id"],"trial_id":row["trial_id"],"subject_id":row["subject_id"],"task":row["task"],"trial":row["trial"],"window_index":row["window_index"],"source_file":row["source_file"],"shape":str(tuple(window.shape)),"nan_count":nan,"inf_count":inf,"zero_variance_channels":"|".join(str(i+1) for i,v in enumerate(variances) if v==0),"channel_variance_min":float(np.min(variances)),"channel_variance_median":float(np.median(variances)),"channel_variance_max":float(np.max(variances)),"max_abs_value":maxabs,"quality_flag":"|".join(flags) if flags else "OK"}

def main():
    PIPELINE_OUTPUT_DIR.mkdir(exist_ok=True)
    trials=discover_raw_trials(); ratings=rating_lookup(); sos=design_filter(); rows=[]; qc=[]; trial_summary=[]
    for record in trials:
        raw=load_trial(record)
        filtered=filter_trial(raw,sos)  # deliberately trial-local; never persisted as a duplicate dataset
        bounds=window_bounds(raw.shape[1])
        trial_summary.append({"subject_id":record.subject_id,"task":record.task,"trial":record.trial,"source_file":record.source_path.relative_to(PROJECT_ROOT).as_posix(),"input_shape":str(tuple(raw.shape)),"filter_output_shape":str(tuple(filtered.shape)),"n_windows":len(bounds),"window_shape":f"({N_CHANNELS}, {WINDOW_SAMPLES})"})
        for wi,(start,end) in enumerate(bounds,1):
            row=metadata_row(record,wi,start,end,ratings); win=extract_window(filtered,start,end)
            rows.append(row); qc.append(quality(win,row))
    split=make_loso_audit(rows)
    write_csv(PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_METADATA.csv',rows)
    write_csv(PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_QC.csv',qc)
    write_csv(PIPELINE_OUTPUT_DIR/'SAM40_LOSO_SPLIT_AUDIT.csv',split)
    write_csv(PIPELINE_OUTPUT_DIR/'SAM40_SEGMENTATION_SUMMARY.csv',trial_summary)
    filter_manifest=filter_parameters() | {"sos_coefficients":sos.tolist()}
    (PIPELINE_OUTPUT_DIR/'SAM40_FILTER_PARAMETERS.json').write_text(json.dumps(filter_manifest,indent=2)+"\n",encoding='utf-8')
    c=Counter(r['task'] for r in rows); bysub=Counter(r['subject_id'] for r in rows); flags=Counter(x['quality_flag'] for x in qc)
    assertions={"subjects":len({r.subject_id for r in trials})==40,"raw_trials":len(trials)==480,"windows_per_trial":set(x['n_windows'] for x in trial_summary)=={11},"total_windows":len(rows)==5280,"windows_per_subject":set(bysub.values())=={132},"relax_windows":c['Relaxation']==1320,"cognitive_windows":sum(c[t] for t in c if t!='Relaxation')==3960,"window_shape":set(x['shape'] for x in qc)=={'(32, 512)'},"subject_leakage":sum(x['subject_leakage'] for x in split)==0,"trial_leakage":sum(x['trial_leakage'] for x in split)==0,"source_file_leakage":sum(x['source_file_leakage'] for x in split)==0}
    if not all(assertions.values()): raise AssertionError(assertions)
    report=f'''# SAM40 Preprocessing and Segmentation Report

## 1. Input Dataset

Primary source: `Data/raw_data` only. The build read {len(trials)} raw trials from 40 subjects (four conditions × three trials). `filtered_data` was not read or merged. No EEG matrices were written to CSV or persisted as a duplicate window dataset.

## 2. Filtering

Each trial independently received a reproducible 1–45 Hz, order-{FILTER_ORDER} Butterworth band-pass in second-order sections using zero-phase `sosfiltfilt`. Parameters are stored in `SAM40_FILTER_PARAMETERS.json`. The filter has no cross-trial, cross-subject, or data-statistic fit. No notch filter was added: Day 1 did not establish a dataset-wide line-noise requirement; it remains a prespecified sensitivity-analysis candidate only.

## 3. Segmentation

Window/stride are read only from `src/config.py`: {WINDOW_SECONDS:g} s/{STRIDE_SECONDS:g} s = {WINDOW_SAMPLES}/{STRIDE_SAMPLES} samples at FS={FS}. Code verified 11 bounds per actual 3200-sample trial, each `(32, 512)`. Segmentation functions operate after records have a subject identity; future fold code must assign subjects/trials before it requests/extracts windows.

## 4. Window Counts

Actual counts: {len(rows)} total; Relaxation {c['Relaxation']}; cognitive {sum(c[t] for t in c if t!='Relaxation')}; {set(bysub.values()).pop()} per subject. This verifies 480 × 11 = 5280 and the 1:3 task-label imbalance.

## 5. Metadata Design

Every window has a stable `window_id`, `trial_id`, subject/task/trial, bounds, task label, rating status/value, and raw source filename. The same ID and bounds permit all three future representations to retrieve the exact same filtered signal segment on demand.

## 6. Task Labels

Relaxation=0; Mental Arithmetic/Stroop/Mirror Image Recognition=1. Original task strings are retained. This is a conventional task contrast, not proof of a pure stress label.

## 7. Rating Handling

The metadata retains 360 cognitive ratings (1–10) and leaves all 120 Relaxation trials blank with `rating_available=False`; no relaxation rating was fabricated. Rating analyses must aggregate the 11 window-level outputs back to `trial_id`, so 3,960 windows are not treated as independent subjective ratings.

## 8. LOSO Split Verification

40 folds were constructed with exactly one test subject and 39 train subjects. The audit reports zero subject, source-file, trial, and window identity overlap in every fold.

## 9. Normalization Strategy

`TrainFoldChannelZNormalizer` exposes `fit(train_data)` and `transform(data)`. In each LOSO fold fit it on training subjects only, then transform train/test separately. Never calculate global all-subject mean/std. Per-window normalization is not the default because it can remove informative amplitude structure; if used, it must be an explicitly separate sensitivity analysis.

## 10. Quality Control

All generated windows were inspected for shape, NaN, Inf, zero channel variance, per-channel variance summaries, extreme amplitude, and provenance. QC flag totals: {dict(flags)}. Flags are recorded, never silently removed.

## 11. Leakage Audit

The implementation contains no random window split. It preserves trial identity and has a subject-first LOSO manifest. Overlapping windows remain within their assigned subject/trial split. Raw and filtered dataset layers are not combined.

## 12. Final Pipeline Decision

**PASS WITH WARNINGS.** The dataset is ready for a controlled Time vs Frequency vs Time-Frequency experiment, provided every representation uses these exact IDs/bounds, the same subject-first LOSO folds, train-only preprocessing fit, and trial-level aggregation for rating outcomes. The principal remaining methodological warning is task/cognitive confounding in the task-based stress baseline.
'''
    (PIPELINE_OUTPUT_DIR/'SAM40_PREPROCESSING_REPORT.md').write_text(report,encoding='utf-8')
    print('SAM40 DAY 2 PIPELINE COMPLETE')
    print('Assertions:', ', '.join(k for k,v in assertions.items() if v))
    print(f'Windows: {len(rows)}; QC: {dict(flags)}; LOSO folds: {len(split)}')

if __name__=='__main__': main()
