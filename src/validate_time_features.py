"""Build Day-3 raw time features from the exact Day-2 window index; no classifier or scaler."""
from __future__ import annotations
import csv,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from config import PROJECT_ROOT,PIPELINE_OUTPUT_DIR
from data_loader import discover_raw_trials,load_trial
from preprocessing import design_filter,filter_trial
from segmentation import extract_window
from time_features import extract_time_features,FEATURES
from feature_io import write_csv,time_schema,save_feature_npz
from feature_qc import feature_qc_rows
from subject_variability import subject_variability_rows

OUT=PROJECT_ROOT/'representation_outputs'/'time_domain'

def read_metadata():
    with (PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_METADATA.csv').open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def validate_metadata(rows):
    req={'window_id','subject_id','task','trial','task_label','rating','rating_available','source_file','start_sample','end_sample'}
    if not rows or not req <= set(rows[0]): raise ValueError('Day-2 metadata is incomplete')
    if len({r['window_id'] for r in rows}) != len(rows): raise ValueError('Non-unique Day-2 window_id')

def trial_map():
    return {r.source_path.relative_to(PROJECT_ROOT).as_posix():r for r in discover_raw_trials()}

def window_from_row(row, trials, sos):
    record=trials[row['source_file']]
    raw=load_trial(record); filtered=filter_trial(raw,sos)
    return extract_window(filtered,int(row['start_sample']),int(row['end_sample']))

def build_matrix(rows):
    trials=trial_map(); sos=design_filter(); grouped=defaultdict(list)
    for i,row in enumerate(rows): grouped[row['source_file']].append((i,row))
    x=np.empty((len(rows),32*len(FEATURES)),dtype=np.float64)
    for source,items in grouped.items():
        record=trials.get(source)
        if record is None: raise ValueError(f'Metadata source is not a raw trial: {source}')
        filtered=filter_trial(load_trial(record),sos)
        for i,row in items:
            x[i]=extract_time_features(extract_window(filtered,int(row['start_sample']),int(row['end_sample'])))
    return x,trials,sos

def descriptive_rows(x,metadata,schema):
    labels=np.array([int(r['task_label']) for r in metadata]); rows=[]
    for label,name in [(0,'Relaxation'),(1,'Cognitive')]:
        for j,s in enumerate(schema): rows.append({"task_label":label,"task_group":name,"feature_index":j,"channel_index":s['channel_index'],"channel":s['channel_name_if_available'],"feature_name":s['feature_name'],"n_windows":int((labels==label).sum()),"mean":float(np.mean(x[labels==label,j])),"std":float(np.std(x[labels==label,j]))})
    return rows

def reproducibility_rows(rows,trials,sos):
    rng=np.random.default_rng(20261013); chosen=[]
    for subject in [1,9,17,25,33]:
        candidates=[r for r in rows if int(r['subject_id'])==subject]
        for idx in rng.choice(len(candidates),size=3,replace=False): chosen.append(candidates[int(idx)])
    out=[]
    for row in chosen:
        a=extract_time_features(window_from_row(row,trials,sos)); b=extract_time_features(window_from_row(row,trials,sos))
        d=float(np.max(np.abs(a-b)))
        out.append({'window_id':row['window_id'],'subject_id':row['subject_id'],'max_absolute_difference':d,'tolerance':1e-12,'status':'PASS' if d<=1e-12 else 'FAIL'})
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    metadata=read_metadata(); validate_metadata(metadata)
    x,trials,sos=build_matrix(metadata); schema=time_schema(); qc=feature_qc_rows(x,schema)
    index=[{k:r[k] for k in ['window_id','subject_id','task','trial','task_label','rating','rating_available','source_file']} for r in metadata]
    repro=reproducibility_rows(metadata,trials,sos); desc=descriptive_rows(x,metadata,schema); subj=subject_variability_rows(x,metadata,schema)
    write_csv(OUT/'SAM40_TIME_FEATURE_SCHEMA.csv',schema); write_csv(OUT/'SAM40_TIME_FEATURE_INDEX.csv',index); write_csv(OUT/'SAM40_TIME_FEATURE_QC.csv',qc); write_csv(OUT/'SAM40_TIME_FEATURE_REPRODUCIBILITY.csv',repro); write_csv(OUT/'SAM40_TIME_FEATURE_DESCRIPTIVE.csv',desc); write_csv(OUT/'SAM40_TIME_SUBJECT_VARIABILITY.csv',subj); save_feature_npz(OUT/'SAM40_TIME_FEATURES.npz',x,[r['window_id'] for r in metadata])
    duplicate=sum(r['duplicate_of_feature_index']!='' for r in qc); constants=sum(bool(r['constant_flag']) for r in qc); near=sum(bool(r['near_constant_flag']) for r in qc)
    assertions={'n_windows':len(metadata)==5280,'n_channels':all(s['channel_index'] in range(1,33) for s in schema),'n_features_per_channel':len(FEATURES)==18,'total_feature_dimension':x.shape[1]==576,'feature_rows':x.shape[0]==5280,'window_id_unique':len({r['window_id'] for r in metadata})==5280,'metadata_alignment_errors':len(index)==x.shape[0] and [r['window_id'] for r in metadata]==[r['window_id'] for r in index],'nan_feature_values':not np.isnan(x).any(),'inf_feature_values':not np.isinf(x).any(),'duplicate_columns':duplicate==0,'reproducibility_check':all(r['status']=='PASS' for r in repro)}
    if not all(assertions.values()): raise AssertionError(assertions)
    frac=np.array([float(r['between_variance_fraction']) for r in subj]); high=int((frac>0.5).sum())
    report=f'''# SAM40 Time-Domain Representation Report

## 1. Objective

This fixed, interpretable time-domain representation is for a later controlled comparison with spectral and time-frequency representations. No classifier, feature selection, PCA, or global feature normalization was performed.

## 2. Input Windows

The build uses the exact {len(metadata)} Day-2 `window_id` records, source files, start/end samples, and trial IDs. It reconstructs each segment by applying the same trial-local Day-2 filter and slicing the Day-2 bounds; it does not re-window or alter segmentation.

## 3. Time-Domain Feature Definitions

For every one of 32 generic channels it computes 18 prespecified features: 10 amplitude/statistical, skewness and Fisher kurtosis, Hjorth Mobility/Complexity, zero-crossing rate, line length, and two first-difference features. Hjorth Activity was excluded because it is mathematically identical to signal variance, which was already explicitly represented. This exclusion was defined before downstream predictive evaluation and therefore does not constitute performance-driven feature selection. Definitions, units and zero-variance safeguards are in `SAM40_TIME_FEATURE_SCHEMA.csv`. Zero crossing is a change between non-negative (`>=0`, including exact zero) and negative successive samples.

## 4. Feature Dimensionality

Feature vectors are channel-major: 32 × 18 = {x.shape[1]} raw numerical dimensions. The NPZ contains `X` only plus its `window_id`; CSV metadata remains separate in the aligned index.

## 5. Numerical Quality Control

NaN values: {int(np.isnan(x).sum())}; Inf values: {int(np.isinf(x).sum())}; constant features: {constants}; near-constant features: {near}; exact duplicate columns: {duplicate}. The QC file records each feature's range, moments, uniqueness, numerical flags and exact duplicate relation. No complete duplicate columns remain.

## 6. Reproducibility

Fifteen deterministic checks (five subjects × three windows) recomputed features from independently reloaded/re-filtered windows. Maximum absolute difference is recorded per row in `SAM40_TIME_FEATURE_REPRODUCIBILITY.csv`; all checks passed at 1e-12 tolerance.

## 7. Descriptive Task Differences

`SAM40_TIME_FEATURE_DESCRIPTIVE.csv` provides univariate window-level mean/SD by conventional task label. It is a numerical sanity table only: overlapping windows are correlated and no inferential test, selection, or feature pruning was conducted.

## 8. Subject Variability

For RMS, variance, Hjorth Mobility, Hjorth Complexity and line length, per-channel descriptive decompositions separate variance of subject means from mean within-subject window variance. {high}/{len(subj)} feature-channel rows have a between-subject variance fraction above 0.5. This indicates subject-dependent scale/pattern variation in at least part of the representation, but is exploratory, not an ICC or inferential conclusion; windows are repeated measurements within each subject.

## 9. Leakage Considerations

No label, rating, subject hold-out identity, or classification result controlled the fixed feature list. Values are raw/unscaled. In later LOSO folds, fit scaler/PCA/any selector on training subjects only and transform held-out data; aggregate rating predictions to `trial_id`.

## 10. Limitations

Feature values use generic channel IDs because local trial MAT files do not encode a reliable channel-name mapping. The task baseline retains cognitive/visual/motor confounding. Raw representation dimensions differ from the future frequency representation by design; any PCA/dimensionality control belongs inside the training portion of each LOSO fold.

## 11. Final Decision

**PASS WITH WARNINGS.** The time-domain representation is ready for controlled LOSO comparison, subject to the existing subject-first split, train-only normalization/dimensionality reduction, identical Day-2 windows across representations, and explicit handling of the documented intentional duplicate dimensions.
'''
    (OUT/'SAM40_TIME_REPRESENTATION_REPORT.md').write_text(report,encoding='utf-8')
    print('SAM40 DAY 3 TIME REPRESENTATION COMPLETE')
    print(f'Windows: {len(metadata)}\nChannels: 32\nFeatures/channel: {len(FEATURES)}\nTotal dimensions: {x.shape[1]}')
    print(f'NaN: {int(np.isnan(x).sum())}\nInf: {int(np.isinf(x).sum())}\nConstant features: {constants}')
    print(f'Reproducibility: PASS ({len(repro)} checks)\nMetadata alignment: PASS')
    print(f'Subject variability: {high}/{len(subj)} representative feature-channel rows have between-subject variance fraction > 0.5 (descriptive only).')
    print('Decision: PASS WITH WARNINGS')
    print(f'Outputs: {OUT}')

if __name__=='__main__': main()
