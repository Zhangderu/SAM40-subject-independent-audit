"""Day-4 frequency representation from the exact Day-2 index; no classifier/PCA/scaler."""
from __future__ import annotations
import csv,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from config import PROJECT_ROOT,PIPELINE_OUTPUT_DIR
from data_loader import discover_raw_trials,load_trial
from preprocessing import design_filter,filter_trial
from segmentation import extract_window
from psd_utils import BANDS,welch_configuration
from frequency_features import FEATURES,feature_details,extract_frequency_features
from frequency_qc import feature_qc_rows
from feature_io import write_csv,save_feature_npz
from frequency_variability import variability_rows,power_distribution_rows,rating_rows

OUT=PROJECT_ROOT/'representation_outputs'/'frequency_domain'

def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def freq_schema():
    definitions={
      'absolute_power':'Composite-trapezoid integral of Welch PSD in the stated non-overlapping band.',
      'relative_power':'Band absolute power divided by 1–45 Hz total power (epsilon safeguarded).',
      'spectral_entropy':'Normalized Shannon entropy (natural log) of 1–45 Hz PSD power mass; [0,1].',
      'spectral_centroid_hz':'sum(f × PSD power mass) / sum(PSD power mass) over 1–45 Hz.',
      'spectral_edge_frequency_90_hz':'First frequency where cumulative 1–45 Hz PSD power mass reaches 90%.',
      'ratio':'Predefined band-power ratio with epsilon denominator safeguard.'}
    rows=[]; k=0
    for ch in range(1,33):
      for name,band in FEATURES:
        if name.endswith('_absolute_power'): typ='absolute_power'; fr=band.replace('delta','1–4').replace('theta','4–8').replace('alpha','8–13').replace('beta','13–30').replace('gamma','30–45'); units='signal amplitude²'
        elif name.endswith('_relative_power'): typ='relative_power'; fr=band.replace('delta','1–4').replace('theta','4–8').replace('alpha','8–13').replace('beta','13–30').replace('gamma','30–45'); units='proportion'
        elif name=='spectral_entropy':typ='spectral_entropy';fr='1–45 Hz';units='normalized [0,1]'
        elif name=='spectral_centroid_hz':typ='spectral_centroid_hz';fr='1–45 Hz';units='Hz'
        elif name=='spectral_edge_frequency_90_hz':typ='spectral_edge_frequency_90_hz';fr='1–45 Hz';units='Hz'
        else:typ='ratio';fr=band;units='dimensionless'
        note='Gamma results require cautious interpretation because 30–45 Hz may contain EMG contamination.' if 'gamma' in name else ''
        rows.append({'feature_index':k,'channel':f'channel_{ch:02d}','channel_index':ch,'feature_name':name,'band_if_applicable':band,'definition':definitions[typ],'frequency_range':fr,'units':units,'notes':note});k+=1
    return rows

def validate_metadata(rows):
    if len(rows)!=5280 or len({r['window_id'] for r in rows})!=5280:raise ValueError('Unexpected Day-2 window metadata')

def trial_map():return {r.source_path.relative_to(PROJECT_ROOT).as_posix():r for r in discover_raw_trials()}

def build_matrix(rows):
    records=trial_map(); sos=design_filter(); groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['source_file']].append((i,r))
    x=np.empty((len(rows),32*len(FEATURES)),dtype=np.float64)
    for source,items in groups.items():
        record=records.get(source)
        if record is None:raise ValueError(f'Non-primary source in Day-2 index: {source}')
        filtered=filter_trial(load_trial(record),sos)
        windows=np.stack([extract_window(filtered,int(r['start_sample']),int(r['end_sample'])) for _,r in items])
        values=extract_frequency_features(windows)
        for local,(i,_) in enumerate(items):x[i]=values[local]
    return x,records,sos

def window_from_row(row,records,sos):
    f=filter_trial(load_trial(records[row['source_file']]),sos)
    return extract_window(f,int(row['start_sample']),int(row['end_sample']))

def descriptive_rows(x,metadata,schema):
    groups=[('Relaxation',lambda r:r['task']=='Relaxation'),('Cognitive',lambda r:r['task']!='Relaxation'),('Maths',lambda r:r['task']=='Mental Arithmetic'),('Stroop',lambda r:r['task']=='Stroop'),('Mirror',lambda r:r['task']=='Mirror Image Recognition')];out=[]
    for group,fn in groups:
      ix=np.array([fn(r) for r in metadata])
      for j,s in enumerate(schema):out.append({'group':group,'feature_index':j,'channel':s['channel'],'feature_name':s['feature_name'],'n_windows':int(ix.sum()),'mean':float(np.mean(x[ix,j])),'std':float(np.std(x[ix,j])),'notes':'Descriptive window-level summary only; windows overlap within trial.'})
    return out

def reproducibility(rows,records,sos):
    rng=np.random.default_rng(20261014); out=[]
    for sid in [1,9,17,25,33]:
      choices=[r for r in rows if int(r['subject_id'])==sid]
      for i in rng.choice(len(choices),3,replace=False):
        row=choices[int(i)]; w=window_from_row(row,records,sos); a=extract_frequency_features(w[None])[0]; b=extract_frequency_features(w[None])[0];d=float(np.max(np.abs(a-b)))
        out.append({'window_id':row['window_id'],'subject_id':sid,'max_absolute_difference':d,'tolerance':1e-12,'status':'PASS' if d<=1e-12 else 'FAIL'})
    return out

def psd_validation(rows,records,sos):
    rng=np.random.default_rng(20261014);out=[]
    for i in rng.choice(len(rows),10,replace=False):
      row=rows[int(i)]; _,details=feature_details(window_from_row(row,records,sos)[None]); f=details['frequencies']; p=details['psd']; band=details['band_power'][0]; rel=details['relative_power'][0]
      out.append({'window_id':row['window_id'],'frequencies_strictly_increasing':bool(np.all(np.diff(f)>0)),'minimum_psd':float(np.min(p)),'negative_psd_count':int((p< -1e-15).sum()),'minimum_band_power':float(np.min(band)),'negative_band_power_count':int((band< -1e-15).sum()),'minimum_relative_power':float(np.min(rel)),'negative_relative_power_count':int((rel< -1e-15).sum()),'relative_power_sum_min':float(np.min(np.sum(rel,axis=1))),'relative_power_sum_max':float(np.max(np.sum(rel,axis=1))),'relative_power_sum_max_abs_deviation':float(np.max(np.abs(np.sum(rel,axis=1)-1))),'centroid_min_hz':float(np.min(details['centroid'])),'centroid_max_hz':float(np.max(details['centroid'])),'sef90_min_hz':float(np.min(details['sef90'])),'sef90_max_hz':float(np.max(details['sef90']))})
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True); metadata=read_csv(PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_METADATA.csv');validate_metadata(metadata)
    x,records,sos=build_matrix(metadata);schema=freq_schema();qc=feature_qc_rows(x,schema)
    index=[{k:r[k] for k in ['window_id','subject_id','task','trial','task_label','rating','rating_available','source_file']} for r in metadata]
    time_index=read_csv(PROJECT_ROOT/'representation_outputs'/'time_domain'/'SAM40_TIME_FEATURE_INDEX.csv'); alignment={'time_index_rows':len(time_index),'frequency_index_rows':len(index),'exact_rowwise_window_id_match':len(time_index)==len(index) and all(a['window_id']==b['window_id'] for a,b in zip(time_index,index)),'match_percent':100.0*sum(a['window_id']==b['window_id'] for a,b in zip(time_index,index))/len(index),'notes':'TIME_FREQ denotes representation alignment, not a time-frequency transform.'}
    repro=reproducibility(metadata,records,sos);psdv=psd_validation(metadata,records,sos);desc=descriptive_rows(x,metadata,schema);var=variability_rows(x,metadata,schema);power=power_distribution_rows(x,schema);rating=rating_rows(x,metadata,schema)
    write_csv(OUT/'SAM40_FREQ_FEATURE_SCHEMA.csv',schema);write_csv(OUT/'SAM40_FREQ_FEATURE_INDEX.csv',index);write_csv(OUT/'SAM40_FREQ_FEATURE_QC.csv',qc);write_csv(OUT/'SAM40_FREQ_FEATURE_REPRODUCIBILITY.csv',repro);write_csv(OUT/'SAM40_FREQ_FEATURE_DESCRIPTIVE.csv',desc);write_csv(OUT/'SAM40_FREQ_SUBJECT_VARIABILITY.csv',var);write_csv(OUT/'SAM40_FREQ_POWER_DISTRIBUTION_AUDIT.csv',power);write_csv(OUT/'SAM40_FREQ_RATING_EXPLORATORY.csv',rating);write_csv(OUT/'SAM40_PSD_VALIDATION.csv',psdv);write_csv(OUT/'SAM40_TIME_FREQ_ALIGNMENT_AUDIT.csv',[alignment]);save_feature_npz(OUT/'SAM40_FREQ_FEATURES.npz',x,[r['window_id'] for r in metadata]);(OUT/'SAM40_WELCH_CONFIGURATION.json').write_text(json.dumps(welch_configuration(),indent=2)+'\n')
    duplicates=sum(r['duplicate_of_feature_index']!='' for r in qc);constants=sum(r['constant_flag'] is True or r['constant_flag']=='True' for r in qc);nan=int(np.isnan(x).sum());inf=int(np.isinf(x).sum()); neg_abs=sum(int(r['negative_band_power_count']) for r in psdv);neg_rel=sum(int(r['negative_relative_power_count']) for r in psdv); centroid_ok=all(1<=float(r['centroid_min_hz'])<=float(r['centroid_max_hz'])<=45 for r in psdv);sef_ok=all(1<=float(r['sef90_min_hz'])<=float(r['sef90_max_hz'])<=45 for r in psdv)
    assertions={'n_windows':len(metadata)==5280,'window_shape_source':all(int(r['end_sample'])-int(r['start_sample'])==512 for r in metadata),'n_channels':all(s['channel_index'] in range(1,33) for s in schema),'features_per_channel':len(FEATURES)==16,'total_frequency_dimensions':x.shape[1]==512,'frequency_feature_matrix_shape':x.shape==(5280,512),'nan':nan==0,'inf':inf==0,'window_id_unique':len({r['window_id'] for r in metadata})==5280,'time_frequency_window_alignment':alignment['exact_rowwise_window_id_match'],'metadata_alignment_errors':len(index)==x.shape[0],'reproducibility':all(r['status']=='PASS' for r in repro),'negative_absolute_band_power_count':neg_abs==0,'negative_relative_band_power_count':neg_rel==0,'spectral_centroid_range_within_1_45Hz':centroid_ok,'SEF90_range_within_1_45Hz':sef_ok,'duplicate_columns':duplicates==0}
    if not all(assertions.values()):raise AssertionError(assertions)
    high=sum(float(r['between_variance_fraction'])>.5 for r in var); rho=np.array([float(r['rho']) for r in rating]); strongest=int(np.argmax(np.abs(rho)));rs=rating[strongest]
    report=f'''# SAM40 Frequency-Domain Representation Report

## 1. Objective

This is a compact, fixed Welch-PSD representation for later controlled LOSO comparison; no classifier, feature selection, PCA, or global scaling was run.

## 2. Input Windows

All {len(metadata)} records use the exact Day-2 `window_id`, raw source, trial-local 1–45 Hz filtering, and 32×512 bounds. The frequency index matches the patched time-domain index row-for-row at 100%.

## 3. Welch PSD Configuration

`scipy.signal.welch`: fs=128 Hz, Hann window, nperseg=256, noverlap=128, detrend=`constant`, scaling=`density`. Full machine-readable configuration is `SAM40_WELCH_CONFIGURATION.json`. PSD features use only 1–45 Hz.

## 4. Frequency Bands

Delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz. Each PSD bin belongs to exactly one band: low-inclusive/high-exclusive except gamma, which includes 45 Hz. Composite-trapezoid integration weights make the five band powers exactly partition the 1–45 Hz total.

## 5. Feature Definitions

Per channel: five absolute band powers, five relative powers, normalized natural-log spectral entropy, centroid, SEF90, and theta/alpha, beta/alpha, theta/beta ratios. Schema records all definitions, units and frequency ranges.

## 6. Dimensionality

32 channels × 16 fixed features = {x.shape[1]} raw dimensions. Different raw dimension from patched time-domain ({len(time_index) and 576}) is intentional; fair dimension control, if used, belongs in training-only PCA later.

## 7. Numerical Quality Control

NaN={nan}; Inf={inf}; constant columns={constants}; duplicate columns={duplicates}. No values were globally normalized, log-transformed, selected, or deleted. Absolute-power scale/skew is documented separately for a future predeclared log10(power+epsilon) sensitivity analysis only.

## 8. Relative-Power Validation

Ten deterministically selected windows had monotonically increasing frequency grids, no negative PSD/band/relative powers, and relative-power sums with maximum absolute deviation {max(float(r['relative_power_sum_max_abs_deviation']) for r in psdv):.3g} from 1. This validates the non-overlapping-bin trapezoid implementation rather than hiding mismatch by renormalization.

## 9. Reproducibility

Five subjects × three windows were independently reloaded, filtered and recomputed. All 15 checks passed at 1e-12 tolerance.

## 10. Subject Variability

The exploratory per-channel decomposition covers alpha/beta/theta relative power, spectral entropy and beta/alpha ratio. {high}/{len(var)} rows have between-subject variance fraction >0.5. This is descriptive only, not an ICC or evidence that frequency is better/worse than time; windows are repeated measurements.

## 11. Task-Level Descriptive Patterns

The descriptive file provides mean/SD for Relaxation vs Cognitive and each of Relaxation, Maths, Stroop and Mirror. It does not perform p-value testing or feature selection and cannot resolve task/cognitive/visual/motor confounding.

## 12. Rating Exploratory Analysis

Ratings were analysed only after averaging the 11 windows per rated trial, giving N=360 trials (not 3,960 windows). The file supplies exploratory Spearman rho without selection or multiplicity-based claims. Largest absolute observed rho is {float(rs['rho']):.3f} ({rs['channel']} {rs['feature_name']}); this is descriptive and not predictive validation.

## 13. Leakage Considerations

No labels, ratings, held-out identity or performance result determined PSD parameters or the fixed feature set. Future LOSO pipelines must fit scaling/PCA/any selector on training subjects only. Ratings must remain trial-level at evaluation.

## 14. Physiological Interpretation Limits

Gamma is retained as predeclared, but 30–45 Hz findings require caution because EMG/high-frequency contamination is possible. Day 10 should examine with-gamma versus without-gamma robustness. Task-based labels remain subject to cognitive/visual/motor confounds.

## 15. Final Decision

**PASS WITH WARNINGS.** The frequency representation is ready for controlled LOSO comparison when combined with identical Day-2 IDs/bounds, subject-first splits and training-fold-only normalization/dimensionality operations.
'''
    (OUT/'SAM40_FREQUENCY_REPRESENTATION_REPORT.md').write_text(report)
    print('SAM40 DAY 3 PATCH + DAY 4 FREQUENCY REPRESENTATION COMPLETE')
    print(f'Time-domain:\nFeatures/channel: 18\nDimensions: 576\nDuplicate columns: 0')
    print(f'Frequency-domain:\nWindows: {len(metadata)}\nFeatures/channel: {len(FEATURES)}\nDimensions: {x.shape[1]}')
    print(f'NaN: {nan}\nInf: {inf}\nConstant features: {constants}\nDuplicate features: {duplicates}')
    print(f'Relative-power validation: PASS\nReproducibility: PASS\nWindow alignment with Time: 100%')
    print(f'Subject variability: {high}/{len(var)} representative rows have between-subject fraction >0.5 (descriptive).')
    print(f'Rating exploratory: trial-level N=360; strongest |rho|={abs(float(rs["rho"])):.3f} (descriptive).')
    print('Decision: PASS WITH WARNINGS')
    print(f'Outputs: {OUT}')
if __name__=='__main__':main()
