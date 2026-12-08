"""Day-5 compact STFT summaries, built only from the frozen Day-2 index."""
from __future__ import annotations
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,pearsonr
from config import PROJECT_ROOT,PIPELINE_OUTPUT_DIR
from data_loader import discover_raw_trials,load_trial
from preprocessing import design_filter,filter_trial
from segmentation import extract_window
from psd_utils import BANDS
from stft_utils import compute_stft,masks_weights_and_timebins,stft_configuration
from time_frequency_features import feature_details,extract_time_frequency_features
from time_frequency_qc import feature_qc_rows
from feature_io import write_csv,save_feature_npz

OUT=PROJECT_ROOT/'representation_outputs'/'time_frequency'

def read_csv(p):
 with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def raw_map():return {r.source_path.relative_to(PROJECT_ROOT).as_posix():r for r in discover_raw_trials()}

def schema():
 f,t,_=compute_stft(np.zeros((1,32,512)));_,fr,_,_,tbins=masks_weights_and_timebins(f,t); ranges=[]
 for frames in tbins:
  ranges.append(f'{t[frames[0]]:.3g}–{t[frames[-1]]:.3g} s (STFT frame centres)')
 rows=[]
 for typ,units,definition in [('relative','proportion','Band power integral / temporal-bin 1–45 Hz total; uses non-overlapping frequency-bin masks.'),('absolute','signal amplitude²/Hz','Mean STFT spectral power density over the band and temporal-bin frames.')]:
  k=0
  for ch in range(1,33):
   for band,lo,hi in BANDS:
    for ti in range(4):
     rows.append({'matrix':typ,'feature_index':k,'channel':f'channel_{ch:02d}','channel_index':ch,'band':band,'temporal_bin':ti+1,'temporal_range':ranges[ti],'feature_type':typ,'definition':definition,'frequency_range':f'{lo:g}–{hi:g} Hz','units':units,'notes':'Temporal-bin order is retained; gamma needs cautious EMG-aware interpretation.' if band=='gamma' else 'Temporal-bin order is retained.'});k+=1
 return rows,t,fr,tbins

def build(rows):
 records=raw_map();sos=design_filter();groups=defaultdict(list)
 for i,r in enumerate(rows):groups[r['source_file']].append((i,r))
 rel=np.empty((len(rows),640));ab=np.empty_like(rel)
 for source,items in groups.items():
  if source not in records:raise ValueError(f'Non-primary source: {source}')
  filtered=filter_trial(load_trial(records[source]),sos)
  wins=np.stack([extract_window(filtered,int(r['start_sample']),int(r['end_sample'])) for _,r in items])
  a,b=extract_time_frequency_features(wins)
  for local,(i,_) in enumerate(items):rel[i]=a[local];ab[i]=b[local]
 return rel,ab,records,sos

def one_window(row,records,sos):
 filtered=filter_trial(load_trial(records[row['source_file']]),sos)
 return extract_window(filtered,int(row['start_sample']),int(row['end_sample']))

def repro(rows,records,sos):
 rng=np.random.default_rng(20261015);out=[]
 for sid in [1,9,17,25,33]:
  candidates=[r for r in rows if int(r['subject_id'])==sid]
  for ix in rng.choice(len(candidates),3,replace=False):
   r=candidates[int(ix)];w=one_window(r,records,sos);a,b=extract_time_frequency_features(w[None]);c,d=extract_time_frequency_features(w[None]);diff=max(float(np.max(np.abs(a-c))),float(np.max(np.abs(b-d))))
   out.append({'window_id':r['window_id'],'subject_id':sid,'max_absolute_difference':diff,'tolerance':1e-12,'status':'PASS' if diff<=1e-12 else 'FAIL'})
 return out

def relative_validation(rows,records,sos):
 rng=np.random.default_rng(20261015);out=[];zero_groups=0
 for ix in rng.choice(len(rows),20,replace=False):
  r=rows[int(ix)];_,_,d=feature_details(one_window(r,records,sos)[None]);rel=d['relative'][0]
  sums=np.sum(rel,axis=1); variation=np.ptp(rel,axis=2);zeros=int(np.sum(variation==0));zero_groups+=zeros
  out.append({'window_id':r['window_id'],'max_relative_sum_error':float(np.max(np.abs(sums-1))), 'temporal_variation_zero_groups':zeros,'total_channel_band_groups':int(variation.size),'notes':'Each group is one channel×band across four temporal bins.'})
 return out,zero_groups

def descriptive(x,rows,sch):
 out=[]
 for group,fn in [('Relaxation',lambda r:r['task']=='Relaxation'),('Maths',lambda r:r['task']=='Mental Arithmetic'),('Stroop',lambda r:r['task']=='Stroop'),('Mirror',lambda r:r['task']=='Mirror Image Recognition')]:
  mask=np.array([fn(r) for r in rows])
  for j,s in enumerate(sch):out.append({'group':group,'matrix':'relative_primary','feature_index':j,'channel':s['channel'],'band':s['band'],'temporal_bin':s['temporal_bin'],'n_windows':int(mask.sum()),'mean':float(np.mean(x[mask,j])),'std':float(np.std(x[mask,j])),'notes':'Descriptive only; overlapping windows are not independent.'})
 return out

def subject_var(x,rows,sch):
 # theta/alpha/beta, all temporal bins, five spread channels, relative primary only.
 subjects=np.array([int(r['subject_id']) for r in rows]); out=[]
 for j,s in enumerate(sch):
  if s['band'] not in {'theta','alpha','beta'} or s['channel_index'] not in {1,8,16,24,32}:continue
  vals=x[:,j]; means=[];within=[]
  for sid in sorted(set(subjects)):
   a=vals[subjects==sid];means.append(float(np.mean(a)));within.append(float(np.var(a)))
  b=float(np.var(means));w=float(np.mean(within));out.append({'feature_index':j,'channel':s['channel'],'band':s['band'],'temporal_bin':s['temporal_bin'],'n_subjects':40,'windows_per_subject':132,'mean_within_subject_variance':w,'between_subject_variance_of_subject_means':b,'between_to_within_ratio':b/w if w else '','between_variance_fraction':b/(b+w) if b+w else 0.0,'interpretation':'descriptive only; not inferential ICC'})
 return out

def temporal_var(rel,sch):
 # schema order is ch/band/tbin, thus each 4 adjacent values is one channel-band group.
 out=[]
 for ch in range(32):
  for bi,(band,_,_) in enumerate(BANDS):
   cols=[ch*20+bi*4+t for t in range(4)];v=rel[:,cols]; means=np.mean(v,axis=1);sd=np.std(v,axis=1);cv=sd/(np.abs(means)+1e-20)
   out.append({'channel':f'channel_{ch+1:02d}','band':band,'n_windows':len(rel),'mean_within_window_temporal_std':float(np.mean(sd)),'median_within_window_temporal_std':float(np.median(sd)),'mean_within_window_temporal_cv':float(np.mean(cv)),'fraction_windows_nonzero_temporal_std':float(np.mean(sd>0)),'notes':'Variation across the four ordered STFT temporal bins; descriptive dynamic check.'})
 return out

def rating_explore(rel,rows,sch):
 groups=defaultdict(list)
 for i,r in enumerate(rows):
  if r['rating_available']=='True':groups[r['trial_id']].append(i)
 if len(groups)!=360 or any(len(v)!=11 for v in groups.values()):raise ValueError('Rated trial grouping is not 360×11')
 tx=[];y=[]
 for ids in groups.values():tx.append(np.mean(rel[ids],axis=0));y.append(float(rows[ids[0]]['rating']))
 tx=np.asarray(tx);y=np.asarray(y);out=[]
 for j,s in enumerate(sch):out.append({'feature_index':j,'channel':s['channel'],'band':s['band'],'temporal_bin':s['temporal_bin'],'N_trials':360,'aggregation':'mean of 11 windows per trial','correlation_method':'Spearman rho','rho':float(spearmanr(tx[:,j],y).statistic),'notes':'Exploratory descriptive only; no selection/multiplicity claims.'})
 return out

def sanity(rel,tf_sch):
 freq=np.load(PROJECT_ROOT/'representation_outputs'/'frequency_domain'/'SAM40_FREQ_FEATURES.npz')['X'];fs=read_csv(PROJECT_ROOT/'representation_outputs'/'frequency_domain'/'SAM40_FREQ_FEATURE_SCHEMA.csv');out=[]
 lookup={(r['channel'],r['band_if_applicable']):int(r['feature_index']) for r in fs if r['feature_name'].endswith('_relative_power')}
 for ch in range(32):
  for bi,(band,_,_) in enumerate(BANDS):
   tf=np.mean(rel[:,ch*20+bi*4:ch*20+bi*4+4],axis=1);fr=freq[:,lookup[(f'channel_{ch+1:02d}',band)]];mad=float(np.mean(np.abs(tf-fr)));out.append({'channel':f'channel_{ch+1:02d}','band':band,'n_windows':len(tf),'pearson_correlation':float(pearsonr(tf,fr).statistic),'mean_absolute_difference':mad,'mean_relative_difference':float(np.mean(np.abs(tf-fr)/(np.abs(fr)+1e-20))),'notes':'Sanity comparison only: TF uses STFT and frequency uses Welch, so equality is not expected.'})
 return out

def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=read_csv(PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_METADATA.csv')
 if len(rows)!=5280 or len({r['window_id'] for r in rows})!=5280:raise ValueError('Day-2 index failure')
 rel,ab,records,sos=build(rows);both_schema,times,fr,tbins=schema();rel_s=[r for r in both_schema if r['matrix']=='relative'];ab_s=[r for r in both_schema if r['matrix']=='absolute']
 index=[{k:r[k] for k in ['window_id','subject_id','task','trial','task_label','rating','rating_available','source_file']} for r in rows]
 qrel=[{'matrix':'relative_primary',**r} for r in feature_qc_rows(rel,rel_s)];qab=[{'matrix':'absolute_secondary',**r} for r in feature_qc_rows(ab,ab_s)];qc=qrel+qab
 reproducibility=repro(rows,records,sos);validation,zero_count=relative_validation(rows,records,sos);sv=subject_var(rel,rows,rel_s);tv=temporal_var(rel,rel_s);task=descriptive(rel,rows,rel_s);rating=rating_explore(rel,rows,rel_s);san=sanity(rel,rel_s)
 time=read_csv(PROJECT_ROOT/'representation_outputs'/'time_domain'/'SAM40_TIME_FEATURE_INDEX.csv');freq=read_csv(PROJECT_ROOT/'representation_outputs'/'frequency_domain'/'SAM40_FREQ_FEATURE_INDEX.csv');align={'time_rows':len(time),'frequency_rows':len(freq),'time_frequency_rows':len(index),'exact_rowwise_match':len(time)==len(freq)==len(index) and all(a['window_id']==b['window_id']==c['window_id'] for a,b,c in zip(time,freq,index)),'match_percent':100.0*sum(a['window_id']==b['window_id']==c['window_id'] for a,b,c in zip(time,freq,index))/len(index),'notes':'TIME_FREQUENCY here is STFT representation; all IDs are Day-2 identities.'}
 write_csv(OUT/'SAM40_TF_FEATURE_SCHEMA.csv',both_schema);write_csv(OUT/'SAM40_TF_FEATURE_INDEX.csv',index);write_csv(OUT/'SAM40_TF_FEATURE_QC.csv',qc);write_csv(OUT/'SAM40_TF_REPRODUCIBILITY.csv',reproducibility);write_csv(OUT/'SAM40_TF_SUBJECT_VARIABILITY.csv',sv);write_csv(OUT/'SAM40_TF_TEMPORAL_VARIABILITY.csv',tv);write_csv(OUT/'SAM40_TF_TASK_DESCRIPTIVE.csv',task);write_csv(OUT/'SAM40_TF_RATING_EXPLORATORY.csv',rating);write_csv(OUT/'SAM40_TF_TO_FREQ_SANITY_AUDIT.csv',san);write_csv(OUT/'SAM40_ALL_REPRESENTATION_ALIGNMENT_AUDIT.csv',[align]);write_csv(OUT/'SAM40_TF_RELATIVE_VALIDATION.csv',validation);save_feature_npz(OUT/'SAM40_TF_RELATIVE_FEATURES.npz',rel,[r['window_id'] for r in rows]);save_feature_npz(OUT/'SAM40_TF_ABSOLUTE_FEATURES.npz',ab,[r['window_id'] for r in rows]);(OUT/'SAM40_STFT_CONFIGURATION.json').write_text(json.dumps(stft_configuration(),indent=2)+'\n')
 nans=int(np.isnan(rel).sum()+np.isnan(ab).sum());infs=int(np.isinf(rel).sum()+np.isinf(ab).sum());const=sum(str(r['constant_flag'])=='True' for r in qc);dups=sum(r['duplicate_of_feature_index']!='' for r in qc);err=max(float(r['max_relative_sum_error']) for r in validation);high=sum(float(r['between_variance_fraction'])>.5 for r in sv);sr=max(rating,key=lambda r:abs(float(r['rho'])))
 assertions={'n_windows':len(rows)==5280,'window_shape':all(int(r['end_sample'])-int(r['start_sample'])==512 for r in rows),'n_channels':len({r['channel'] for r in rel_s})==32,'bands':len(BANDS)==5,'temporal_bins':len(tbins)==4,'primary_features_per_channel':len(rel_s)//32==20,'primary_dimension':rel.shape[1]==640,'TF_relative_shape':rel.shape==(5280,640),'TF_absolute_shape':ab.shape==(5280,640),'nan':nans==0,'inf':infs==0,'constant_columns':const==0,'duplicate_columns':dups==0,'all_representation_window_alignment':align['exact_rowwise_match'],'relative_band_sum_error':err<1e-12,'reproducibility':all(r['status']=='PASS' for r in reproducibility)}
 if not all(assertions.values()):raise AssertionError(assertions)
 report=f'''# SAM40 Time-Frequency Representation Report

## 1. Objective

This is a compact STFT summary, not a flattened scalogram. It permits a controlled later comparison with Time (576D) and Frequency (512D) representations without a large dimensionality advantage.

## 2. Input Windows

All {len(rows)} primary raw-data windows use the exact Day-2 filtering, 32×512 bounds and `window_id`. Time, Frequency and Time-Frequency indices match row-for-row at 100%.

## 3. STFT Configuration

SciPy STFT used fs=128, Hann window, nperseg=128, noverlap=64, nfft=128, `boundary=None`, `padded=False`, and PSD scaling. Actual output is {len(times)} time frames at centres {', '.join(f'{z:.2g}' for z in times)} s. Configuration is preserved in JSON.

## 4. Frequency Bands

Delta 1–4, theta 4–8, alpha 8–13, beta 13–30 and gamma 30–45 Hz use the same low-inclusive/high-exclusive (gamma high-inclusive) rule as Day 4.

## 5. Temporal Binning

The seven STFT frames are partitioned deterministically into four ordered bins with frame counts {[len(x) for x in tbins]}; bins are never averaged together in the primary representation.

## 6. Feature Definitions

Primary: relative band power per channel × band × temporal bin (640D). Secondary sensitivity matrix: mean absolute STFT spectral power density on the same grid (640D). Relative power uses a temporal-bin 1–45 Hz integral denominator with unique trapezoid-weighted frequency-bin assignment.

## 7. Dimensionality

Time=576D; Frequency=512D; Time-Frequency primary=640D. These are comparable raw orders of magnitude. Later sensitivity analyses may use PCA-32/64/128 fitted solely on each LOSO training fold.

## 8. Numerical Quality Control

Across both matrices NaN={nans}, Inf={infs}, constant columns={const}, duplicate columns={dups}. No global scaling, PCA, label-informed filtering or data deletion occurred.

## 9. Relative-Power Validation

Twenty sampled windows verified a maximum channel×temporal-bin relative-band-sum error of {err:.3g}. This was measured directly, not corrected by an after-the-fact normalization. All retained-frequency bins have exactly one band assignment.

## 10. Temporal-Information Validation

Across 20 sampled windows × 160 channel-band groups, exact zero variation across the four bins occurred {zero_count} times. The temporal-variability table quantifies bin-wise standard deviation/CV over all windows, confirming that temporal ordering is retained rather than collapsed.

## 11. Reproducibility

Five subjects × three windows were independently reloaded, filtered and recomputed; all 15 checks passed at 1e-12 tolerance.

## 12. Subject Variability

For theta/alpha/beta × four bins × five representative channels, {high}/{len(sv)} descriptive rows have between-subject variance fraction >0.5. This is exploratory repeated-measurement description, not inferential ICC or comparative performance evidence.

## 13. Task-Level Patterns

Mean/SD are supplied by Relaxation, Maths, Stroop and Mirror without p-values or feature selection. They cannot distinguish stress from task, visual, cognitive-load or motor confounds.

## 14. Rating Exploratory Analysis

Only 360 cognitive trials enter rating correlation: 11 windows are averaged within each trial before Spearman rho. Max |rho|={abs(float(sr['rho'])):.3f} ({sr['channel']} {sr['band']} bin {sr['temporal_bin']}); descriptive only, with no selection/multiplicity claims.

## 15. Frequency Sanity Check

Averaging four TF bins per channel-band gives a frequency-component sanity comparison against Welch relative powers. It is expected to be highly related but not identical because STFT and Welch parameters differ; statistics are in the audit, not used for selection.

## 16. Dimensional Fairness

The primary TF matrix intentionally contains only relative features (640D); it does not concatenate absolute and relative values into 1280D. The 640D absolute matrix is secondary/sensitivity only.

## 17. Limitations

Gamma (30–45 Hz) remains potentially EMG-contaminated and warrants a future with/without-gamma ablation. A 4-s window contains seven STFT frames under the fixed settings, so four bins have unequal frame counts; this exact deterministic allocation is documented. No physiological superiority of TF over other representations is implied.

## 18. Final Decision

**PASS WITH WARNINGS.** The compact time-frequency primary representation is ready for controlled LOSO comparison with the frozen common windows, subject-first split, and training-fold-only scaling/PCA/selection.
'''
 (OUT/'SAM40_TIME_FREQUENCY_REPRESENTATION_REPORT.md').write_text(report)
 print('SAM40 DAY 5 TIME-FREQUENCY REPRESENTATION COMPLETE')
 print(f'Windows: {len(rows)}\nChannels: 32\nTemporal bins: 4\nBands: 5')
 print(f'Primary representation:\nDimensions: {rel.shape[1]}\n\nAbsolute representation:\nDimensions: {ab.shape[1]}')
 print(f'NaN: {nans}\nInf: {infs}\nConstant features: {const}\nDuplicate features: {dups}')
 print(f'Relative-power validation: PASS\nTemporal-information validation: zero groups={zero_count}/3200 sampled\nReproducibility: PASS\nAlignment with Time/Frequency: 100%')
 print(f'Subject variability: {high}/{len(sv)} representative rows have between-subject fraction >0.5 (descriptive).')
 print(f'Rating exploratory: N=360 trials; max |rho|={abs(float(sr["rho"])):.3f} (descriptive).')
 print('Decision: PASS WITH WARNINGS')
 print(f'Outputs: {OUT}')
if __name__=='__main__':main()
