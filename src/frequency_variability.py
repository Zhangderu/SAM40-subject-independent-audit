"""Descriptive variance and trial-level rating diagnostics for frequency features."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr,skew

REPRESENTATIVE={'alpha_relative_power','beta_relative_power','theta_relative_power','spectral_entropy','beta_alpha_ratio'}

def variability_rows(x,metadata,schema):
    subjects=np.array([int(r['subject_id']) for r in metadata]); out=[]
    for j,s in enumerate(schema):
        if s['feature_name'] not in REPRESENTATIVE: continue
        vals=x[:,j]; means=[]; within=[]
        for sid in sorted(set(subjects)):
            a=vals[subjects==sid]; means.append(float(np.mean(a))); within.append(float(np.var(a)))
        between=float(np.var(means)); within_mean=float(np.mean(within)); den=between+within_mean
        out.append({'feature_index':j,'channel':s['channel'],'feature_name':s['feature_name'],'n_subjects':len(means),'windows_per_subject':int(len(vals)/len(means)),'overall_window_variance':float(np.var(vals)),'mean_within_subject_variance':within_mean,'between_subject_variance_of_subject_means':between,'between_to_within_ratio':between/within_mean if within_mean else '', 'between_variance_fraction':between/den if den else 0.0,'interpretation':'descriptive only; overlapping windows are repeated measurements, not independent subjects'})
    return out

def power_distribution_rows(x,schema):
    out=[]
    for j,s in enumerate(schema):
        if not s['feature_name'].endswith('_absolute_power'): continue
        a=x[:,j]; med=float(np.median(a))
        out.append({'feature_index':j,'channel':s['channel'],'band':s['band_if_applicable'],'feature_name':s['feature_name'],'n_windows':len(a),'skewness':float(skew(a,bias=False)),'p01':float(np.percentile(a,1)),'p25':float(np.percentile(a,25)),'median':med,'p75':float(np.percentile(a,75)),'p99':float(np.percentile(a,99)),'max':float(np.max(a)),'max_to_median':float(np.max(a)/med) if med else ''})
    return out

def rating_rows(x,metadata,schema):
    groups=defaultdict(list)
    for i,r in enumerate(metadata):
        if r['rating_available']=='True': groups[r['trial_id']].append(i)
    if len(groups)!=360 or any(len(v)!=11 for v in groups.values()): raise ValueError(f'Expected 360 rated trials × 11 windows, got {len(groups)} groups')
    trial_x=[]; ratings=[]
    for ids in groups.values(): trial_x.append(np.mean(x[ids],axis=0)); ratings.append(float(metadata[ids[0]]['rating']))
    trial_x=np.asarray(trial_x); ratings=np.asarray(ratings); out=[]
    for j,s in enumerate(schema):
        rho=float(spearmanr(trial_x[:,j],ratings).statistic)
        out.append({'feature_index':j,'channel':s['channel'],'feature_name':s['feature_name'],'N_trials':len(ratings),'aggregation':'mean of 11 windows within trial','correlation_method':'Spearman rho','rho':rho,'notes':'Exploratory descriptive association; no feature selection or multiplicity-based interpretation.'})
    return out
