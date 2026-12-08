"""Descriptive subject-dependence decomposition; this is not inferential ICC."""
from __future__ import annotations
import numpy as np

REPRESENTATIVE={"rms","variance","hjorth_mobility","hjorth_complexity","line_length"}

def subject_variability_rows(x:np.ndarray, metadata:list[dict], schema:list[dict]) -> list[dict]:
    subject=np.array([int(r['subject_id']) for r in metadata]); out=[]
    for j,s in enumerate(schema):
        if s['feature_name'] not in REPRESENTATIVE: continue
        values=x[:,j]; means=[]; within=[]
        for sid in sorted(set(subject)):
            a=values[subject==sid]; means.append(float(np.mean(a))); within.append(float(np.var(a)))
        between=float(np.var(means)); within_mean=float(np.mean(within)); denom=between+within_mean
        out.append({"feature_index":j,"channel_index":s['channel_index'],"channel":s['channel_name_if_available'],"feature_name":s['feature_name'],"n_subjects":len(means),"windows_per_subject":int(len(values)/len(means)),"overall_window_variance":float(np.var(values)),"mean_within_subject_variance":within_mean,"between_subject_variance_of_subject_means":between,"between_variance_fraction":between/denom if denom>0 else 0.0,"interpretation":"descriptive variance decomposition only; overlapping windows are not independent subjects"})
    return out
