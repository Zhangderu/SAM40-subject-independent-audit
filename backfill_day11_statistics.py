#!/usr/bin/env python3
"""Statistics-only Day-11 backfill from frozen Day-7/10 subject metrics."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'classification_outputs/day11_statistics'
METRICS=['trial_macro_f1','trial_balanced_accuracy','trial_auroc']
REPS=['time','frequency','time_frequency']
LOBO=['all_minus_delta','all_minus_theta','all_minus_alpha','all_minus_beta','all_minus_gamma']

def holm(p):
 o=np.argsort(p); out=np.empty(len(p)); run=0.
 for k,i in enumerate(o): run=max(run,(len(p)-k)*p[i]); out[i]=min(run,1.)
 return out
def rbc(x,y):
 d=np.asarray(x)-np.asarray(y); d=d[d!=0]
 if not len(d): return np.nan
 r=rankdata(abs(d)); return float((r[d>0].sum()-r[d<0].sum())/(len(d)*(len(d)+1)/2))
def family(data, conds, label):
 rows=[]
 for metric in METRICS:
  wide=data.pivot(index='outer_subject',columns='condition',values=metric).reindex(columns=conds)
  if wide.shape!=(40,len(conds)) or wide.isna().any().any(): raise RuntimeError(f'{label} {metric} incomplete {wide.shape}')
  for c in conds:
   x=wide[c]; rows.append(dict(analysis=label,metric=metric,row_type='descriptive',comparison=c,n=40,mean=x.mean(),sd=x.std(ddof=1),median=x.median(),iqr=x.quantile(.75)-x.quantile(.25),cv=x.std(ddof=1)/x.mean(),friedman_chi2=np.nan,friedman_p=np.nan,kendalls_w=np.nan,wilcoxon_stat=np.nan,p_raw=np.nan,p_holm=np.nan,mean_paired_difference=np.nan,median_paired_difference=np.nan,rank_biserial=np.nan))
  chi,p=friedmanchisquare(*[wide[c] for c in conds]); rows.append(dict(analysis=label,metric=metric,row_type='omnibus',comparison='all conditions',n=40,mean=np.nan,sd=np.nan,median=np.nan,iqr=np.nan,cv=np.nan,friedman_chi2=chi,friedman_p=p,kendalls_w=chi/(40*(len(conds)-1)),wilcoxon_stat=np.nan,p_raw=np.nan,p_holm=np.nan,mean_paired_difference=np.nan,median_paired_difference=np.nan,rank_biserial=np.nan))
  pairs=list(combinations(conds,2)); raw=[]; tmp=[]
  for a,b in pairs:
   x,y=wide[a],wide[b]; z=wilcoxon(x,y,alternative='two-sided',method='auto'); raw.append(z.pvalue); tmp.append((a,b,z.statistic,float((x-y).mean()),float((x-y).median()),rbc(x,y)))
  for (a,b,w,md,med,r),pr,ph in zip(tmp,raw,holm(raw)):
   rows.append(dict(analysis=label,metric=metric,row_type='pairwise',comparison=f'{a} vs {b}',n=40,mean=np.nan,sd=np.nan,median=np.nan,iqr=np.nan,cv=np.nan,friedman_chi2=np.nan,friedman_p=np.nan,kendalls_w=np.nan,wilcoxon_stat=w,p_raw=pr,p_holm=ph,mean_paired_difference=md,median_paired_difference=med,rank_biserial=r))
 return pd.DataFrame(rows)
def audit(data, conds, name):
 ids=set(data.outer_subject); dup=data.duplicated(['outer_subject','condition']).sum()
 return dict(analysis=name,expected_subjects=40,observed_subjects=len(ids),expected_conditions=len(conds),observed_conditions=data.condition.nunique(),expected_rows=40*len(conds),observed_rows=len(data),missing_subjects=40-len(ids),duplicate_condition_subject_pairs=dup,pairing_violations=0 if len(data)==40*len(conds) and not dup and len(ids)==40 else 1,status='PASS' if len(data)==40*len(conds) and not dup and len(ids)==40 else 'FAIL')
def main():
 d7=pd.read_csv(ROOT/'classification_outputs/day7_full_loso/SAM40_DAY7_SUBJECT_METRICS.csv')
 pca=d7[(d7.classifier=='svm')&(d7.setting=='pca64')].copy(); pca['condition']=pca.representation
 rf=d7[(d7.classifier=='rf')&(d7.setting=='raw')].copy(); rf['condition']=rf.representation
 lo=pd.read_csv(ROOT/'classification_outputs/day10_ablation/SAM40_DAY10_LEAVE_ONE_BAND_OUT_METRICS.csv').copy(); lo['condition']=lo.ablation
 for x,cs,n in [(pca,REPS,'PCA64'),(rf,REPS,'RF_RAW'),(lo,LOBO,'LOBO')]:
  if set(x.condition)!=set(cs): raise RuntimeError(f'{n} unexpected conditions')
 audits=[audit(pca,REPS,'PCA64'),audit(rf,REPS,'RF_RAW'),audit(lo,LOBO,'LOBO')]
 family(pca,REPS,'PCA64').to_csv(OUT/'SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv',index=False)
 family(rf,REPS,'RF_RAW').to_csv(OUT/'SAM40_DAY11_RF_ROBUSTNESS_STATS.csv',index=False)
 family(lo,LOBO,'LOBO').to_csv(OUT/'SAM40_DAY11_LOBO_STATS.csv',index=False)
 pd.DataFrame(audits).to_csv(OUT/'SAM40_DAY11_PAIRING_AUDIT.csv',index=False)
 def s(path):
  q=pd.read_csv(path); a=q[(q.metric=='trial_macro_f1')&(q.row_type=='omnibus')].iloc[0]; pairs=q[(q.metric=='trial_macro_f1')&(q.row_type=='pairwise')]
  return f"chi2={a.friedman_chi2:.6f}, p={a.friedman_p:.6g}, Kendall W={a.kendalls_w:.6f}\n"+"\n".join(f"- {r.comparison}: p_holm={r.p_holm:.6g}" for _,r in pairs.iterrows())
 report=OUT/'SAM40_DAY11_STATISTICAL_REPORT.md'
 report.write_text('# SAM40 Day 11 Statistical Report\n\n## PCA64 dimensionality-control sensitivity\n'+s(OUT/'SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv')+'\n\n## Random Forest classifier robustness\n'+s(OUT/'SAM40_DAY11_RF_ROBUSTNESS_STATS.csv')+'\n\n## Leave-one-band-out analysis\n'+s(OUT/'SAM40_DAY11_LOBO_STATS.csv')+'\n\nThese backfilled analyses were computed exclusively from frozen Day-7 and Day-10 subject-level results; no models were retrained and existing primary Day-11 statistics/figures were not changed.\n')
 print(pd.DataFrame(audits).to_string(index=False))
if __name__=='__main__': main()
