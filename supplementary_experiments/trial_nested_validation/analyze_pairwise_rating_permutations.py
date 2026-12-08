#!/usr/bin/env python3
"""Permutation max-statistic analysis for completed SAM40 Rating permutations."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
ROOT=BASE/'PAIRWISE_PERMUTATION'
OBS=BASE/'PAIRWISE_FULL_LOSO/summary/SAM40_PAIRWISE_OUTER_METRICS.csv'
OUT=ROOT/'statistics'; FIG=OUT/'figures'; OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(exist_ok=True)
REPS=['time','frequency','time_frequency']; SETTINGS=['raw','pca64']; CONFIGS=[(r,s) for r in REPS for s in SETTINGS]
RNG=np.random.default_rng(20261112)

def boot(x,n=10000):
    x=np.asarray(x,float); return np.quantile(RNG.choice(x,(n,len(x)),replace=True).mean(1),[.025,.975])
def holm(p):
    p=np.asarray(p,float); ix=np.argsort(p); out=np.empty(len(p)); run=0
    for rank,j in enumerate(ix): run=max(run,min(1,(len(p)-rank)*p[j])); out[j]=run
    return out
def summarize(df):
    return df.pivot(index=['permutation_id','outer_subject','representation','setting'],columns='model',values='pair_accuracy').reset_index()

def main():
    manifest=pd.read_csv(ROOT/'PERMUTATION_MANIFEST.csv')
    completed=manifest.query("status == 'COMPLETE'").permutation_id.astype(int).tolist()
    if not completed: raise RuntimeError('No completed permutations')
    perm=pd.read_csv(ROOT/'PERMUTATION_METRICS.csv'); perm=perm[perm.permutation_id.isin(completed)]
    obs=pd.read_csv(OBS); obs['permutation_id']=0
    op=summarize(obs); pp=summarize(perm)
    if len(op)!=240 or pp.groupby('permutation_id').size().ne(240).any(): raise RuntimeError('Missing configuration metrics')
    null=[]; result=[]
    # First form all null statistics; max-stat control is across the six EEG configs.
    for pid,g in pp.groupby('permutation_id'):
        for rep,setting in CONFIGS:
            w=g[(g.representation==rep)&(g.setting==setting)]
            eeg=w.EEG_pairwise.mean(); base=w.Task_trial_order_baseline.mean()
            null.append({'permutation_id':pid,'representation':rep,'setting':setting,'statistic':'eeg_minus_chance','value':eeg-.5})
            null.append({'permutation_id':pid,'representation':rep,'setting':setting,'statistic':'eeg_minus_trial_order','value':eeg-base})
    null=pd.DataFrame(null); null.to_csv(ROOT/'PERMUTATION_NULL_DISTRIBUTION.csv',index=False)
    for stat in ['eeg_minus_chance','eeg_minus_trial_order']:
        N=null[null.statistic==stat].pivot(index='permutation_id',columns=['representation','setting'],values='value')[CONFIGS]
        max_dir=N.max(axis=1).to_numpy(); max_abs=N.abs().max(axis=1).to_numpy()
        for rep,setting in CONFIGS:
            w=op[(op.representation==rep)&(op.setting==setting)]
            d=(w.EEG_pairwise-.5).to_numpy() if stat=='eeg_minus_chance' else (w.EEG_pairwise-w.Task_trial_order_baseline).to_numpy()
            val=d.mean(); lo,hi=boot(d); sd=d.std(ddof=1); effect=val/sd if sd else np.nan
            raw_dir=(1+(N[(rep,setting)].to_numpy()>=val).sum())/(len(N)+1)
            raw_two=(1+(np.abs(N[(rep,setting)].to_numpy())>=abs(val)).sum())/(len(N)+1)
            result.append({'analysis':stat,'representation':rep,'setting':setting,'n_subjects':40,'B_completed':len(N),
                           'observed_statistic':val,'bootstrap_ci_lower':lo,'bootstrap_ci_upper':hi,'cohen_dz':effect,
                           'p_directional_raw':raw_dir,'p_two_sided_raw':raw_two,
                           'p_directional_maxstat':(1+(max_dir>=val).sum())/(len(N)+1),
                           'p_two_sided_maxstat':(1+(max_abs>=abs(val)).sum())/(len(N)+1)})
    results=pd.DataFrame(result); results['p_two_sided_holm']=results.groupby('analysis').p_two_sided_raw.transform(holm)
    results.to_csv(ROOT/'PERMUTATION_TEST_RESULTS.csv',index=False)
    for stat in ['eeg_minus_chance','eeg_minus_trial_order']:
        fig,axes=plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
        for ax,(rep,setting) in zip(axes.flat,CONFIGS):
            x=null[(null.statistic==stat)&(null.representation==rep)&(null.setting==setting)].value
            v=float(results[(results.analysis==stat)&(results.representation==rep)&(results.setting==setting)].observed_statistic.iloc[0])
            ax.hist(x,bins=min(20,max(5,len(x)//2)),color='#8bb8d8',edgecolor='white'); ax.axvline(v,color='#b22222',lw=2,label='Observed')
            ax.set_title(f'{rep} / {setting}'); ax.legend(fontsize=8)
        fig.suptitle(stat+' (Rating-permutation null)'); fig.savefig(FIG/f'{stat}_null.png',dpi=180); plt.close(fig)
    lines=['# SAM40 Formal Rating Permutation Test','',f'Completed permutations: **{len(completed)}** (p-value resolution: {1/(len(completed)+1):.6f}).','',
           'Each null draw independently shuffled trial-level Ratings within all 120 subject×task units, rebuilt candidate/tied/usable pairs, and retrained the full 40-fold nested LOSO pipeline.','',
           'Statistics are equal-weight means across 40 outer-test subjects. `eeg_minus_chance = mean(subject pair accuracy) - 0.5`; `eeg_minus_trial_order = mean(EEG accuracy - task/trial-order baseline accuracy)`. Directional p-values test EEG > comparator. Two-sided p-values use absolute statistics. Max-statistic p-values control FWER over the six EEG configurations; Holm results are also provided as a transparent equivalent secondary control.','',
           '## Results','',results.to_markdown(index=False,floatfmt='.4f'),'','Interpret conclusions only at the completed B and its reported resolution; this report never extrapolates to 999 permutations.']
    (ROOT/'PERMUTATION_STATISTICAL_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Wrote analysis for B={len(completed)}')
if __name__=='__main__': main()
