from pathlib import Path
import pandas as pd
R=Path(__file__).parent;O=R/'manuscript/day14_final';S=R/'classification_outputs/day11_statistics';D=R/'classification_outputs/day7_full_loso/SAM40_DAY7_SUBJECT_METRICS.csv'
d=pd.read_csv(D);p=d[(d.classifier=='svm')&(d.setting=='raw')]; reps=['time','frequency','time_frequency']
rows=[]
for r in reps:
 x=p[p.representation==r];rows.append([r.replace('_','-').title(),*(f'{x[c].mean():.4f} ± {x[c].std(ddof=1):.4f}' for c in ['trial_macro_f1','trial_balanced_accuracy','trial_auroc','window_macro_f1'])])
pd.DataFrame(rows,columns=['Representation','Trial Macro-F1','Trial Balanced Accuracy','Trial AUROC','Window Macro-F1']).to_csv(O/'TABLE3_MANUSCRIPT.csv',index=False)
st=pd.read_csv(S/'DAY11_PAIRED_STATISTICS.csv');st[st.figure_id=='Figure1_primary_macro_f1'].to_csv(O/'TABLE4_MANUSCRIPT.csv',index=False)
pd.read_csv(R/'classification_outputs/day9_rating_robustness/SAM40_DAY9_REPORT.md',sep='\t') if False else None
band=pd.read_csv(R/'classification_outputs/day10_ablation/SAM40_DAY10_BAND_SUMMARY.csv');reg=pd.read_csv(R/'classification_outputs/day10_ablation/SAM40_DAY10_REGION_SUMMARY.csv');pd.concat([band.assign(panel='Single-band'),reg.assign(panel='Region')]).to_csv(O/'TABLE6_MANUSCRIPT.csv',index=False)
out=[]
for f in ['SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','SAM40_DAY11_RF_ROBUSTNESS_STATS.csv']:
 q=pd.read_csv(S/f);a=q[q.row_type=='omnibus'];
 for _,x in a.iterrows():out.append([x.analysis,x.metric,x.friedman_p,'YES' if x.friedman_p<.05 else 'NO','see pairwise rows', 'Metric-specific; do not generalize Macro-F1 findings'])
pd.DataFrame(out,columns=['analysis_family','metric','friedman_p','significant_omnibus','significant_pairwise_Holm','allowed_manuscript_claim']).to_csv(O/'DAY14_SENSITIVITY_METRIC_AUDIT.csv',index=False)
(O/'TABLE_CAPTIONS.md').write_text('''Table 1 | Dataset and protocol.\nTable 2 | Frozen feature representations.\nTable 3 | Primary LinearSVC RAW performance. Values are mean ± SD across 40 held-out LOSO subjects.\nTable 4 | Primary paired subject-level Friedman and Wilcoxon statistics; Holm-adjusted p values are confirmatory.\nTable 5 | Rating/task-confound robustness on 360 rated cognitive trials; relaxation was excluded from rating regression.\nTable 6 | Single-band and regional ablations; alpha is highest observed only; frontal–occipital is the sole confirmed Holm pair.\n''')
