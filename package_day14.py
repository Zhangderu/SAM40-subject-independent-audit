from pathlib import Path
import pandas as pd
from docx import Document
R=Path(__file__).parent;O=R/'manuscript/day14_final';S=R/'classification_outputs/day11_statistics'; D=R/'classification_outputs'
def add_table(doc,cap,df):
 doc.add_paragraph(cap);t=doc.add_table(rows=1, cols=len(df.columns));t.style='Table Grid'
 for c,x in zip(t.rows[0].cells,df.columns):c.text=str(x)
 for _,r in df.iterrows():
  for c,x in zip(t.add_row().cells,r):c.text='' if pd.isna(x) else str(x)
sup=Document();sup.add_heading('Supplementary Material',0)
time=pd.read_csv(R/'representation_outputs/time_domain/SAM40_TIME_FEATURE_SCHEMA.csv');add_table(sup,'Table S1 | Final 18 time-domain features per channel. Hjorth Activity was omitted because it duplicates variance mathematically.',time)
freq=pd.read_csv(R/'representation_outputs/frequency_domain/SAM40_FREQ_FEATURE_SCHEMA.csv');add_table(sup,'Table S2 | Sixteen frequency-domain features per channel; Welch PSD parameters and 1–45 Hz band definitions are reported in Methods.',freq)
mapping=pd.read_csv(D/'day10_ablation/SAM40_DAY10_CHANNEL_REGION_MAPPING.csv');add_table(sup,'Table S3 | Predefined 32-channel scalp-region mapping.',mapping[['channel_index','channel_label','region','ambiguous_assignment','assignment_rationale']])
for n,f,cap in [('S4','SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','PCA64 sensitivity, n=40 held-out subjects.'),('S5','SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','Random Forest RAW robustness, n=40 held-out subjects.'),('S6','SAM40_DAY11_LOBO_STATS.csv','Leave-one-band-out sensitivity, n=40 held-out subjects.')]:add_table(sup,f'Table {n} | {cap}',pd.read_csv(S/f))
d7=pd.read_csv(D/'day7_full_loso/SAM40_DAY7_SUBJECT_METRICS.csv');x=d7[(d7.classifier=='svm')&(d7.setting=='raw')][['outer_subject','representation','trial_macro_f1','trial_balanced_accuracy','trial_auroc']];add_table(sup,'Table S7 | Per-subject primary LinearSVC RAW LOSO trial metrics.',x)
for n,f,cap in [('S8','day9_rating_robustness/SAM40_DAY9_RATING_LOSO_METRICS.csv','Rating/task-confound robustness; cognitive trials only.'),('S9','day8_audit/SAM40_DAY8_COMPLETENESS_AUDIT.csv','Leakage and nested-validation audit summary.')]:add_table(sup,f'Table {n} | {cap}',pd.read_csv(D/f))
sup.save(O/'SAM40_SUPPLEMENTARY_MATERIAL.docx')
