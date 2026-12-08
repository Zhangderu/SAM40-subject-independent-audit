from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches
R=Path(__file__).parent;O=R/'manuscript/day14_final';D=R/'classification_outputs/day9_rating_robustness';F=R/'classification_outputs/day11_statistics/figures'
raw=pd.read_csv(D/'SAM40_DAY9_RATING_LOSO_METRICS.csv');sh=pd.read_csv(D/'SAM40_DAY9_SHUFFLED_BASELINE.csv');adj=pd.read_csv(D/'SAM40_DAY9_TASK_ADJUSTED_RATING_METRICS.csv');task=pd.read_csv(D/'SAM40_DAY9_TASK_CLASSIFICATION_METRICS.csv')
rows=[]
for r,n in [('time','Time'),('frequency','Frequency'),('time_frequency','Time-Frequency')]:
 rows.append([n,raw[(raw.representation==r)&(raw.setting=='raw')].mae.mean(),sh[sh.representation==r].mae.mean(),adj[(adj.representation==r)&(adj.setting=='raw')].mae.mean(),adj[(adj.representation==r)&(adj.setting=='raw')].spearman_rho.mean(),task[task.representation==r].macro_f1.mean()])
t5=pd.DataFrame(rows,columns=['Representation','Raw rating MAE','Shuffled-label MAE','Task-adjusted MAE','Task-adjusted Spearman','Task-classification Macro-F1']);t5.to_csv(O/'TABLE5_MANUSCRIPT.csv',index=False,float_format='%.4f')
doc=Document();doc.add_heading('Temporal, Spectral, and Time-Frequency EEG Representations for Cross-Subject Stress Recognition: A Controlled Evaluation on SAM40',0)
for fn in ['SAM40_FINAL_MANUSCRIPT.md']:
 p=O/fn
 if p.exists(): doc.add_paragraph(p.read_text())
for i in range(1,7):
 f=O/f'TABLE{i}_MANUSCRIPT.csv'
 if not f.exists() and i==1:f=R/'manuscript/day12_methods_results/TABLE1_DATASET_PROTOCOL.csv'
 if not f.exists() and i==2:f=R/'manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv'
 if f.exists():
  x=pd.read_csv(f);doc.add_heading(f'Table {i}',1);t=doc.add_table(rows=1,cols=len(x.columns));t.style='Table Grid'
  for c,v in zip(t.rows[0].cells,x.columns):c.text=str(v)
  for _,z in x.iterrows():
   for c,v in zip(t.add_row().cells,z):c.text=str(v)
for i in range(1,8):
 img=next(F.glob(f'Figure{i}_*.png'));doc.add_heading(f'Figure {i}',1);doc.add_picture(str(img),width=Inches(5.7))
doc.save(O/'SAM40_FINAL_MANUSCRIPT.docx')
