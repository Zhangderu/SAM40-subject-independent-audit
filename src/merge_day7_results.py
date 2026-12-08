import csv,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'classification_outputs/day7_full_loso';P=R/'partials'
E=[f'S{s:02d}_{r}_{c}_{q}' for s in range(1,41) for r in ('time','frequency','time_frequency') for c,q in [('svm','raw'),('svm','pca64'),('rf','raw')]]
def read(p):
 with open(p,newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def dump(n,x):
 if not x:return
 with open(R/n,'w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def main():
 m=[];w=[];t=[];a=[];bad=[]
 for z in E:
  s=P/(z+'_status.json');fs=[P/(z+x) for x in ('_metrics.csv','_window_predictions.csv','_trial_predictions.csv','_audit.json')]
  ok=s.exists() and json.loads(s.read_text()).get('status')=='COMPLETE' and all(x.exists() for x in fs)
  if ok:
   mm,ww,tt=read(fs[0]),read(fs[1]),read(fs[2]);au=json.loads(fs[3].read_text());ok=len(mm)==1 and len(ww)==132 and len(tt)==12 and au.get('pass') is True
   if ok:m+=mm;w+=ww;t+=tt
  if not ok:bad.append(z)
  a.append({'combination':z,'status':'COMPLETE' if ok else 'INCOMPLETE'})
 dump('SAM40_DAY7_SUBJECT_METRICS.csv',m);dump('SAM40_DAY7_WINDOW_PREDICTIONS.csv',w);dump('SAM40_DAY7_TRIAL_PREDICTIONS.csv',t);dump('SAM40_DAY7_COMPLETION_AUDIT.csv',a)
 d='PASS' if len(m)==360 and len(w)==47520 and len(t)==4320 and not bad else 'INCOMPLETE';(R/'SAM40_DAY7_REPORT.md').write_text(f'# SAM40 Day 7 Report\n\nDecision: **{d}**\n\nComplete: {len(m)}/360; windows: {len(w)}/47520; trials: {len(t)}/4320.\n')
 print(f'DAY7 {d}: {len(m)}/360 configurations',flush=True)
if __name__=='__main__':main()
