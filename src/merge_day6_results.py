"""Rebuild Day-6 summary only from validated COMPLETE partials."""
import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PART=ROOT/'classification_outputs/dry_run/partials'; OUT=ROOT/'classification_outputs/dry_run/SAM40_DAY6_DRY_RUN_RESULTS.csv'
EXPECTED=[f'S{s:02d}_{r}_{c}_{q}' for s in (1,20,40) for r in ('time','frequency','time_frequency') for c,q in (('svm','raw'),('svm','pca64'),('rf','raw'))]
def rows(p):
 with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def main():
 good=[];w=t=0;failed=running=0
 for tag in EXPECTED:
  sp=PART/(tag+'_status.json'); files=[PART/(tag+z) for z in ('_metrics.csv','_window_predictions.csv','_trial_predictions.csv','_audit.json')]
  if not sp.exists():continue
  st=json.loads(sp.read_text()).get('status')
  if st=='FAILED':failed+=1;continue
  if st=='RUNNING':running+=1;continue
  if st!='COMPLETE' or not all(p.exists() for p in files):continue
  m,wp,tp,a=rows(files[0]),rows(files[1]),rows(files[2]),json.loads(files[3].read_text())
  finite=all(math.isfinite(float(v)) for k,v in m[0].items() if ('window_' in k or 'trial_' in k) and v not in ('','nan','NaN'))
  if len(m)!=1 or len(wp)!=132 or len(tp)!=12 or a.get('leakage')!='PASS' or not finite:continue
  good+=m;w+=len(wp);t+=len(tp)
 if good:
  with OUT.open('w',newline='',encoding='utf8') as f:x=csv.DictWriter(f,fieldnames=list(good[0]));x.writeheader();x.writerows(good)
 else: OUT.write_text('')
 decision='PASS' if len(good)==27 and w==3564 and t==324 and not failed and not running else 'INCOMPLETE'
 print(f'DAY6 {decision}: completed combinations: {len(good)}/27\nwindow predictions: {w}/3564\ntrial predictions: {t}/324',flush=True)
if __name__=='__main__':main()
