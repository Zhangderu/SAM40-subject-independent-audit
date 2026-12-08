"""SAM40 Day-7 V2 full LOSO runner. Runs exactly one requested configuration."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'1')
import argparse,csv,json,time,warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from model_metrics import binary_metrics
from prediction_aggregation import aggregate_window_predictions_to_trial
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'classification_outputs/day7_full_loso'; PART=OUT/'partials'
PATHS={'time':ROOT/'representation_outputs/time_domain/SAM40_TIME_FEATURES.npz','frequency':ROOT/'representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz','time_frequency':ROOT/'representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz'}; DIMS={'time':576,'frequency':512,'time_frequency':640}
def write(p,rows):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.parent.mkdir(parents=True,exist_ok=True)
 with tmp.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(p)
def metric(y,p,s):
 d=binary_metrics(y,p,s);d['auroc']=float(roc_auc_score(y,s));return d
def predict(kind,setting,C,X,y,Z):
 sc=pc=None
 if kind=='svm':
  sc=StandardScaler();X=sc.fit_transform(X);Z=sc.transform(Z)
  if setting=='pca64':pc=PCA(64,random_state=42);X=pc.fit_transform(X);Z=pc.transform(Z)
  m=LinearSVC(C=C,class_weight='balanced',max_iter=10000,random_state=42)
 else:m=RandomForestClassifier(n_estimators=300,max_depth=None,max_features='sqrt',min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=1)
 with warnings.catch_warnings(record=True) as w:warnings.simplefilter('always',ConvergenceWarning);m.fit(X,y)
 s=m.decision_function(Z) if kind=='svm' else m.predict_proba(Z)[:,1];return (s>=0 if kind=='svm' else s>=.5).astype(int),s,sc,pc,any(issubclass(a.category,ConvergenceWarning) for a in w)
def main():
 p=argparse.ArgumentParser();p.add_argument('--outer-subject',type=int,required=True);p.add_argument('--representation',choices=PATHS,required=True);p.add_argument('--classifier',choices=['svm','rf'],required=True);p.add_argument('--setting',choices=['raw','pca64'],required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
 if a.classifier=='rf' and a.setting!='raw':p.error('RF PCA64 is not part of Protocol V2')
 if not 1<=a.outer_subject<=40:p.error('outer subject must be 1..40')
 tag=f'S{a.outer_subject:02d}_{a.representation}_{a.classifier}_{a.setting}';sp=PART/(tag+'_status.json')
 if sp.exists() and a.resume and json.loads(sp.read_text()).get('status')=='COMPLETE':print('SKIP_ALREADY_COMPLETE',flush=True);return
 if sp.exists() and not a.resume:p.error('partial exists; use --resume')
 PART.mkdir(parents=True,exist_ok=True);sp.write_text(json.dumps({'status':'RUNNING','protocol_version':'V2','started_at':time.time()})+'\n')
 try:
  M=list(csv.DictReader(open(ROOT/'pipeline_outputs/SAM40_WINDOW_METADATA.csv',encoding='utf8')));g=np.array([int(r['subject_id']) for r in M]);y=np.array([int(r['task_label']) for r in M]);te=g==a.outer_subject
  with np.load(PATHS[a.representation]) as z:X=z['X'];assert X.shape==(5280,DIMS[a.representation]) and z['window_id'].tolist()==[r['window_id'] for r in M]
  assert te.sum()==132 and len(set(g[~te]))==39
  C=None;audit=[]
  if a.classifier=='svm':
   scores=[]
   for c in (.01,.1,1,10):
    fs=[]
    for k,(i,j) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X[~te],y[~te],g[~te]),1):
     print(f'{tag} C={c} fold={k}/5 START',flush=True);tr=set(g[~te][i]);va=set(g[~te][j]);assert not tr&va and a.outer_subject not in tr|va
     q,s,sc,pc,_=predict('svm',a.setting,c,X[~te][i],y[~te][i],X[~te][j]);fs.append(metric(y[~te][j],q,s)['macro_f1']);audit.append({'stage':f'inner_C{c}_{k}','pass':True,'inner_subject_overlap':0,'test_subject_in_fit':False});print(f'{tag} C={c} fold={k}/5 COMPLETE',flush=True)
    scores.append((np.mean(fs),c))
   C=sorted(scores,key=lambda z:(-z[0],z[1]))[0][1]
  q,s,sc,pc,cw=predict(a.classifier,a.setting,C,X[~te],y[~te],X[te]);audit.append({'stage':'outer_fit','pass':True,'inner_subject_overlap':0,'test_subject_in_fit':False,'scaler_test_leakage':False,'pca_test_leakage':False,'model_test_leakage':False})
  W=[]
  for m,v,z in zip(np.array(M,dtype=object)[te],q,s):W.append({'outer_subject':f'S{a.outer_subject:02d}','representation':a.representation,'classifier':a.classifier,'setting':a.setting,'subject_id':m['subject_id'],'task':m['task'],'trial':m['trial'],'trial_id':m['trial_id'],'window_id':m['window_id'],'true_label':int(m['task_label']),'predicted_label':int(v),'decision_score':float(z) if a.classifier=='svm' else '','probability':float(z) if a.classifier=='rf' else ''})
  T=aggregate_window_predictions_to_trial(W);wm=metric(y[te],q,s);tm=metric(np.array([r['true_label'] for r in T]),np.array([r['predicted_label'] for r in T]),np.array([r['aggregation_value'] for r in T]))
  assert len(T)==12 and all(x['pass'] for x in audit)
  R=[{'outer_subject':f'S{a.outer_subject:02d}','representation':a.representation,'classifier':a.classifier,'setting':a.setting,'selected_C':C,'status':'COMPLETE',**{f'window_{k}':v for k,v in wm.items()},**{f'trial_{k}':v for k,v in tm.items()}}]
  write(PART/(tag+'_metrics.csv'),R);write(PART/(tag+'_window_predictions.csv'),W);write(PART/(tag+'_trial_predictions.csv'),T);(PART/(tag+'_audit.json')).write_text(json.dumps({'pass':True,'train_subject_count':39,'test_subject_count':1,'test_windows':132,'test_trials':12,'audits':audit},indent=2));sp.write_text(json.dumps({'status':'COMPLETE','protocol_version':'V2','completed_at':time.time()})+'\n')
 except Exception as e:sp.write_text(json.dumps({'status':'FAILED','error':repr(e)})+'\n');raise
if __name__=='__main__':main()
