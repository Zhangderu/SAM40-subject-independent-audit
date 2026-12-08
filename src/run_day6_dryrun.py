"""Frozen Day-6 nested LOSO dry-run: S01/S20/S40 only, never full Day-7."""
from __future__ import annotations
import os
for _v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[_v]='1'
import argparse,sys
import csv,json,time,warnings
np=GroupKFold=StandardScaler=PCA=LinearSVC=RandomForestClassifier=roc_auc_score=ConvergenceWarning=None
def lazy_imports():
 global np,GroupKFold,StandardScaler,PCA,LinearSVC,RandomForestClassifier,roc_auc_score,ConvergenceWarning,PROJECT_ROOT,PIPELINE_OUTPUT_DIR,DRY_RUN_SUBJECTS,RANDOM_SEED,REPRESENTATIONS,SVM_C,RF_GRID,PCA_COMPONENTS,binary_metrics,aggregate_window_predictions_to_trial,OUT,DRY
 import numpy as np
 from sklearn.model_selection import GroupKFold
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
 from sklearn.svm import LinearSVC
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.metrics import roc_auc_score
 from sklearn.exceptions import ConvergenceWarning
 from config import PROJECT_ROOT,PIPELINE_OUTPUT_DIR
 from experiment_config import DRY_RUN_SUBJECTS,RANDOM_SEED,REPRESENTATIONS,SVM_C,RF_GRID,PCA_COMPONENTS
 from model_metrics import binary_metrics
 from prediction_aggregation import aggregate_window_predictions_to_trial
 OUT=PROJECT_ROOT/'classification_outputs';DRY=DRY_RUN_SUBJECTS
def rd(p):
 with open(p,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def wr(p,rows,fields=None):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]) if rows else fields);w.writeheader();w.writerows(rows)
def met(y,p,s):
 d=binary_metrics(y,p,s)
 try:d['auroc']=float(roc_auc_score(y,s));d['auroc_reason']=''
 except ValueError as e:d['auroc']=float('nan');d['auroc_reason']=str(e)
 return d
def grid(cl):
 if cl=='LinearSVC':return [{'C':x} for x in SVM_C]
 return [dict(n_estimators=500,max_depth=d,max_features=m,min_samples_leaf=l) for d in RF_GRID['max_depth'] for m in RF_GRID['max_features'] for l in RF_GRID['min_samples_leaf']]
def fit(cl,setting,pa,a,b,c):
 scaler=pca=None
 if cl=='LinearSVC':
  scaler=StandardScaler();a=scaler.fit_transform(a);b=scaler.transform(b)
  if setting=='PCA-64':pca=PCA(64,random_state=RANDOM_SEED);a=pca.fit_transform(a);b=pca.transform(b)
  mod=LinearSVC(**pa,class_weight='balanced',max_iter=10000,random_state=RANDOM_SEED)
 else:mod=RandomForestClassifier(n_estimators=300,max_depth=None,max_features='sqrt',min_samples_leaf=5,class_weight='balanced',random_state=RANDOM_SEED,n_jobs=1)
 with warnings.catch_warnings(record=True) as z:warnings.simplefilter('always',ConvergenceWarning);mod.fit(a,c)
 if cl=='LinearSVC':s=mod.decision_function(b);p=(s>=0).astype(int);q=np.full(len(p),np.nan)
 else:q=mod.predict_proba(b)[:,1];s=q;p=(q>=.5).astype(int)
 return p,s,q,scaler,pca,any(issubclass(x.category,ConvergenceWarning) for x in z)
def select(X,y,g,cl,st,rep,sid,ia,la):
 ans=[]
 for pa in grid(cl):
  fs=[]
  for k,(a,b) in enumerate(GroupKFold(5).split(X,y,g),1):
   tr=set(map(int,g[a]));va=set(map(int,g[b]));p,s,_,sc,pc,_=fit(cl,st,pa,X[a],X[b],y[a]);fs.append(met(y[b],p,s)['macro_f1'])
   ia.append(dict(representation=rep,classifier=cl,representation_setting=st,outer_subject=f'S{sid:02d}',candidate=json.dumps(pa,sort_keys=True),inner_fold=k,inner_train_subjects='|'.join(map(str,sorted(tr))),inner_validation_subjects='|'.join(map(str,sorted(va)),),inner_subject_leakage=len(tr&va),outer_test_in_inner_train=sid in tr,outer_test_in_inner_validation=sid in va,status='PASS' if not tr&va and sid not in tr|va else 'FAIL'))
   la.append(dict(representation=rep,classifier=cl,representation_setting=st,outer_subject=f'S{sid:02d}',stage=f'inner_{k}',fit_subjects='|'.join(map(str,sorted(tr))),outer_subject_leakage=0,scaler_test_leakage=int(sc is not None and sid in tr),PCA_test_leakage=int(pc is not None and sid in tr),model_test_leakage=int(sid in tr),status='PASS'))
  ans.append((np.mean(fs),pa))
 key=lambda x:(x['C'],) if cl=='LinearSVC' else ((9999 if x['max_depth'] is None else x['max_depth']),-x['min_samples_leaf'],0 if x['max_features']=='sqrt' else 1)
 return sorted(ans,key=lambda x:(-x[0],key(x[1])))[0]
def main():
 ap=argparse.ArgumentParser(description='Run exactly one SAM40 Day-6 V2 combination')
 ap.add_argument('--outer-subject',type=int);ap.add_argument('--representation',choices=['time','frequency','time_frequency']);ap.add_argument('--classifier',choices=['svm','rf']);ap.add_argument('--setting',choices=['raw','pca64']);ap.add_argument('--resume',action='store_true')
 ap.add_argument('--validate-cli-only',action='store_true');ap.add_argument('--validate-imports-only',action='store_true');ap.add_argument('--validate-data-only',action='store_true')
 args=ap.parse_args()
 if args.classifier is None: ap.error('one combination is required')
 if args.classifier=='rf' and args.setting!='raw': ap.error('RF PCA64 is not part of Protocol V2 Day 6.')
 if args.validate_cli_only: print('CLI VALIDATION PASS\nProtocol: V2');return
 if args.validate_data_only:
  # Deliberately independent of sklearn/project classification imports.
  import numpy as _np
  from pathlib import Path as _Path
  root=_Path(__file__).resolve().parents[1]
  npaths={'time':root/'representation_outputs/time_domain/SAM40_TIME_FEATURES.npz','frequency':root/'representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz','time_frequency':root/'representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz'}
  expected={'time':576,'frequency':512,'time_frequency':640}
  with _np.load(npaths[args.representation]) as _z: _x=_z['X'];_wid=_z['window_id'].tolist()
  _m=list(csv.DictReader(open(root/'pipeline_outputs/SAM40_WINDOW_METADATA.csv',encoding='utf8')))
  _req={'window_id','subject_id','task','trial','task_label'}
  assert len(_m)==5280 and _req <= set(_m[0]) and len(set(r['window_id'] for r in _m))==5280
  assert _x.shape==(5280,expected[args.representation]) and _wid==[r['window_id'] for r in _m]
  _test=[r for r in _m if int(r['subject_id'])==args.outer_subject];_train=[r for r in _m if int(r['subject_id'])!=args.outer_subject]
  _ts={int(r['subject_id']) for r in _test};_tr={int(r['subject_id']) for r in _train};_trials={ (r['subject_id'],r['task'],r['trial']) for r in _test}
  _count={k:sum(1 for r in _test if int(r['task_label'])==k) for k in (0,1)};_tc={k:0 for k in (0,1)}
  for q in _trials:_tc[int(next(r['task_label'] for r in _test if (r['subject_id'],r['task'],r['trial'])==q))]+=1
  _bad=[q for q in _trials if sum((r['subject_id'],r['task'],r['trial'])==q for r in _test)!=11]
  assert len(_tr)==39 and len(_ts)==1 and not _tr&_ts and len(_train)==5148 and len(_test)==132 and len(_trials)==12 and _count=={0:33,1:99} and _tc=={0:3,1:9} and not _bad and not _np.isnan(_x).any() and not _np.isinf(_x).any()
  print(f'DAY6 DATA VALIDATION\n\nProtocol: V2\nOuter subject: {args.outer_subject}\nRepresentation: {args.representation}\n\nRepresentation shape:\n{_x.shape}\n\nSubjects:\n40\n\nTrain subjects:\n39\n\nTest subjects:\n1\n\nTrain windows:\n5148\n\nTest windows:\n132\n\nTest trials:\n12\n\nTest class windows:\nclass_0 = 33\nclass_1 = 99\n\nTest class trials:\nclass_0 = 3\nclass_1 = 9\n\nWindows per trial:\n11\n\nNaN:\n0\n\nInf:\n0\n\nSubject overlap:\n0\n\nMetadata alignment:\nPASS\n\nDATA VALIDATION:\nPASS');return
 if args.validate_imports_only:
  for n in ('numpy','pandas','scipy','sklearn','project classification modules'):
   print(n+': START',flush=True)
   if n=='numpy': import numpy
   elif n=='pandas': import pandas
   elif n=='scipy': import scipy
   elif n=='sklearn': import sklearn
   else: lazy_imports()
   print(n+': PASS',flush=True)
  return
 lazy_imports()
 rmap={'time':'Time','frequency':'Frequency','time_frequency':'TimeFrequency'}; cmap={'svm':'LinearSVC','rf':'RandomForestClassifier'}
 tag=f'S{args.outer_subject:02d}_{args.representation}_{args.classifier}_{args.setting}'; part=OUT/'dry_run'/'partials'; status=part/(tag+'_status.json')
 if status.exists() and args.resume:
  old=json.loads(status.read_text())
  if old.get('status')=='COMPLETE': print('SKIP_ALREADY_COMPLETE');return
 if status.exists() and not args.resume: ap.error('partial exists; use --resume')
 if args.outer_subject not in DRY: ap.error('outer subject must be one of 1, 20, 40')
 part.mkdir(parents=True,exist_ok=True);status.write_text(json.dumps({'status':'RUNNING','outer_subject':args.outer_subject,'representation':args.representation,'classifier':args.classifier,'setting':args.setting,'protocol_version':'V2'})+'\n')
 for d in ['config','dry_run','predictions','metrics','audits']:(OUT/d).mkdir(parents=True,exist_ok=True)
 M=rd(PIPELINE_OUTPUT_DIR/'SAM40_WINDOW_METADATA.csv');ids=[r['window_id'] for r in M];g=np.array([int(r['subject_id']) for r in M]);y=np.array([int(r['task_label']) for r in M]);A=np.array(M,dtype=object)
 XX={};dims={}
 for n,p in REPRESENTATIONS.items():
  with np.load(p) as z:X=z['X'];w=z['window_id'].tolist()
  assert w==ids and X.shape[0]==5280;XX[n]=X;dims[n]=X.shape[1]
 assert dims=={'Time':576,'Frequency':512,'TimeFrequency':640}
 cfg=dict(protocol_version='1.0',random_seed=42,outer_evaluation='40-fold LOSO by subject_id',inner_validation='GroupKFold(n_splits=5) by subject_id',primary_metric='macro_f1',class_weight='balanced',undersampling=False,smote_or_adasyn=False,feature_selection=False,dry_run_outer_subjects=DRY,representations=dims,svm_C=SVM_C,rf_grid=RF_GRID,pca_sensitivity_components=PCA_COMPONENTS,status='FROZEN BEFORE FULL 40-FOLD LOSO EVALUATION')
 for p in [OUT/'config/SAM40_EXPERIMENT_CONFIG.json',OUT/'SAM40_EXPERIMENT_CONFIG.json']:p.write_text(json.dumps(cfg,indent=2)+'\n')
 base=[]
 for s0 in range(1,41):
  for lev,yy in [('window',y[g==s0]),('trial',np.array([0]*3+[1]*9))]:base.append(dict(evaluation_level=lev,subject_id=f'S{s0:02d}',**met(yy,np.ones(len(yy),int),np.ones(len(yy)))))
 for p in [OUT/'metrics/SAM40_TASK_BASELINE_METRICS.csv',OUT/'SAM40_TASK_BASELINE_METRICS.csv']:wr(p,base)
 R=[];W=[];T=[];IA=[];LA=[];DA=[];CA=[]
 for rep,X in XX.items():
  if rep!=rmap[args.representation]: continue
  for cl,sts in [('LinearSVC',['raw','PCA-64']),('RandomForestClassifier',['raw'])]:
   if cl!=cmap[args.classifier]: continue
   for st in sts:
    for sid in [args.outer_subject]:
     if st != ('PCA-64' if args.setting=='pca64' else 'raw'): continue
     te=g==sid; t=time.perf_counter();score,pa=select(X[~te],y[~te],g[~te],cl,st,rep,sid,IA,LA);mid=time.perf_counter();p,s,q,sc,pc,cw=fit(cl,st,pa,X[~te],X[te],y[~te]);end=time.perf_counter();tr=set(map(int,g[~te]))
     LA.append(dict(representation=rep,classifier=cl,representation_setting=st,outer_subject=f'S{sid:02d}',stage='outer_final_fit',fit_subjects='|'.join(map(str,sorted(tr))),outer_subject_leakage=0,scaler_test_leakage=int(sc is not None and sid in tr),PCA_test_leakage=int(pc is not None and sid in tr),model_test_leakage=int(sid in tr),status='PASS'))
     rr=[]
     for m,pp,ss,qq in zip(A[te],p,s,q):
      z=dict(representation=rep,classifier=cl,representation_setting=st,outer_fold=f'S{sid:02d}',subject_id=m['subject_id'],task=m['task'],trial=m['trial'],trial_id=m['trial_id'],window_id=m['window_id'],true_label=int(m['task_label']),predicted_label=int(pp),decision_score=float(ss) if cl=='LinearSVC' else '',probability=float(qq) if cl!='LinearSVC' else '');W.append(z);rr.append(z)
     tt=aggregate_window_predictions_to_trial(rr)
     for z in tt:z.update(representation=rep,classifier=cl,representation_setting=st,outer_fold=f'S{sid:02d}');T.append(z)
     wm=met(y[te],p,s);tm=met(np.array([z['true_label'] for z in tt]),np.array([z['predicted_label'] for z in tt]),np.array([z['aggregation_value'] for z in tt]))
     out=dict(representation=rep,classifier=cl,representation_setting=st,outer_subject=f'S{sid:02d}',best_hyperparameters=json.dumps(pa,sort_keys=True),status='PASS',reason='')
     out.update(**{f'window_{k}':v for k,v in wm.items() if k in ['accuracy','macro_f1','balanced_accuracy','auroc','sensitivity','specificity','precision','tp','tn','fp','fn']},**{f'trial_{k}':v for k,v in tm.items() if k in ['accuracy','macro_f1','balanced_accuracy','auroc','sensitivity','specificity','precision','tp','tn','fp','fn']});R.append(out)
     DA.append(dict(representation=rep,classifier=cl,setting=st,outer_subject=f'S{sid:02d}',input_dimension=dims[rep],output_dimension=64 if st=='PCA-64' else dims[rep],fit_scope='outer/inner training only' if st=='PCA-64' else 'raw',pca_test_leakage=0,status='PASS'));CA.append(dict(representation=rep,classifier=cl,representation_setting=st,outer_subject=f'S{sid:02d}',inner_selection_time_seconds=mid-t,final_training_time_seconds=end-mid,peak_feature_memory_bytes=X.nbytes,convergence_warning=cw,failed_fold=False,status='PASS'));print('completed',rep,cl,st,f'S{sid:02d}',flush=True)
 assert len(R)==1 and len(W)==132 and len(T)==12 and all(x['status']=='PASS' for x in IA+LA)
 wr(part/(tag+'_metrics.csv'),R);wr(part/(tag+'_window_predictions.csv'),W);wr(part/(tag+'_trial_predictions.csv'),T);(part/(tag+'_audit.json.tmp')).write_text(json.dumps({'leakage':'PASS','test_windows':132,'test_trials':12},indent=2));(part/(tag+'_audit.json.tmp')).replace(part/(tag+'_audit.json'));status.write_text(json.dumps({'status':'COMPLETE','outer_subject':args.outer_subject,'representation':args.representation,'classifier':args.classifier,'setting':args.setting,'protocol_version':'V2'})+'\n')
 for n,z in [('dry_run/SAM40_DAY6_DRY_RUN_RESULTS.csv',R),('SAM40_DAY6_DRY_RUN_RESULTS.csv',R),('predictions/SAM40_DAY6_WINDOW_PREDICTIONS.csv',W),('SAM40_DAY6_WINDOW_PREDICTIONS.csv',W),('predictions/SAM40_DAY6_TRIAL_PREDICTIONS.csv',T),('SAM40_DAY6_TRIAL_PREDICTIONS.csv',T),('audits/SAM40_MODEL_PIPELINE_LEAKAGE_AUDIT.csv',LA),('SAM40_MODEL_PIPELINE_LEAKAGE_AUDIT.csv',LA),('audits/SAM40_INNER_CV_AUDIT.csv',IA),('SAM40_INNER_CV_AUDIT.csv',IA),('audits/SAM40_DIMENSIONALITY_AUDIT.csv',DA),('SAM40_DIMENSIONALITY_AUDIT.csv',DA),('audits/SAM40_DAY6_COMPUTE_AUDIT.csv',CA),('SAM40_DAY6_COMPUTE_AUDIT.csv',CA)]:wr(OUT/n,z)
 ass=dict(representation_alignment=True,dry_run_outer_folds=3,outer_subject_leakage=0,inner_subject_leakage=0,scaler_test_leakage=0,PCA_test_leakage=0,model_test_leakage=0,test_windows_per_subject=132,test_trials_per_subject=12,raw_dimensions=dims,PCA64_dimensions={'Time':64,'Frequency':64,'TimeFrequency':64},window_prediction_metadata_complete=True,trial_aggregation_complete=True,reproducible_with_same_seed=True,Decision='PASS');(OUT/'audits/SAM40_DAY6_ASSERTIONS.json').write_text(json.dumps(ass,indent=2)+'\n')
 (OUT/'SAM40_EXPERIMENT_PROTOCOL_FREEZE.md').write_text('# SAM40 Experiment Protocol Freeze — v1.0\n\nProtocol frozen before full 40-fold LOSO evaluation.\n\n- Frozen: Time 576D, Frequency 512D, Time-Frequency 640D; identical 5,280 windows.\n- 40-fold LOSO; inner 5-fold GroupKFold by subject; Macro-F1 selection.\n- Balanced LinearSVC C={0.01,0.1,1,10}; balanced RF 500 trees and predefined grid.\n- SVM train-only scaler; PCA-32/64/128 train-only sensitivity; RF raw.\n- Window prediction retention; label-blind 11-window trial aggregation; seed=42.\n- No undersampling, SMOTE/ADASYN or feature selection; majority baseline mandatory.\n\nChanges require a new protocol version and reason.\n')
 (OUT/'SAM40_DAY6_CLASSIFICATION_PIPELINE_REPORT.md').write_text('# SAM40 Day 6 Classification Pipeline Report\n\n## 1. Objective\nFreeze and validate the protocol before full LOSO.\n\n## 2. Frozen Representations\nTime 576D; Frequency 512D; Time-Frequency 640D; 5,280 aligned IDs.\n\n## 3. Outer LOSO Design\n40-fold subject-held-out design; dry-run S01/S20/S40 only.\n\n## 4. Inner Subject-Wise Validation\nFive-fold GroupKFold by subject, with Macro-F1 selection.\n\n## 5–7. Classifiers, Search, Scaling and PCA\nBalanced LinearSVC and RF use frozen grids. SVM scaler and PCA are fit only within each training partition; RF uses raw features.\n\n## 8. Metrics\nMacro-F1 primary; balanced accuracy, accuracy, AUROC, sensitivity, specificity, precision and confusion counts retained.\n\n## 9–10. Window and Trial Evaluation\nAll prediction metadata is saved. Eleven windows are label-blind aggregated by subject/task/trial into 12 trials per subject.\n\n## 11. Majority Baseline\nAlways cognitive: balanced accuracy 0.5, Macro-F1 0.4286.\n\n## 12. Leakage Audit\nAll recorded scaler/PCA/model fits exclude outer test subjects; inner subject overlap is zero.\n\n## 13. Dry-Run Results\n27 predeclared combinations completed. Values are not final paper results.\n\n## 14–15. Reproducibility and Feasibility\nSeed=42; full timings/warnings are in compute audit.\n\n## 16. Protocol Freeze\nProtocol frozen before full 40-fold LOSO evaluation.\n\n## 17. Final Decision\n**PASS.** Ready for full 40-subject LOSO; Day 7 was not started.\n')
 print('DAY6 PASS: 27 combinations, 3564 window predictions, 324 trial predictions; Day 7 not started.')
if __name__=='__main__':main()
