"""Subject-first split generation and leakage assertions independent of model backend."""
from __future__ import annotations
import numpy as np

def group_folds(subjects,n_splits=5):
 """Deterministic group-only equivalent for auditing; sklearn GroupKFold is used by runner when installed."""
 groups=np.array_split(np.asarray(sorted(subjects)),n_splits)
 for val in groups:
  val=set(map(int,val));train=set(subjects)-val;yield train,val

def audit_outer_inner(metadata,test_subject,n_splits=5):
 allsub=set(map(int,metadata['subject_id']));train=allsub-{test_subject};out=[]
 for k,(itr,ival) in enumerate(group_folds(train,n_splits),1):
  out.append({'outer_subject':f'S{test_subject:02d}','inner_fold':k,'outer_train_subjects':'|'.join(f'S{x:02d}' for x in sorted(train)),'inner_train_subjects':'|'.join(f'S{x:02d}' for x in sorted(itr)),'inner_validation_subjects':'|'.join(f'S{x:02d}' for x in sorted(ival)),'inner_subject_leakage':len(itr&ival),'outer_test_in_inner_train':test_subject in itr,'outer_test_in_inner_validation':test_subject in ival,'status':'PASS' if not (itr&ival) and test_subject not in itr and test_subject not in ival else 'FAIL'})
 return out
