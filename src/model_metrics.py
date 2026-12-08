"""Safe binary metrics with explicit reasons for unavailable AUROC."""
from __future__ import annotations
import numpy as np

def binary_metrics(y_true,y_pred,score=None):
 y=np.asarray(y_true,dtype=int);p=np.asarray(y_pred,dtype=int);tp=int(((y==1)&(p==1)).sum());tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum())
 sens=tp/(tp+fn) if tp+fn else float('nan');spec=tn/(tn+fp) if tn+fp else float('nan');prec=tp/(tp+fp) if tp+fp else 0.0;f1p=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0;f1n=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.0
 out={'accuracy':float(np.mean(y==p)),'macro_f1':(f1p+f1n)/2,'balanced_accuracy':(sens+spec)/2,'sensitivity':sens,'specificity':spec,'precision':prec,'tp':tp,'tn':tn,'fp':fp,'fn':fn,'auroc':float('nan'),'auroc_reason':''}
 if score is None:out['auroc_reason']='No continuous score supplied'
 elif len(np.unique(y))<2:out['auroc_reason']='Only one true class present'
 else:
  # Mann–Whitney rank AUC, avoiding a hard dependency for baseline/preflight.
  s=np.asarray(score,float);order=np.argsort(s);ranks=np.empty(len(s));ranks[order]=np.arange(1,len(s)+1); pos=y==1;out['auroc']=(ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum())
 return out
