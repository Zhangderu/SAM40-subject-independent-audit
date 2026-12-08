"""Label-blind trial aggregation for future outer-test prediction records."""
from __future__ import annotations
from collections import defaultdict
import numpy as np

def aggregate_window_predictions_to_trial(rows):
 """Average score/probability by subject/task/trial; no true labels inform aggregation."""
 groups=defaultdict(list)
 for r in rows:groups[(r['subject_id'],r['task'],r['trial'])].append(r)
 out=[]
 for key,items in sorted(groups.items()):
  if len(items)!=11:raise ValueError(f'Trial {key} has {len(items)}, not 11 windows')
  scores=[float(x['decision_score']) for x in items if x.get('decision_score','')!='']
  probs=[float(x['probability']) for x in items if x.get('probability','')!='']
  value=float(np.mean(scores if scores else probs)); threshold=0.0 if scores else 0.5
  out.append({'subject_id':key[0],'task':key[1],'trial':key[2],'trial_id':items[0]['trial_id'],'true_label':items[0]['true_label'],'predicted_label':int(value>=threshold),'aggregation_value':value,'aggregation_type':'mean_decision_score' if scores else 'mean_probability','n_windows':len(items)})
 return out
