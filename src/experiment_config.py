"""Frozen Day-6 protocol constants. Do not tune these from outer-test results."""
from pathlib import Path
from config import PROJECT_ROOT

RANDOM_SEED=42
OUTER_SUBJECTS=list(range(1,41))
DRY_RUN_SUBJECTS=[1,20,40]
INNER_SPLITS=5
PRIMARY_METRIC='macro_f1'
SVM_C=[0.01,0.1,1.0,10.0]
RF_GRID={'n_estimators':[500],'max_depth':[None,10,20],'max_features':['sqrt',0.5],'min_samples_leaf':[1,5]}
PCA_COMPONENTS=[32,64,128]
REPRESENTATIONS={
 'Time':PROJECT_ROOT/'representation_outputs'/'time_domain'/'SAM40_TIME_FEATURES.npz',
 'Frequency':PROJECT_ROOT/'representation_outputs'/'frequency_domain'/'SAM40_FREQ_FEATURES.npz',
 'TimeFrequency':PROJECT_ROOT/'representation_outputs'/'time_frequency'/'SAM40_TF_RELATIVE_FEATURES.npz'}
