# SAM40 Experiment Protocol Freeze — V1

Protocol frozen before full 40-fold LOSO evaluation.

- Frozen representations: Time 576D, Frequency 512D, and Time-Frequency 640D, using identical windows.
- Outer evaluation: 40-fold LOSO; inner validation: 5-fold subject-grouped validation; Macro-F1 selection.
- Models: balanced LinearSVC with C={0.01,0.1,1,10}; balanced Random Forest, 500 trees, finite inner grid.
- SVM uses train-only scaling; PCA sensitivity is train-only; RF uses raw features.
- No undersampling, synthetic oversampling, or feature selection.
