# SAM40 Experiment Protocol Freeze — V2

Protocol V1 date: 2026-10-13. V2 date: 2026-10-13.

Protocol V2 was defined before inspection of any complete Day 6 or Day 7 predictive results. The revision was motivated exclusively by computational feasibility in the execution environment, not by observed classifier performance.

Unchanged: frozen Time (576D), Frequency (512D), and Time-Frequency (640D) representations; labels; 40-fold LOSO; subject-wise inner validation; train-only scaling/PCA; Macro-F1 selection; metrics; trial aggregation; seed 42.

Changed: LinearSVC is primary. RF is a raw-feature robustness model only: 300 trees, max_depth=None, max_features=sqrt, min_samples_leaf=5, balanced classes, seed 42, n_jobs=1; no RF inner tuning or PCA. This change is solely computational feasibility.
