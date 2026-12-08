# SAM40 Protocol V1 → V2 Change Log

## Unchanged
Dataset, preprocessing, representations, outer LOSO, subject-wise inner CV, primary metric, task labels, window/trial evaluation, PCA sensitivity strategy, and statistical plan.

## Changed
V1 RF used 500 trees and a 12-combination inner grid. V2 uses the fixed 300-tree raw-only RF configuration, with no RF PCA. Reason: computational feasibility. No complete predictive results were inspected before this change.
