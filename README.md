# Subject-Independent Audit of EEG Stress Decoding on SAM40

Code, protocol freeze records, frozen permutation statistics ($B = 603$), and figure generation scripts accompanying our manuscript:

> **Auditing Subject-Independent EEG Stress Decoding Against Task- and Trial-Order Baselines on SAM40**  
> Deru Zhang$^{\dagger}$, Zhili Song$^{\dagger,*}$  
> Faculty of Intelligent Technology, Shanghai Institute of Technology, Shanghai 201418, China  
> $^{\dagger}$These authors contributed equally to this work.  
> $^{*}$Corresponding author: `ZLSong@sit.edu.cn`

---

## 1. Overview

Apparent cross-subject EEG stress decoding performance can be inflated when evaluation targets mix distinct cognitive tasks or ignore systematic rating drift across repeated trials. This repository implements a controlled methodological audit on the 40-participant **SAM40** dataset using:

1. **Nested 40-fold leave-one-subject-out (LOSO) cross-validation** across time-domain, frequency-domain, and time-frequency representations (with and without 64-component PCA).
2. **Within-subject, within-task non-tied stress-rating pair discrimination**, isolating self-reported stress differences from task-identity confounds.
3. **A zero-EEG `Task_trial_order_baseline`**, quantifying the accuracy achievable solely from fixed task/trial ordering without brain signals.
4. **Full-pipeline `(participant × task)` block-restricted rating permutation inference** ($B = 603$ frozen completed snapshot) with Phipson–Smyth $+1$ empirical $p$-values, directional Westfall–Young `max-stat` family-wise error control across the six EEG configurations, and Clopper–Pearson 95% Monte Carlo intervals.

### Key Empirical Summary

| Evaluation Target / Comparison | Best / Reference Result | Statistical Summary ($B = 603$ Snapshot) |
|---|---|---|
| **Zero-EEG `Task_trial_order_baseline`** | **54.47%** equal-weight pair accuracy | 95% subject bootstrap CI: `[44.71%, 63.95%]` |
| **Best EEG configuration (`time_frequency` + `pca64`)**&#8203; | **53.37%** equal-weight pair accuracy | Exceeds 50% chance ($p_{\text{raw}} = 0.0033$, $p_{\text{FWER}} = 0.0116$) |
| **EEG minus `Task_trial_order_baseline` (`time_frequency` + `pca64`)**&#8203; | **-1.10 percentage points** | Descriptive 95% bootstrap CI: `[-11.46, 9.59]` pp; $p_{\text{raw}} = 0.6788$, $p_{\text{FWER}} = 0.9685$ |
| **Trial-level classification SVM $C$-grid sensitivity** | AUROC up to **0.8898** | Holm-adjusted $p \ge 0.1909$ across representations |

**Interpretation boundary:**&#8203; Under strict within-task pairwise evaluation, the evaluated linear/PCA EEG pipelines exceed random guessing for several configurations, **but do not establish predictive superiority over the zero-EEG task-and-trial-order baseline**. Because the descriptive confidence interval spans both negative and positive values, this finding demonstrates an unestablished advantage rather than statistical equivalence or the absence of stress-related neural signals.

---

## 2. Repository Structure

All 145 archived project files are indexed with byte sizes and SHA-256 checksums in `RELEASE_MANIFEST.csv`.

```text
.
├── src/                                                # Core preprocessing, feature extraction, nested LOSO & leakage audits
├── supplementary_experiments/
│   └── trial_nested_validation/                        # Within-task pairwise protocols, order baseline & permutation runners
├── SAM40_EXISTING_STATS_20261208_115831_982435/        # Frozen B = 603 statistical snapshot & methodological limits
│   ├── OBSERVED_METRICS.csv                            # Subject-equal-weight observed accuracies & bootstrap CIs
│   ├── SNAPSHOT_TEST_RESULTS.csv                       # Empirical p-values, max-stat FWER & Clopper-Pearson MC CIs
│   ├── eeg_minus_chance_NULL.csv                       # Permutation null draws against 50% chance (B = 603)
│   ├── eeg_minus_trial_order_NULL.csv                  # Permutation null draws against trial-order baseline (B = 603)
│   ├── SNAPSHOT.json                                   # Frozen snapshot metadata
│   └── METHODS_AND_LIMITS.json                         # Documented statistical scope and inferential caveats
├── SAM40_PAPER_FIGURES_REVISED_B603/                   # Manuscript figures (Fig 1-2, Fig S1-S4), LaTeX/CSV tables & script
│   ├── make_sam40_paper_figures.py                     # Rebuilds figures and formatted tables from frozen snapshot
│   ├── Table1_observed_performance.csv                 # Exact values reported in Manuscript Table 1
│   ├── Table2_frozen_permutation_results.csv           # Exact values reported in Manuscript Table 2
│   ├── PARTICIPANT_CONTRASTS.csv                       # Subject-level paired accuracy contrasts (N = 40)
│   └── SOURCE_RESULTS.zip                              # Bundled source summaries used for figure/table rendering
├── SAM40_EXPERIMENT_PROTOCOL_FREEZE_V1.md              # Initial protocol freeze record
├── SAM40_EXPERIMENT_PROTOCOL_FREEZE_V2.md              # Updated protocol freeze record
├── SAM40_PROTOCOL_CHANGELOG.md                         # Audit trail of protocol revisions
├── requirements-restored.txt                           # Python package versions from the execution environment
└── RELEASE_MANIFEST.csv                                # SHA-256 integrity manifest for all 145 source files
```

---

## 3. Reproducibility Scope and Data Availability

### 3.1 Raw EEG Dataset (External Source)
Raw `.mat` EEG recordings are **not redistributed** in this repository. To run full feature extraction and nested LOSO training from raw signals, obtain the public SAM40 dataset from the original authors:

- Ghosh, R., Deb, N., Sengupta, K., Phukan, A., Choudhury, N., Kashyap, S., Phadikar, S., Saha, R., Das, P., Sinha, N., & Dutta, P. (2022). *SAM 40: Dataset of low cost single-channel / 32-channel EEG recordings of 40 subjects during stress-inducing tasks*. **Data in Brief**, 40, 107772. https://doi.org/10.1016/j.dib.2021.107772

### 3.2 Direct Verification of Manuscript Tables and Figures (No Raw EEG Required)
Reviewers and readers can directly inspect all summary statistics and regenerate Manuscript Figures 1–2, Supplementary Figures S1–S4, and Tables 1–2 without downloading the raw `.mat` files:

1. Install core plotting and tabular dependencies (`numpy`, `pandas`, `matplotlib`, `scipy`; exact environment versions are recorded in `requirements-restored.txt`).
2. Inspect the frozen $B = 603$ statistical outputs in `SAM40_EXISTING_STATS_20261208_115831_982435/SNAPSHOT_TEST_RESULTS.csv` and `OBSERVED_METRICS.csv`.
3. Run `SAM40_PAPER_FIGURES_REVISED_B603/make_sam40_paper_figures.py` to regenerate all publication figures and CSV/LaTeX tables from the frozen statistical snapshot.

### 3.3 Full Pipeline Re-execution (Requires Raw SAM40 Data)
When re-running preprocessing, feature extraction (`src/`), or permutation workers (`supplementary_experiments/trial_nested_validation/`) from raw SAM40 `.mat` recordings, place the extracted dataset under the expected local `Data/` directory structure and review path configurations in `src/config.py` before execution.

---

## 4. Documented Methodological Notes

As recorded in `SAM40_EXISTING_STATS_20261208_115831_982435/METHODS_AND_LIMITS.json`:
- **Permutation snapshot ($B = 603$):**&#8203; Reported permutation $p$-values correspond to the frozen audit of $B = 603$ completed full-pipeline permutations rather than an idealized 999-run completion; Monte Carlo estimation uncertainty is explicitly quantified via exact 95% Clopper–Pearson intervals.
- **Subject-level bootstrap intervals:**&#8203; 95% confidence intervals are descriptive percentile intervals from 50,000 paired subject resamples (seed `20261208`) over fixed outer-fold predictions and do not refit overlapping LOSO training sets.
