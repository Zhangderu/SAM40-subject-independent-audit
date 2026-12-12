# Subject-Independent Audit of EEG Stress Decoding on SAM40

Code, protocol records, frozen permutation statistics (B = 603), and figure scripts accompanying:

> **Beyond task labels: A subject-independent audit of EEG-based stress-rating discrimination in SAM40**  
> Deru Zhang†*, Zhili Song†  
> Faculty of Intelligent Technology, Shanghai Institute of Technology, Shanghai 201418, China  
> † Equal contribution. * Corresponding author: Deru Zhang, `2649228082@qq.com`.

## 1. Results and scope

Primary accuracy is the equal-weight mean of 40 held-out participant accuracies, not pooled pair accuracy.

| Predictor or contrast                            | Observed result         | B = 603 inference                                                            |
| ------------------------------------------------ | ----------------------- | ---------------------------------------------------------------------------- |
| Task/trial-order baseline                        | 54.47%                  | Descriptive bootstrap interval: 44.71%–63.95%                                |
| Six EEG configurations                           | 43.56%–53.37%           | All raw above-chance p ≥ 0.2086                                              |
| Highest EEG: time-frequency / PCA64              | 53.37%                  | Against chance: raw p = 0.2086; max-stat p = 0.6672                          |
| Time-frequency / PCA64 minus order               | −1.10 percentage points | Raw p = 0.5281; max-stat p = 0.7964; descriptive interval: −11.46 to 9.59 pp |
| Separate trial-classification C-grid sensitivity | AUROC up to 0.8898      | Holm-adjusted p ≥ 0.1909                                                     |

This corrects the previous README's above-chance significance claim and outdated permutation values. Neither above-chance EEG performance nor EEG superiority over order was established at this snapshot. Observed order rankings do not prove population-level superiority, equivalence, or absence of neural stress information. Findings concern this SAM40 cohort, rating target, feature extraction, and linear classifiers, not other EEG stress-recognition datasets or methods. Standalone EEG-versus-order comparison is not a joint-model test of conditional incremental value.

## 2. Pair construction and sample size

The aligned feature stores contain 5,280 windows from 480 epochs (40 participants × four conditions × three repetitions). Only 360 cognitive-task epochs have ratings used here; relaxation supplies no rating pairs.

- Average eleven window feature vectors within each trial.
- Within each participant and task, use chronological pairs T1_vs_T2, T1_vs_T3, T2_vs_T3.
- Input: `x_trial_b - x_trial_a` for a < b. Label 1 means `rating_b > rating_a`; label 0 means lower. Exclude ties. No reverse-pair augmentation.
- 360 candidate pairs minus 65 ties leave 295 eligible pairs: arithmetic 98, mirror recognition 100, Stroop 97. All 40 participants contribute.

All models use identical eligible indices, orientation, and labels. Pairs reuse trials: 295 pairs are not 295 independent observations. The aggregation unit is N = 40 participants; LOSO fold estimates also share training participants. Counts are explicitly checked in `supplementary_experiments/trial_nested_validation/day10_pairwise_dryrun.py`.

## 3. Trial-order baseline

`DictVectorizer` fits separate one-hot indicators for `task` and `pair_type` on outer training data: three task categories and three trial-pair categories. Inputs contain no EEG, participant ID, rating magnitude, or task-by-position interaction.

`LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` uses L2-regularized defaults (C = 1, intercept). It fits the 39 training participants without inner tuning and predicts the held-out participant. Ratings determine eligibility and labels, not predictor features. It learns task- and pair-position-associated rating-direction tendencies rather than assuming later trials always have higher stress.

## 4. Nested participant-grouped validation

Forty outer LOSO folds hold out all pairs of one participant. Within the other 39 participants, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` groups by participant ID and approximately stratifies pair labels. Every participant's tasks and pairs stay together; inner training/validation participants are disjoint, and the outer participant never enters tuning. Each training participant supplies inner validation predictions once.

C candidates are `{0.01, 0.1, 1, 10}`. Each inner split fits a fresh `StandardScaler`, optional `PCA(n_components=64, random_state=42)`, and `LinearSVC(class_weight="balanced", max_iter=10000, random_state=42)`. Select C using participant-equal-weight accuracy from concatenated inner out-of-fold predictions; ties favor smaller C. Refit on all 39 outer training participants, then test. RAW means standardized features without PCA.

Separate trial-classification C-grid results do not test regularization sensitivity of rating-pair discrimination. Other exploratory protocol-comparison scripts are not substitutes for the main pairwise LOSO engine.

## 5. Feature reproducibility

After the released preprocessing, feature builders apply trial-local fourth-order Butterworth 1–45 Hz filtering in second-order sections with zero-phase `sosfiltfilt`. Sampling is 128 Hz over 32 channels and 25-s epochs. Eleven 4-s windows (512 samples) start every 2 s (256 samples), from 0 to 20 s. Raw stores are not globally learned-scaled.

- **Time, 576 dimensions:** 18 features/channel: mean, standard deviation, variance, RMS, median, minimum, maximum, range, mean absolute value, interquartile range, bias-corrected skewness/Fisher kurtosis, Hjorth mobility/complexity, zero-crossing rate, line length, and mean absolute value/standard deviation of first differences. Hjorth activity duplicates variance and is excluded. The source's introductory comment saying 19 is stale; actual extraction and validation use 18.
- **Frequency, 512 dimensions:** Welch PSD, Hann window, 256-sample segments, 128-sample overlap, constant detrending, density scaling. Trapezoidal weights integrate delta [1,4), theta [4,8), alpha [8,13), beta [13,30), gamma [30,45] Hz over 1–45 Hz. Per channel: five absolute and five relative powers, normalized spectral entropy, centroid, 90% spectral edge, theta/alpha, beta/alpha, theta/beta ratios.
- **Time-frequency, 640 dimensions:** Primary features are relative STFT powers, not wavelets. Hann window, nperseg = 128, noverlap = 64, nfft = 128, no detrending, no boundary extension/padding, one-sided PSD scaling. Seven frames split chronologically into four bins (2, 2, 2, 1). Frame-averaged powers are integrated into the same five bands and divided by total 1–45 Hz power within each bin. Flatten channel → band → time: 32 × 5 × 4.

Exact formulas and safeguards: `src/time_features.py`, `frequency_features.py`, `psd_utils.py`, `time_frequency_features.py`, `stft_utils.py`, `preprocessing.py`, and `config.py`. Package versions: `requirements-restored.txt`. Trial averaging precedes differencing and fold-fitted scaling/PCA.

## 6. Why B = 603, and what it does not establish

The planned schedule was 999 permutations. B = 603 is the completed-run archive available at the existing-results snapshot, not a prespecified stopping count or a completed 999-run analysis. `SAM40_EXISTING_STATS_20261208_115831_982435/SNAPSHOT.json` lists IDs **1–431, 563–648, 782–870**, not the first 603 consecutive IDs, and has an empty snapshot error list.

All reported permutation tables and figures use that fixed set. Available records do not establish why other IDs were incomplete or prove completion independent of runtime-related properties. `METHODS_AND_LIMITS.json` flags completion-related selection and the need to review cross-permutation protocol consistency. Freezing ensures traceability, not an outcome-independent stopping mechanism. No resource-limit or significance-based stopping reason is invented.

Each replicate shuffles ratings within participant × task blocks, rebuilds non-tied pairs, and refits all six nested-LOSO EEG pipelines and the baseline. Seed scheme: `SeedSequence([20261112, permutation_id])`. One-sided add-one p-values and directional maximum-statistic adjustment are computed separately within each six-configuration family (EEG minus chance; EEG minus order). Exact 95% Clopper–Pearson intervals quantify Monte Carlo tail-probability uncertainty, not completion-selection uncertainty. The rating-shuffle reference is not a general test of equal model performance; serial dependence can affect its exchangeability assumption.

Bootstrap intervals use 50,000 paired participant resamples (seed 20261208) of fixed held-out values without refitting. These unadjusted descriptive intervals do not account for shared LOSO training sets.

## 7. Files and reproduction

- `src/`: preprocessing, feature extraction, validation, leakage audits.
- `supplementary_experiments/trial_nested_validation/`: pairwise engine, baseline, permutation scripts, separate exploratory protocols.
- `SAM40_EXISTING_STATS_20261208_115831_982435/`: frozen observed metrics, null draws, test results, snapshot and limitations metadata.
- `SAM40_PAPER_FIGURES_REVISED_B603/`: figure-generation script and source tables; `Table2_permutation_tests.tex` contains the reported p-values.
- Protocol freeze records and changelog preserve historical decisions; later exploration is not prespecified confirmation.
- `RELEASE_MANIFEST.csv` indexes the original archived release. This documentation update does not regenerate that manifest.

### Existing results, without EEG recordings

Install `numpy`, `pandas`, `matplotlib`, and `scipy`; environment versions are in `requirements-restored.txt`. Inspect frozen `OBSERVED_METRICS.csv` and `SNAPSHOT_TEST_RESULTS.csv`. Use `SAM40_PAPER_FIGURES_REVISED_B603/make_sam40_paper_figures.py` to regenerate displays from existing results, not to run new permutations.

### Full re-execution

Download SAM40 from the original authors; recordings are not redistributed here. Review `src/config.py`, expected `Data/` layout, rating audit, aligned metadata, and feature-store prerequisites before using builders and training/permutation scripts. Installing dependencies alone is insufficient. No training or additional permutation runs were performed for this documentation revision.

Ghosh et al. (2022), *SAM 40: Dataset of low cost single-channel / 32-channel EEG recordings of 40 subjects during stress-inducing tasks*. Data in Brief, 40, 107772. <https://doi.org/10.1016/j.dib.2021.107772>  
Dataset: <https://doi.org/10.6084/m9.figshare.14562090>
