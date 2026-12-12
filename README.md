Subject-Independent Audit of EEG Stress Decoding on SAM40
Code, protocol records, frozen permutation statistics (B = 603), and
figure scripts accompanying:
Beyond task labels: A subject-independent audit of EEG-based
stress-rating discrimination in SAM40
Deru Zhang†*, Zhili Song†
Faculty of Intelligent Technology, Shanghai Institute of Technology,
Shanghai 201418, China
† Equal contribution. * Corresponding author: Deru Zhang,
2649228082@qq.com.

1. Research question and study design
EEG stress-decoding studies often classify the experimental task being
performed. Task-condition recognition, however, does not by itself
establish that EEG tracks a participant's perceived stress. In
repeated-task experiments, task identity and the position of a trial
pair in the repeated sequence may also carry information about rating
direction, even when no EEG is used.

This study evaluates a more specific target: whether EEG features
distinguish which of two repetitions of the same task, performed by the
same participant, received the higher subjective stress rating. The
evaluation links four elements:
1. Target definition: construct chronological, within-participant
   and within-task rating pairs, excluding ties.
2. Validation design: compare random-pair, subject-task grouped,
   and leave-one-subject-out (LOSO) evaluation.
3. Matched comparator: compare EEG pipelines with a
   task-and-pair-position logistic baseline on identical held-out
   pairs.
4. Statistical inference: use full-pipeline rating permutations to
   evaluate EEG performance against nominal chance and the non-EEG
   baseline.
The three-protocol comparison and the primary LOSO/permutation analysis
are separate frozen experiments. The first quantifies how pair
allocation changes estimated performance; the second provides the main
unseen-participant EEG-versus-schedule comparison.
2. Main findings
Primary accuracy is the equal-weight mean of the 40 held-out
participant accuracies, not pooled pair accuracy. The participant is
the group-level aggregation unit because multiple pair observations
reuse trial recordings and participants contribute different numbers of
eligible pairs.
2.1 Validation protocol comparison
The frozen protocol-comparison experiment evaluated six EEG
configurations under three outer validation protocols, completing
540/540 EEG configurations and 90/90 matched baseline
configurations.
  EEG               Random Pair   Subject-Task     LOSO (%)     Random −     Random −
configuration             (%)    Grouped (%)              Grouped (pp)    LOSO (pp)
  Time / RAW              61.21          50.47        50.50       +10.73       +10.71

  Time / PCA64            56.81          49.78        47.31        +7.03        +9.50

  Frequency / RAW         64.47          53.52        52.00       +10.95       +12.47

  Frequency /             55.00          48.20        43.48        +6.80       +11.52
PCA64                                                                  

  Time-frequency /        63.77          51.72        49.62       +12.05       +14.15
RAW                                                                    
Time-frequency /        57.35          51.27        53.37        +6.08        +3.98
PCA64
Random-pair validation exceeded Subject-Task Grouped by 6.08–12.05
percentage points across all six configurations; all six paired
comparisons remained significant after Holm correction (adjusted
p = 5.97 × 10⁻⁵ to 0.00333). Random Pair exceeded LOSO by
3.98–14.15 points, with five of six comparisons remaining significant
after correction. Subject-Task Grouped and LOSO differed by −2.10 to
+4.72 points; none of these six comparisons was significant after Holm
correction.

This pattern is consistent with the dependence created by pair
construction: the three pair rows in a participant-task block reuse the
same three trial recordings. Random pair-row allocation can distribute
related examples across training and test sets, whereas Subject-Task
Grouped keeps each participant-task block intact. Only LOSO holds out
the participant entirely.
2.2 Primary LOSO comparison: EEG and the non-EEG baseline
The primary analysis used nested 40-fold LOSO. The
task-and-pair-position logistic baseline used no EEG features and
achieved 54.47% participant-equal-weight accuracy (descriptive 95%
subject-bootstrap interval: 46.20%–62.44%). The six EEG pipelines
achieved 43.56%–53.37%.
  EEG configuration                   EEG accuracy (%)       EEG − baseline (pp)
  Time / RAW                                     48.48                     −5.99

  Time / PCA64                                   46.81                     −7.66

  Frequency / RAW                                51.10                     −3.37

  Frequency / PCA64                              43.56                    −10.91

  Time-frequency / RAW                           50.47                     −4.00

  Time-frequency / PCA64                         53.37                     −1.10
Task-and-pair-position                   54.47             Reference
baseline (no EEG)
The strongest EEG configuration was Time-frequency / PCA64 at 53.37%,
which was 1.10 percentage points below the baseline. The observed
ranking describes these held-out predictions; it does not establish
population-level superiority, equivalence, or the absence of neural
stress information.
2.3 Full-pipeline rating-permutation inference
The frozen archive contains B = 603 completed full-pipeline rating
permutations. No EEG configuration showed statistically significant
performance above nominal 50% chance or above the matched
task-and-pair-position baseline.
  EEG                Raw p: EEG −       Max-stat   Raw p: EEG −       Max-stat
configuration            chance     adjusted p       baseline     adjusted p
  Time / RAW               0.6540         0.9801         0.7881         0.9735

  Time / PCA64             0.7831         0.9901         0.8642         0.9868

  Frequency / RAW          0.4106         0.8874         0.6639         0.9056

  Frequency /              0.9305         1.0000         0.9454         0.9950
PCA64                                                         

  Time-frequency /         0.4503         0.9189         0.6772         0.9288
RAW                                                           
Time-frequency /         0.2086         0.6672         0.5281         0.7964
PCA64
The minimum marginal directional p-values were 0.2086 against chance
and 0.5281 against the baseline. The six-configuration
maximum-statistic adjustment was performed separately within each
contrast family.
2.4 Auxiliary trial-classification C-grid sensitivity
The C-grid experiment is a separate trial-level classification
sensitivity analysis; it does not test regularization sensitivity for
the primary within-task rating-pair target.

Across 40 participants and three feature domains (120 configurations),
the original SVM grid selected its minimum C = 0.01 in 120/120
configurations. The expanded grid selected a smaller C in 119/120
configurations: 0.0001 in 9, 0.0003 in 84, 0.001 in 20, 0.003 in
6, and 0.01 in 1 configuration.
  Feature domain        Macro-F1: Holm-adjusted p         AUROC: Holm-adjusted p
Original →      (Macro-F1)     Original →         (AUROC)
Expanded                       Expanded 
  Time                   0.5736 →          0.1909       0.8241 →          0.7894
0.6274                         0.8398 

  Frequency              0.6408 →          0.3899       0.8657 →          0.9637
0.6725                         0.8898 
Time-frequency         0.7147 →          0.9637       0.8824 →          0.9637
0.7234                         0.8898
None of the six paired tests remained significant after Holm correction.
This auxiliary result informs model-selection sensitivity but does not
change the primary rating-pair conclusion.
2.5 Interpretation and scope
The results support three dataset-specific observations:
- Random-pair splitting produced higher estimates than the two grouped
  protocols in this pairwise benchmark.
- Under unseen-participant LOSO, the task-and-pair-position baseline
  scored above all six tested standalone EEG pipelines.
- The full-pipeline permutation analysis did not establish an EEG
  advantage over nominal chance or the matched baseline.
These findings concern the SAM40 cohort, the within-task rating-pair
target, the released preprocessing, the evaluated feature
representations, and the tested linear classifiers. The standalone
EEG-versus-baseline comparison is not a joint-model test of conditional
incremental value. It does not establish that EEG contains no
stress-related information, nor does it determine the ranking of other
datasets, targets, or model families.
3. Pair construction and sample size
The aligned feature stores contain 5,280 windows from 480 epochs
(40 participants × 4 conditions × 3 repetitions). Only the 360
cognitive-task epochs have ratings used here; relaxation contributes no
rating pairs.
- Average the eleven window-level feature vectors within each trial.
- Within each participant and cognitive task, construct chronological
  pairs: T1_vs_T2, T1_vs_T3, and T2_vs_T3.
- For chronological pair a < b, use the EEG input
  x_trial_b - x_trial_a.
- Label 1 when rating_b > rating_a; label 0 when
  rating_b < rating_a.
- Exclude tied ratings. Do not add reverse-pair augmentation.
The 360 candidate pairs minus 65 ties yield 295 eligible pairs:
arithmetic 98, mirror recognition 100, and Stroop 97. All 40
participants contribute eligible pairs. Every predictor uses the same
eligible indices, orientation, and labels.

The three pair rows within a participant-task block share trial
observations. Thus, 295 pairs are not 295 independent observations.
The aggregation unit is N = 40 participants; LOSO fold estimates also
share training participants. Pair counts are checked in
supplementary_experiments/trial_nested_validation/day10_pairwise_dryrun.py.
4. Predictors and validation
4.1 Task-and-pair-position baseline
DictVectorizer fits separate one-hot indicators for:
- task: arithmetic, mirror recognition, or Stroop;
- pair_type: T1_vs_T2, T1_vs_T3, or T2_vs_T3.
The predictor is
LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
with L2-regularized defaults (C = 1, intercept). It is fitted on the
39 outer-training participants and predicts the held-out participant.
The baseline uses no EEG, participant ID, rating magnitude, or
task-by-pair-position interaction. Ratings determine pair eligibility
and labels, not predictor features. The model learns task- and
pair-position-associated rating-direction tendencies; it does not assume
that later trials always have higher stress ratings.
4.2 Three outer validation protocols
The protocol-comparison experiment used the same 295 eligible pairs:
- Random Pair: repeated stratified five-fold splitting of pair
  rows, using five outer seeds (42–46).
- Subject-Task Grouped: repeated StratifiedGroupKFold, grouping
  by participant × task, also using five seeds and five folds per
  seed.
- LOSO: 40 outer folds, each holding out all eligible pairs from
  one participant.
Random Pair and Subject-Task Grouped allow a participant to contribute
observations to both training and test sets; only LOSO evaluates a
participant absent from model fitting. Each protocol evaluated three
feature domains (time, frequency, time-frequency) under RAW and PCA64
settings. The frozen comparison completed 540/540 EEG configurations
and 90/90 matched baseline configurations. Outer and inner assignments
were frozen before model fitting.
4.3 Primary nested LOSO model selection
For the primary LOSO analysis, each outer fold trains on 39 participants
and tests on the held-out participant. Inner model selection uses
five-fold StratifiedGroupKFold grouped by participant ID. All pairs
from one participant remain in one inner fold, and the outer test
participant is excluded from every inner fit.

The SVM candidates are C = {0.01, 0.1, 1, 10}. Each inner split fits a
fresh StandardScaler, optional
PCA(n_components=64, random_state=42), and
LinearSVC(class_weight="balanced", max_iter=10000, random_state=42).
Select C using equal-weight participant accuracy from concatenated inner
out-of-fold predictions; ties favor the smaller C. Refit the selected
pipeline on all 39 outer-training participants, then evaluate the
held-out participant. RAW means standardized features without PCA.

The auxiliary trial-classification C-grid experiment is separate from
this primary rating-pair model-selection procedure.
5. EEG feature extraction and reproducibility
After the released preprocessing, feature builders apply trial-local
fourth-order Butterworth 1–45 Hz filtering in second-order sections
with zero-phase sosfiltfilt. Sampling is 128 Hz over 32 channels and
25-s epochs. Eleven 4-s windows (512 samples) start every 2 s (256
samples), from 0 to 20 s. Raw stores are not globally learned-scaled.
- Time, 576 dimensions: 18 features per channel: mean, standard
  deviation, variance, RMS, median, minimum, maximum, range, mean
  absolute value, interquartile range, bias-corrected skewness/Fisher
  kurtosis, Hjorth mobility/complexity, zero-crossing rate, line
  length, and mean absolute value/standard deviation of first
  differences. Hjorth activity duplicates variance and is excluded.
  The source's introductory comment saying 19 is stale; actual
  extraction and validation use 18.
- Frequency, 512 dimensions: Welch PSD, Hann window, 256-sample
  segments, 128-sample overlap, constant detrending, density scaling.
  Trapezoidal weights integrate delta [1,4), theta [4,8), alpha
  [8,13), beta [13,30), and gamma [30,45] Hz over 1--45 Hz. Per
  channel: five absolute and five relative powers, normalized spectral
  entropy, centroid, 90% spectral edge, theta/alpha, beta/alpha, and
  theta/beta ratios.
- Time-frequency, 640 dimensions: primary features are relative
  STFT powers, not wavelets. Hann window, nperseg = 128,
  noverlap = 64, nfft = 128, no detrending, no boundary
  extension/padding, one-sided PSD scaling. Seven frames are split
  chronologically into four bins (2, 2, 2, 1). Frame-averaged powers
  are integrated into the same five bands and divided by total 1--45
  Hz power within each bin. Flatten order: channel → band → time
  (32 × 5 × 4).
Exact formulas and numerical safeguards are implemented in
src/time_features.py, frequency_features.py, psd_utils.py,
time_frequency_features.py, stft_utils.py, preprocessing.py, and
config.py. Trial averaging precedes pair differencing and fold-fitted
scaling/PCA. Package versions are recorded in
requirements-restored.txt.
6. Full-pipeline permutation archive and statistical inference
6.1 Frozen archive and ID convention
The planned schedule was 999 permutations. The frozen existing-results
snapshot contains B = 603 completed runs; it is not a completed
999-run analysis and 603 was not a prespecified stopping count.

SAM40_EXISTING_STATS_20261208_115831_982435/SNAPSHOT.json records the
following ID intervals using left-closed, right-open notation:

  Recorded interval   Included IDs     Number of runs
  [1, 431)          1--430                      430
[563, 648)        563--647                     85
[782, 870)        782--869                     88
Total                                   603

The upper endpoint of each interval is excluded. All 603 runs were
generated under the same fixed computational protocol: the same analysis
implementation, preprocessing and feature definitions,
participant-grouped nested LOSO procedure, model-selection settings,
within-participant-by-task rating-shuffling scheme, and statistic
calculations. The permutation ID identifies the shuffled-rating
realization; it does not identify a change in computational protocol.
This same frozen archive is used throughout the reported permutation
tables and figures.
6.2 Permutation procedure
Each replicate shuffles ratings within participant × task blocks,
rebuilds non-tied pairs, and refits all six nested-LOSO EEG pipelines
and the task-and-pair-position baseline. The seed scheme is
SeedSequence([20261112, permutation_id]).

One-sided add-one empirical p-values are calculated as (k + 1) / 604,
where k is the number of permuted statistics at least as large as the
observed statistic. Directional maximum-statistic family-wise
adjustments are computed separately within each six-configuration
contrast family:
1. standalone EEG pair accuracy minus nominal 50% chance;
2. paired EEG-minus-task-and-pair-position baseline accuracy.
Exact 95% Clopper--Pearson intervals quantify Monte Carlo uncertainty in
the permutation tail probabilities. They do not quantify uncertainty
related to which runs were completed and included in the frozen archive.
The rating-shuffle reference is not a general test of equal model
performance; serial dependence can affect its exchangeability
assumption.
6.3 Participant bootstrap intervals
Descriptive intervals use 50,000 paired participant resamples (seed
20261208) of fixed held-out values without outer-loop refitting. They
describe between-participant variation in the fixed held-out predictions
and are not adjusted for shared LOSO training sets.
7. Repository contents and reproduction
- src/: preprocessing, feature extraction, validation, and leakage
  audits.
- supplementary_experiments/trial_nested_validation/: pairwise
  engine, baseline, permutation scripts, and separate exploratory
  protocols.
- SAM40_EXISTING_STATS_20261208_115831_982435/: frozen observed
  metrics, null draws, test results, snapshot, and limitations
  metadata.
- SAM40_PAPER_FIGURES_REVISED_B603/: figure-generation script and
  source tables; Table2_permutation_tests.tex contains the reported
  p-values.
- Protocol freeze records and changelog preserve historical decisions;
  later exploration is not prespecified confirmation.
- RELEASE_MANIFEST.csv indexes the original archived release. This
  README revision does not regenerate that manifest.
Existing results, without EEG recordings
Install numpy, pandas, matplotlib, and scipy; environment
versions are in requirements-restored.txt. Inspect frozen
OBSERVED_METRICS.csv and SNAPSHOT_TEST_RESULTS.csv. Use
SAM40_PAPER_FIGURES_REVISED_B603/make_sam40_paper_figures.py to
regenerate displays from existing results. This regenerates figures from
archived outputs; it does not run new permutations.
Full re-execution
Download SAM40 from the original authors; EEG recordings are not
redistributed in this repository. Review src/config.py, the expected
Data/ layout, rating audit, aligned metadata, and feature-store
prerequisites before using feature builders and training/permutation
scripts. Installing dependencies alone is insufficient. No training or
additional permutation runs were performed for this README revision.
8. Data and reference
Ghosh et al. (2022), SAM 40: Dataset of low cost single-channel /
32-channel EEG recordings of 40 subjects during stress-inducing tasks.
Data in Brief, 40, 107772. https://doi.org/10.1016/j.dib.2021.107772

Dataset: https://doi.org/10.6084/m9.figshare.14562090

Analysis code, protocol records, the frozen B = 603 statistical
snapshot, and revised figures are archived at:

https://github.com/Zhangderu/SAM40-subject-independent-audit
