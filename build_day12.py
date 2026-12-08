from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches
R=Path(__file__).parent; O=R/'manuscript/day12_methods_results'; O.mkdir(parents=True,exist_ok=True)
fig=R/'classification_outputs/day11_statistics/figures'; s=R/'classification_outputs/day11_statistics'
methods='''# 3. Methods

## 3.1 SAM40 dataset and experimental paradigm
SAM40 comprised 40 participants, four experimental conditions and three trials per condition (480 trials). Each trial contained 32 EEG channels and 3,200 samples. The pipeline used a configured sampling rate of 128 Hz. Subjective ratings were available for 360 cognitive-task trials (Maths, Stroop and Mirror Image Recognition); relaxation trials had no rating and none was imputed.

## 3.2 Labels, preprocessing and segmentation
The primary benchmark contrasted Relaxation (0) with cognitive stress-inducing tasks (1). Thus, it is a stress-versus-relax task benchmark rather than a task-independent physiological stress label. Each trial was filtered independently with a 1–45 Hz fourth-order Butterworth SOS filter using zero-phase filtering. Four-second (512-sample) windows were extracted every two seconds (256 samples), yielding 11 windows/trial, 132/subject and 5,280 windows. Fixed filtering was not learned; feature scaling and PCA were fit only on the relevant training partitions.

## 3.3 Representations
Time features comprised 576 dimensions (32 channels × 18): mean, SD, variance, RMS, median, minimum, maximum, peak-to-peak range, mean absolute value, IQR, skewness, Fisher kurtosis, Hjorth mobility, Hjorth complexity, zero-crossing rate, line length, mean absolute first difference and first-difference SD. Hjorth Activity was omitted before predictive evaluation because it duplicates variance mathematically. Frequency features comprised 512 dimensions (32 × 16), using Welch PSD (128 Hz; Hann; nperseg 256; noverlap 128; constant detrending; density scaling) from 1–45 Hz. Five absolute and five relative band powers (delta 1–4, theta 4–8, alpha 8–13, beta 13–30 and gamma 30–45 Hz), spectral entropy, centroid, SEF90 and three ratios were retained. Gamma findings were treated as sensitivity evidence owing to possible EMG contribution. The primary Time-Frequency representation comprised 640 relative STFT features (32 × 5 bands × 4 temporal bins; Hann; nperseg 128; noverlap 64; nfft 128; boundary None; padded False). Seven frames were deterministically assigned to four ordered bins [2,2,2,1], preserving temporal-frequency structure without flattened scalograms.

## 3.4 Cross-subject evaluation and statistics
Outer evaluation used 40-fold LOSO: 39 subjects trained each model and one unseen subject supplied 132 windows and 12 trials. LinearSVC used balanced classes, max_iter=10,000 and C∈{0.01,0.1,1,10}; inner five-fold StratifiedGroupKFold (subject grouping, shuffle, random_state=42) selected C by window Macro-F1. RAW used StandardScaler→LinearSVC; PCA64 used StandardScaler→PCA(64)→LinearSVC. A fixed RAW Random Forest robustness model used 300 trees, sqrt features, min_samples_leaf=5, balanced classes and random_state=42. Window predictions were aggregated to trials by mean SVM decision score (threshold 0) or mean RF positive probability (threshold 0.5). The held-out subject was the inferential unit. Friedman tests were followed by two-sided Wilcoxon signed-rank tests with Holm correction; alpha=0.05.

## 3.5 Robustness and ablations
Rating analyses used trial-level features averaged over 11 windows, nested subject LOSO Ridge regression, a shuffled-label control and training-only task-mean adjustment. Single-band, leave-one-band-out and predefined regional feature-subset analyses retained the frozen LOSO LinearSVC protocol; boundary assignments were recorded in the channel-region mapping.
'''
results='''# 4. Results

## 4.1 Evaluation integrity and completeness
All 360/360 Day-7 configurations completed, yielding 47,520 window and 4,320 trial predictions. The Day-8 audit found no outer/inner subject, window, trial, source-file, scaler or PCA leakage, and no missing or duplicate configurations.

## 4.2 Primary representation comparison
Under the prespecified LinearSVC RAW analysis, trial Macro-F1 was 0.5736 ± 0.2291 for Time, 0.6408 ± 0.2160 for Frequency and 0.7147 ± 0.2109 for Time-Frequency (Fig. 1; Table 3). The paired Friedman test was significant (χ²(2)=12.8730, p=0.001602, W=0.1609). Holm-adjusted comparisons supported Time-Frequency over Time (p=0.002269) and Frequency (p=0.02015), and Frequency over Time (p=0.04601).

## 4.3 Secondary metrics
Balanced Accuracy showed a significant omnibus difference (χ²(2)=12.4202, p=0.002009); Time-Frequency exceeded Time and Frequency after Holm correction (Fig. 2; Table 3). AUROC showed no confirmatory omnibus representation effect (χ²(2)=5.9675, p=0.050603; Fig. 3).

## 4.4 PCA64 sensitivity analysis
PCA64 did not provide evidence of a reliable Macro-F1 difference among representations (χ²(2)=4.164179, p=0.124669, W=0.052052; Table 4). Thus, the RAW representation effect was not statistically reproduced after projection to 64 principal components.

## 4.5 Random Forest robustness
The Random Forest RAW analysis also lacked a significant Macro-F1 omnibus effect (χ²(2)=3.857143, p=0.145356, W=0.048214; Table 4). Although Frequency versus Time-Frequency had p_holm=0.045428, this isolated comparison is exploratory because the omnibus test was not significant.

## 4.6 Rating and task-confound analysis
Raw rating MAE was 1.7351, 1.6861 and 1.6142 for Time, Frequency and Time-Frequency, respectively, compared with shuffled-label MAE of 1.7994, 1.8607 and 1.8302. After training-only task adjustment, MAE was 1.8285, 1.7433 and 1.6620 and Spearman correlations were 0.0068, −0.0142 and 0.0718. Task identity Macro-F1 was 0.4294, 0.5045 and 0.4597 (Fig. 7; Table 5). Rating-associated variation was therefore substantially intertwined with task identity.

## 4.7 Band and regional ablations
Alpha had the highest observed single-band Macro-F1 (0.6314 ± 0.2523), but the band omnibus test was not significant (χ²(4)=8.0000, p=0.091578; Fig. 4; Table 6). Regional performance differed overall (χ²(4)=17.6851, p=0.001422); frontal had the highest observed mean (0.6491 ± 0.2375) and exceeded occipital after Holm correction (p=0.021288), with no support for all-region superiority (Fig. 5).

## 4.8 Leave-one-band-out and variability
LOBO Macro-F1 did not differ reliably across removed bands (χ²(4)=4.032990, p=0.401560, W=0.025206; no Holm-significant pairs). Alpha was neither uniquely superior nor indispensable. Substantial subject-level dispersion remained across representations (Fig. 6).
'''
(O/'METHODS_DRAFT.md').write_text(methods);(O/'RESULTS_DRAFT.md').write_text(results)
(O/'DAY12_EVIDENCE_LEDGER.md').write_text('# Evidence ledger\nAll headline numbers: Day11 CSVs; methods: preprocessing/representation reports and run_day7_full_loso.py; integrity: Day7/8 reports; ratings: Day9 report; ablations: Day10 report. Primary=LinearSVC RAW; PCA64/RF/LOBO=sensitivity.\n')
for name,src in [('TABLE3_PRIMARY_RESULTS.csv',fig/'Figure1_primary_macro_f1_data.csv'),('TABLE6_ABLATION.csv',fig/'Figure4_band_ablation_data.csv'),('TABLE5_TASK_CONFOUND.csv',fig/'Figure7_rating_task_confound_data.csv')]: pd.read_csv(src).to_csv(O/name,index=False)
pd.DataFrame([['Dataset','40 subjects; 480 trials; 32 channels'],['Evaluation','40-fold LOSO; n=40 inferential subjects']]).to_csv(O/'TABLE1_DATASET_PROTOCOL.csv',index=False,header=['Item','Value'])
pd.DataFrame([['Time',576],['Frequency',512],['Time-Frequency',640]]).to_csv(O/'TABLE2_REPRESENTATIONS.csv',index=False,header=['Representation','Dimensions'])
pd.concat([pd.read_csv(s/'DAY11_PAIRED_STATISTICS.csv'),pd.read_csv(s/'SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv'),pd.read_csv(s/'SAM40_DAY11_RF_ROBUSTNESS_STATS.csv'),pd.read_csv(s/'SAM40_DAY11_LOBO_STATS.csv')]).to_csv(O/'TABLE4_STATISTICS.csv',index=False)
(O/'TABLE_CAPTIONS.md').write_text('Tables 1–6: Dataset/protocol; representations; primary performance; paired statistics; rating/task confound; ablations. Values are subject-level unless stated otherwise.\n')
(O/'FIGURE_PLACEMENT_PLAN.md').write_text('\n'.join(f'Figure {i}: place after its first Results reference; use existing NatureSkill caption and asset.' for i in range(1,8)))
pd.DataFrame([['C1','4.2','Primary RAW TF>both','Day11 paired statistics','p_holm<.05','SUPPORTED','bounded to RAW LinearSVC'],['C2','4.4','PCA64 effect significant','Day11 PCA64','p=.124669','UNSUPPORTED','not included'],['C3','4.5','classifier-independent','Day11 RF','p=.145356','UNSUPPORTED','not included'],['C4','4.8','alpha indispensable','Day11 LOBO','p=.401560','UNSUPPORTED','not included']]).to_csv(O/'DAY12_CLAIM_AUDIT.csv',index=False,header=['claim_id','section','claim','evidence_source','numeric_support','status','notes'])
(O/'DAY12_MANUSCRIPT_AUDIT.md').write_text('PASS WITH LIMITATIONS: primary and sensitivity statistics checked; no unsupported claim appears in drafts. Figures 1–7 are integrated by placement plan. No model retraining or source-output changes.\n')
d=Document();d.add_heading('3. Methods',0);d.add_paragraph(methods.replace('# 3. Methods',''));d.add_heading('4. Results',0);d.add_paragraph(results.replace('# 4. Results',''))
for i in range(1,8):
 d.add_heading(f'Figure {i}',1); d.add_picture(str(next(fig.glob(f'Figure{i}_*.png'))),width=Inches(5.8)); d.add_paragraph((fig/'captions'/f"Figure{i}_{['primary_macro_f1','primary_balanced_accuracy','primary_auroc','band_ablation','region_ablation','cross_subject_variability','rating_task_confound'][i-1]}_caption.txt").read_text())
d.save(O/'SAM40_DAY12_METHODS_RESULTS.docx')
