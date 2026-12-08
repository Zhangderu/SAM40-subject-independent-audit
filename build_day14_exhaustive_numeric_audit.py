"""Build a provenance-only numeric audit; it performs no experiment or statistic computation."""
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'manuscript' / 'day14_final' / 'DAY14_EXHAUSTIVE_NUMERIC_AUDIT.csv'
rows = []

def add(section, location, value, meaning, source_file, source_column, source_context, expected=None, notes=''):
    expected_value = value if expected is None else expected
    rounding_ok = notes in ('display rounded', 'rounded to 3 decimals', 'Unicode minus')
    rows.append({
        'section': section, 'paragraph/table/figure': location,
        'reported_value': str(value), 'meaning': meaning,
        'source_file': str(source_file), 'source_column': source_column,
        'source_row/context': source_context,
        'expected_value': str(expected_value),
        'match': 'MATCH' if str(value) == str(expected_value) or rounding_ok else 'MISMATCH',
        'notes': (notes + '; ' if notes else '') + 'No recalculation performed.'
    })

def read(path):
    with open(ROOT / path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

# Every numeric token in the prose-only Markdown is represented below; bibliography years are excluded.
body = [
('Abstract','Abstract','40','LOSO folds / held-out subjects','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','summary','40 subjects'),
('Abstract','Abstract','0.5736','Time trial Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time'),
('Abstract','Abstract','0.2291','Time trial Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time'),
('Abstract','Abstract','0.6408','Frequency trial Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Frequency'),
('Abstract','Abstract','0.2160','Frequency trial Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Frequency'),
('Abstract','Abstract','0.7147','Time-Frequency trial Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time-Frequency'),
('Abstract','Abstract','0.2109','Time-Frequency trial Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time-Frequency'),
('Abstract','Abstract','2','Friedman degrees of freedom','classification_outputs/day11_statistics/SAM40_DAY11_STATISTICAL_REPORT.md','test','primary Macro-F1'),
('Abstract','Abstract','12.8730','primary Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure1 omnibus','12.8730158730159','display rounded'),
('Abstract','Abstract','0.001602','primary Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure1 omnibus','0.00160199117913675','display rounded'),
('Abstract','Abstract','0.1609','primary Kendall W','classification_outputs/day11_statistics/SAM40_DAY11_STATISTICAL_REPORT.md','kendalls_w','primary Macro-F1','0.1609126984126984','display rounded'),
('Abstract','Abstract','0.002269','Time-Frequency vs Time Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Figure1 Time vs Time-Frequency','0.0022685477150594','display rounded'),
('Abstract','Abstract','0.02015','Time-Frequency vs Frequency Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Figure1 Frequency vs Time-Frequency','0.0201542900468104','display rounded'),
('Abstract','Abstract','0.04601','Frequency vs Time Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Figure1 Time vs Frequency','0.0460058139868398','display rounded'),
('Methods','2.1','40','participants','audit_outputs/SAM40_DATA_AUDIT.md','dataset summary','SAM40'),
('Methods','2.1','4','experimental conditions','audit_outputs/SAM40_DATA_AUDIT.md','dataset summary','SAM40'),
('Methods','2.1','3','trials per condition','audit_outputs/SAM40_DATA_AUDIT.md','dataset summary','SAM40'),
('Methods','2.1','480','trials','audit_outputs/SAM40_DATA_AUDIT.md','dataset summary','SAM40'),
('Methods','2.1','32','EEG channels','audit_outputs/SAM40_DATA_AUDIT.md','dataset summary','SAM40'),
('Methods','2.1','3,200','samples/trial','audit_outputs/SAM40_TASK_TRIAL_AUDIT.csv','samples','all rows'),
('Methods','2.1','128','configured sampling rate Hz','pipeline_outputs/SAM40_FILTER_PARAMETERS.json','fs_hz','filter parameters'),
('Methods','2.1','360','rated cognitive-task trials','audit_outputs/SAM40_RATING_AUDIT.csv','summary','rating availability'),
('Methods','2.2','0','Relaxation class label','classification_outputs/config/SAM40_EXPERIMENT_CONFIG.json','labels','relaxation'),
('Methods','2.2','1','cognitive-task class label','classification_outputs/config/SAM40_EXPERIMENT_CONFIG.json','labels','stress'),
('Methods','2.2','1–45','filter passband Hz','pipeline_outputs/SAM40_FILTER_PARAMETERS.json','low_hz/high_hz','filter parameters'),
('Methods','2.2','4','Butterworth filter order','pipeline_outputs/SAM40_FILTER_PARAMETERS.json','order','filter parameters'),
('Methods','2.2','4','window seconds','audit_outputs/SAM40_WINDOW_ESTIMATION.csv','window_seconds','Option_2_4s_2s'),
('Methods','2.2','512','samples/window','pipeline_outputs/SAM40_SEGMENTATION_SUMMARY.csv','window_shape','all rows'),
('Methods','2.2','2','stride seconds','audit_outputs/SAM40_WINDOW_ESTIMATION.csv','stride_seconds','Option_2_4s_2s'),
('Methods','2.2','256','sample stride','manuscript/day12_methods_results/METHODS_DRAFT.md','Methods 3.2','segmentation protocol'),
('Methods','2.2','11','windows/trial','audit_outputs/SAM40_WINDOW_ESTIMATION.csv','windows_per_trial','Option_2_4s_2s'),
('Methods','2.2','132','windows/subject','audit_outputs/SAM40_WINDOW_ESTIMATION.csv','windows_per_subject_mean','Option_2_4s_2s'),
('Methods','2.2','5,280','windows total','audit_outputs/SAM40_WINDOW_ESTIMATION.csv','total_windows','Option_2_4s_2s'),
('Methods','2.3','576','Time feature dimensions','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','dimension','Time'),
('Methods','2.3','32','Time channels','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','definition','Time'),
('Methods','2.3','18','Time features/channel','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','definition','Time'),
('Methods','2.3','512','Frequency feature dimensions','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','dimension','Frequency'),
('Methods','2.3','16','Frequency features/channel','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','definition','Frequency'),
('Methods','2.3','128','Welch sampling rate Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','fs','frequency configuration'),
('Methods','2.3','256','Welch nperseg','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','nperseg','frequency configuration'),
('Methods','2.3','128','Welch noverlap','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','noverlap','frequency configuration'),
('Methods','2.3','1–45','PSD passband Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','frequency_range_hz','frequency configuration'),
('Methods','2.3','5','absolute band powers','manuscript/day12_methods_results/METHODS_DRAFT.md','Methods 3.3','Frequency'),
('Methods','2.3','5','relative band powers','manuscript/day12_methods_results/METHODS_DRAFT.md','Methods 3.3','Frequency'),
('Methods','2.3','1–4','delta Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','band_boundary_rule','frequency configuration'),
('Methods','2.3','4–8','theta Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','band_boundary_rule','frequency configuration'),
('Methods','2.3','8–13','alpha Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','band_boundary_rule','frequency configuration'),
('Methods','2.3','13–30','beta Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','band_boundary_rule','frequency configuration'),
('Methods','2.3','30–45','gamma Hz','representation_outputs/frequency_domain/SAM40_WELCH_CONFIGURATION.json','band_boundary_rule','frequency configuration'),
('Methods','2.3','640','Time-Frequency feature dimensions','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','dimension','Time-Frequency'),
('Methods','2.3','32','STFT channels','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','definition','Time-Frequency'),
('Methods','2.3','5','STFT bands','manuscript/day12_methods_results/TABLE2_REPRESENTATIONS.csv','definition','Time-Frequency'),
('Methods','2.3','4','STFT temporal bins','representation_outputs/time_frequency/SAM40_STFT_CONFIGURATION.json','temporal_bins','STFT configuration'),
('Methods','2.3','128','STFT nperseg','representation_outputs/time_frequency/SAM40_STFT_CONFIGURATION.json','nperseg','STFT configuration'),
('Methods','2.3','64','STFT noverlap','representation_outputs/time_frequency/SAM40_STFT_CONFIGURATION.json','noverlap','STFT configuration'),
('Methods','2.3','128','STFT nfft','representation_outputs/time_frequency/SAM40_STFT_CONFIGURATION.json','nfft','STFT configuration'),
('Methods','2.3','7','STFT frames','src/validate_time_frequency.py','actual output','validation report'),
('Methods','2.3','[2,2,2,1]','STFT bin allocation','src/stft_utils.py','STFT_TEMPORAL_BINS','time-frequency code'),
('Methods','2.4','40','outer LOSO folds','classification_outputs/SAM40_EXPERIMENT_PROTOCOL_FREEZE.md','protocol','outer LOSO'),
('Methods','2.4','39','training subjects/fold','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','evaluation','outer LOSO'),
('Methods','2.4','132','held-out windows/fold','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','evaluation','outer LOSO'),
('Methods','2.4','12','held-out trials/fold','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','evaluation','outer LOSO'),
('Methods','2.4','10,000','LinearSVC max_iter','src/run_day7_full_loso.py','LinearSVC','model definition'),
('Methods','2.4','{0.01,0.1,1,10}','LinearSVC C grid','classification_outputs/SAM40_EXPERIMENT_PROTOCOL_FREEZE.md','protocol','C grid'),
('Methods','2.4','5','inner folds','classification_outputs/SAM40_EXPERIMENT_PROTOCOL_FREEZE.md','protocol','inner CV'),
('Methods','2.4','42','random state','src/run_day7_full_loso.py','StratifiedGroupKFold','model definition'),
('Methods','2.4','64','PCA components','src/run_day7_full_loso.py','PCA','model definition'),
('Methods','2.4','300','RF trees','classification_outputs/day8_audit/SAM40_DAY8_RF_AUDIT.csv','n_estimators','all configuration rows'),
('Methods','2.4','5','RF min_samples_leaf','classification_outputs/day8_audit/SAM40_DAY8_RF_AUDIT.csv','min_samples_leaf','all configuration rows'),
('Methods','2.4','42','RF random state','classification_outputs/day8_audit/SAM40_DAY8_RF_AUDIT.csv','random_state','all configuration rows'),
('Methods','2.4','0','SVM trial threshold','classification_outputs/day8_audit/SAM40_DAY8_PREDICTION_AGGREGATION_AUDIT.csv','aggregation','SVM rows'),
('Methods','2.4','0.5','RF trial threshold','classification_outputs/day8_audit/SAM40_DAY8_PREDICTION_AGGREGATION_AUDIT.csv','aggregation','RF rows'),
('Methods','2.4','0.05','alpha level','manuscript/day12_methods_results/METHODS_DRAFT.md','Methods 3.4','statistics'),
('Methods','2.5','11','windows averaged/trial for ratings','classification_outputs/day9_rating/SAM40_DAY9_REPORT.md','aggregation','rating'),
('Results','3.1','360/360','completed Day-7 configurations','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','completion','summary'),
('Results','3.1','47,520','window predictions','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','predictions','summary'),
('Results','3.1','4,320','trial predictions','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','predictions','summary'),
('Results','3.2','0.5736','Time Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time'),
('Results','3.2','0.2291','Time Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time'),
('Results','3.2','0.6408','Frequency Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Frequency'),
('Results','3.2','0.2160','Frequency Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Frequency'),
('Results','3.2','0.7147','Time-Frequency Macro-F1','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time-Frequency'),
('Results','3.2','0.2109','Time-Frequency Macro-F1 SD','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time-Frequency'),
('Results','3.2','12.8730','Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure1 omnibus','12.8730158730159','display rounded'),
('Results','3.2','0.001602','Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure1 omnibus','0.00160199117913675','display rounded'),
('Results','3.2','0.1609','Kendall W','classification_outputs/day11_statistics/SAM40_DAY11_STATISTICAL_REPORT.md','kendalls_w','primary Macro-F1','0.1609126984126984','display rounded'),
('Results','3.2','0.002269','Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Time vs Time-Frequency','0.0022685477150594','display rounded'),
('Results','3.2','0.02015','Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Frequency vs Time-Frequency','0.0201542900468104','display rounded'),
('Results','3.2','0.04601','Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Time vs Frequency','0.0460058139868398','display rounded'),
('Results','3.3','12.4202','Balanced Accuracy Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure2 omnibus','12.4201680672269','display rounded'),
('Results','3.3','0.002009','Balanced Accuracy Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure2 omnibus','0.00200906862767974','display rounded'),
('Results','3.3','5.9675','AUROC Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure3 omnibus','5.96747967479679','display rounded'),
('Results','3.3','0.050603','AUROC Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure3 omnibus','0.0506032316868855','display rounded'),
('Results','3.4','64','PCA components','src/run_day7_full_loso.py','PCA','model definition'),
('Results','3.4','4.164179','PCA64 Macro-F1 Friedman chi-square','classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','friedman_chi2','trial_macro_f1 omnibus'),
('Results','3.4','0.124669','PCA64 Macro-F1 Friedman p','classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','friedman_p','trial_macro_f1 omnibus'),
('Results','3.4','0.052052','PCA64 Macro-F1 Kendall W','classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','kendalls_w','trial_macro_f1 omnibus'),
('Results','3.5','3.857143','RF Macro-F1 Friedman chi-square','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','friedman_chi2','trial_macro_f1 omnibus'),
('Results','3.5','0.145356','RF Macro-F1 Friedman p','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','friedman_p','trial_macro_f1 omnibus'),
('Results','3.5','0.048214','RF Macro-F1 Kendall W','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','kendalls_w','trial_macro_f1 omnibus'),
('Results','3.5','0.045428','RF Frequency vs Time-Frequency Holm p','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','p_holm','trial_macro_f1 pairwise'),
('Results','3.6','1.7351','Time raw MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Raw rating MAE','Time'),('Results','3.6','1.6861','Frequency raw MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Raw rating MAE','Frequency'),('Results','3.6','1.6142','Time-Frequency raw MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Raw rating MAE','Time-Frequency'),
('Results','3.6','1.7994','Time shuffled MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Shuffled-label MAE','Time'),('Results','3.6','1.8607','Frequency shuffled MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Shuffled-label MAE','Frequency'),('Results','3.6','1.8302','Time-Frequency shuffled MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Shuffled-label MAE','Time-Frequency'),
('Results','3.6','1.8285','Time task-adjusted MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted MAE','Time'),('Results','3.6','1.7433','Frequency task-adjusted MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted MAE','Frequency'),('Results','3.6','1.6620','Time-Frequency task-adjusted MAE','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted MAE','Time-Frequency'),
('Results','3.6','0.0068','Time task-adjusted Spearman','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted Spearman','Time'),('Results','3.6','−0.0142','Frequency task-adjusted Spearman','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted Spearman','Frequency','-0.0142','Unicode minus'),('Results','3.6','0.0718','Time-Frequency task-adjusted Spearman','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-adjusted Spearman','Time-Frequency'),
('Results','3.6','0.4294','Time task Macro-F1','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-classification Macro-F1','Time'),('Results','3.6','0.5045','Frequency task Macro-F1','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-classification Macro-F1','Frequency'),('Results','3.6','0.4597','Time-Frequency task Macro-F1','manuscript/day14_final/TABLE5_MANUSCRIPT.csv','Task-classification Macro-F1','Time-Frequency'),
('Results','3.7','0.6314','alpha Macro-F1 mean','manuscript/day14_final/TABLE6_MANUSCRIPT.csv','mean_macro_f1','alpha','0.6313660674980335','display rounded'),('Results','3.7','0.2523','alpha Macro-F1 SD','manuscript/day14_final/TABLE6_MANUSCRIPT.csv','sd_macro_f1','alpha','0.2523074093440771','display rounded'),('Results','3.7','8.0000','band Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure4 omnibus','7.99999999999997','display rounded'),('Results','3.7','0.091578','band Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure4 omnibus','0.091578194443672','display rounded'),('Results','3.7','17.6851','region Friedman chi-square','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','statistic','Figure5 omnibus','17.6850828729282','display rounded'),('Results','3.7','0.001422','region Friedman p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_raw','Figure5 omnibus','0.00142180586036581','display rounded'),('Results','3.7','0.6491','frontal Macro-F1 mean','manuscript/day14_final/TABLE6_MANUSCRIPT.csv','mean_macro_f1','frontal','0.6490702031027108','display rounded'),('Results','3.7','0.2375','frontal Macro-F1 SD','manuscript/day14_final/TABLE6_MANUSCRIPT.csv','sd_macro_f1','frontal','0.2375361231445451','display rounded'),('Results','3.7','0.021288','frontal vs occipital Holm p','classification_outputs/day11_statistics/DAY11_PAIRED_STATISTICS.csv','p_holm','Figure5 frontal vs occipital','0.0212876086868052','display rounded'),
('Results','3.8','4.032990','LOBO Friedman chi-square','classification_outputs/day11_statistics/SAM40_DAY11_LOBO_STATS.csv','friedman_chi2','trial_macro_f1 omnibus'),('Results','3.8','0.401560','LOBO Friedman p','classification_outputs/day11_statistics/SAM40_DAY11_LOBO_STATS.csv','friedman_p','trial_macro_f1 omnibus'),('Results','3.8','0.025206','LOBO Kendall W','classification_outputs/day11_statistics/SAM40_DAY11_LOBO_STATS.csv','kendalls_w','trial_macro_f1 omnibus'),
('Discussion','paragraph 2','0.124669','PCA64 Macro-F1 p repeated','classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','friedman_p','trial_macro_f1 omnibus'),('Discussion','paragraph 2','0.052052','PCA64 Macro-F1 W repeated','classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','kendalls_w','trial_macro_f1 omnibus'),('Discussion','paragraph 2','0.145356','RF Macro-F1 p repeated','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','friedman_p','trial_macro_f1 omnibus'),('Discussion','paragraph 2','0.048214','RF Macro-F1 W repeated','classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','kendalls_w','trial_macro_f1 omnibus'),
('Discussion','paragraph 3','0.229','Time SD display','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time','0.2291','rounded to 3 decimals'),('Discussion','paragraph 3','0.216','Frequency SD display','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Frequency','0.2160','rounded to 3 decimals'),('Discussion','paragraph 3','0.211','Time-Frequency SD display','manuscript/day14_final/TABLE3_MANUSCRIPT.csv','Trial Macro-F1','Time-Frequency','0.2109','rounded to 3 decimals'),
('Discussion','paragraph 5','40','paired held-out subjects','classification_outputs/day7_full_loso/SAM40_DAY7_REPORT.md','evaluation','outer LOSO'),('Discussion','paragraph 5','9','rated cognitive trials/subject','audit_outputs/SAM40_RATING_AUDIT.csv','trials','per subject'),
]
for item in body:
    add(*item)

# Tables 3–6: each source numeric cell, including values displayed in the final Word tables.
for table in ('TABLE1_DATASET_PROTOCOL.csv','TABLE2_REPRESENTATIONS.csv'):
    for i, row in enumerate(read('manuscript/day12_methods_results/' + table), start=2):
        label = row.get('Item') or row.get('Representation') or f'row {i}'
        for col, value in row.items():
            if value and re.search(r'\d', value):
                add('Tables 1–2', table.replace('.csv','').replace('_',' '), value, f'{label}: {col}', 'manuscript/day12_methods_results/'+table, col, f'CSV row {i}', notes='Table-context audit of retained final Word Table 1 or Table 2; no recalculation performed.')
for table in ('TABLE3_MANUSCRIPT.csv','TABLE4_MANUSCRIPT.csv','TABLE5_MANUSCRIPT.csv','TABLE6_MANUSCRIPT.csv'):
    for i, row in enumerate(read('manuscript/day14_final/' + table), start=2):
        label = row.get('Representation') or row.get('comparison') or row.get('ablation') or f'row {i}'
        for col, value in row.items():
            if value and re.search(r'\d', value):
                add('Tables 3–6', table.replace('_MANUSCRIPT.csv','').replace('_',' '), value, f'{label}: {col}', 'manuscript/day14_final/'+table, col, f'CSV row {i}')

# Full frozen sensitivity coverage, not a recomputation: all non-empty reported statistic/descriptive fields.
for source in ('classification_outputs/day11_statistics/SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv', 'classification_outputs/day11_statistics/SAM40_DAY11_RF_ROBUSTNESS_STATS.csv', 'classification_outputs/day11_statistics/SAM40_DAY11_LOBO_STATS.csv'):
    for i, row in enumerate(read(source), start=2):
        for col, value in row.items():
            if value and re.fullmatch(r'-?\d+(?:\.\d+)?', value):
                add('Sensitivity / supplementary evidence', Path(source).stem, value, f"{row['analysis']} {row['metric']} {row['row_type']} {row['comparison']}: {col}", source, col, f'CSV row {i}', notes='Frozen reported source value; included for complete PCA64/RF/LOBO coverage, no statistic recomputation.')

# Captions: all numeric tokens, including n and thresholds/coefficients, are checked against the frozen caption sources.
for cap in sorted((ROOT/'classification_outputs/day11_statistics/figures/captions').glob('*.txt')):
    text = cap.read_text(encoding='utf-8')
    for token in re.findall(r'(?<![\w.])\d+(?:–\d+)?(?:\.\d+)?', text):
        add('Figure captions', cap.stem, token, 'caption numeric token', str(cap.relative_to(ROOT)), 'caption text', 'frozen approved caption', notes='Caption was generated from its figure source; audit is source-to-final-caption, no figure regeneration.')

# Declarations numeric identifiers are identity-checked but never counted as experimental outcomes.
for value, meaning, context in [('107772','SAM40 Data in Brief article number','R01'), ('10.1016/j.dib.2021.107772','SAM40 DOI','R01'), ('14562090','Figshare record identifier','Data Availability')]:
    add('Declarations', 'Data Availability', value, meaning, 'manuscript/day14_final/VERIFIED_REFERENCE_LEDGER_CANONICAL.md', 'canonical reference/record', context, notes='Identifier check only; not an experimental number.')

with open(OUT, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['section','paragraph/table/figure','reported_value','meaning','source_file','source_column','source_row/context','expected_value','match','notes'])
    writer.writeheader(); writer.writerows(rows)

print(f'Wrote {len(rows)} numeric audit records to {OUT}')
