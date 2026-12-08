#!/usr/bin/env python3
"""Day-11 statistics and NatureSkill-rendered manuscript figures.

Figure contract: each panel shows subject-level, trial-aggregated LOSO outcomes;
distribution, robust summary, and within-subject pairing are shown together.
No pooled-window estimates are used for inferential displays.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

# NatureSkill mandatory editable-text and publication-style settings.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams.update({
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 7, 'axes.linewidth': 0.8,
    'axes.spines.right': False, 'axes.spines.top': False,
    'legend.frameon': False, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
})

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'classification_outputs' / 'day11_statistics'
FIG = OUT / 'figures'
CAP = FIG / 'captions'
SOURCE = ROOT / 'classification_outputs'
REP_ORDER = ['Time', 'Frequency', 'Time-Frequency']
REP_SOURCE = {'Time': 'time', 'Frequency': 'frequency', 'Time-Frequency': 'time_frequency'}
REP_COLORS = {'Time': '#0F4D92', 'Frequency': '#42949E', 'Time-Frequency': '#9A4D8E'}
BAND_ORDER = ['delta', 'theta', 'alpha', 'beta', 'gamma']
BAND_COLORS = {'delta': '#4C78A8', 'theta': '#72B7B2', 'alpha': '#54A24B', 'beta': '#E0A838', 'gamma': '#B279A2'}
REGION_ORDER = ['frontal', 'central', 'parietal', 'temporal', 'occipital']
REGION_COLORS = {'frontal': '#4C78A8', 'central': '#72B7B2', 'parietal': '#54A24B', 'temporal': '#E0A838', 'occipital': '#B279A2'}


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p values in input order."""
    m = len(pvals); order = np.argsort(pvals); out = np.empty(m); running = 0.0
    for rank, ix in enumerate(order):
        running = max(running, (m - rank) * pvals[ix]); out[ix] = min(running, 1.0)
    return out.tolist()


def sig_label(p: float) -> str:
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return 'ns'


def paired_statistics(data: pd.DataFrame, figure_id: str, condition_order: list[str]) -> tuple[dict, list[dict]]:
    pivot = data.pivot(index='subject_id', columns='condition', values='value').reindex(columns=condition_order)
    arrays = [pivot[c].to_numpy() for c in condition_order]
    stat, p_omni = friedmanchisquare(*arrays)
    rows = []
    pairs = list(combinations(condition_order, 2))
    raw = []
    details = []
    for a, b in pairs:
        res = wilcoxon(pivot[a], pivot[b], alternative='two-sided', method='auto')
        raw.append(float(res.pvalue)); details.append((a, b, float(res.statistic)))
    adjusted = holm(raw)
    for (a, b, w), p_raw, p_holm in zip(details, raw, adjusted):
        rows.append({'figure_id': figure_id, 'test_level': 'pairwise', 'comparison': f'{a} vs {b}',
                     'condition_a': a, 'condition_b': b, 'n_subjects': len(pivot),
                     'statistic': w, 'p_raw': p_raw, 'p_holm': p_holm,
                     'significant_holm_0_05': 'YES' if p_holm < 0.05 and p_omni < 0.05 else 'NO'})
    omnibus = {'figure_id': figure_id, 'test_level': 'omnibus', 'comparison': 'all conditions',
               'condition_a': '', 'condition_b': '', 'n_subjects': len(pivot), 'statistic': float(stat),
               'p_raw': float(p_omni), 'p_holm': np.nan, 'significant_holm_0_05': 'YES' if p_omni < 0.05 else 'NO'}
    return omnibus, rows


def export_data(data: pd.DataFrame, filename: str) -> Path:
    path = FIG / filename
    data.sort_values(['condition', 'subject_id']).to_csv(path, index=False, float_format='%.15g')
    return path


def source_primary(metric: str) -> pd.DataFrame:
    d = pd.read_csv(SOURCE / 'day7_full_loso' / 'SAM40_DAY7_SUBJECT_METRICS.csv')
    d = d[(d['classifier'] == 'svm') & (d['setting'] == 'raw')].copy()
    out = d[['outer_subject', 'representation', metric]].rename(columns={'outer_subject': 'subject_id', metric: 'value'})
    inv = {v: k for k, v in REP_SOURCE.items()}; out['condition'] = out['representation'].map(inv)
    out['metric'] = {'trial_macro_f1': 'Trial-level Macro-F1', 'trial_balanced_accuracy': 'Trial-level Balanced Accuracy', 'trial_auroc': 'Trial-level AUROC'}[metric]
    out['model_configuration'] = 'LinearSVC RAW'
    return out[['subject_id', 'condition', 'value', 'metric', 'model_configuration']]


def source_ablation(kind: str) -> pd.DataFrame:
    name = 'SAM40_DAY10_BAND_METRICS.csv' if kind == 'band' else 'SAM40_DAY10_REGION_METRICS.csv'
    d = pd.read_csv(SOURCE / 'day10_ablation' / name)
    out = d[['outer_subject', 'ablation', 'trial_macro_f1']].rename(columns={'outer_subject': 'subject_id', 'ablation': 'condition', 'trial_macro_f1': 'value'})
    out['metric'] = 'Trial-level Macro-F1'; out['model_configuration'] = 'LinearSVC single-' + kind + ' RAW'
    return out[['subject_id', 'condition', 'value', 'metric', 'model_configuration']]


def source_confound() -> pd.DataFrame:
    raw = pd.read_csv(SOURCE / 'day9_rating_robustness' / 'SAM40_DAY9_RATING_LOSO_METRICS.csv')
    raw = raw[(raw['setting'] == 'raw')][['outer_subject', 'representation', 'mae']].copy(); raw['analysis'] = 'Raw rating MAE'
    shuf = pd.read_csv(SOURCE / 'day9_rating_robustness' / 'SAM40_DAY9_SHUFFLED_BASELINE.csv')
    shuf = shuf[['outer_subject', 'representation', 'mae']].copy(); shuf['analysis'] = 'Shuffled-label MAE'
    adj = pd.read_csv(SOURCE / 'day9_rating_robustness' / 'SAM40_DAY9_TASK_ADJUSTED_RATING_METRICS.csv')
    adj = adj[(adj['setting'] == 'raw')][['outer_subject', 'representation', 'mae']].copy(); adj['analysis'] = 'Task-adjusted MAE'
    d = pd.concat([raw, shuf, adj], ignore_index=True).rename(columns={'outer_subject': 'subject_id', 'mae': 'value'})
    inv = {v: k for k, v in REP_SOURCE.items()}; d['representation_display'] = d['representation'].map(inv)
    d['metric'] = 'Held-out subject MAE'; d['model_configuration'] = 'Ridge RAW'
    return d[['subject_id', 'representation_display', 'analysis', 'value', 'metric', 'model_configuration']]


def add_sig_brackets(ax, stats: list[dict], order: list[str], top: float, step: float) -> None:
    significant = sorted(
        (r for r in stats if r['significant_holm_0_05'] == 'YES'),
        key=lambda r: (-abs(order.index(r['condition_b']) - order.index(r['condition_a'])), order.index(r['condition_a'])),
    )
    for level, row in enumerate(significant):
        x1, x2 = order.index(row['condition_a']), order.index(row['condition_b']); y = top + step * level
        ax.plot([x1, x1, x2, x2], [y, y + step * .24, y + step * .24, y], color='#272727', lw=.7, clip_on=False)
        # Leave physical clearance between the bracket stroke and the significance glyph.
        # A wide outer bracket is labelled just to its right to prevent nested brackets crossing its glyph.
        label_x = x2 + .16 if abs(x2 - x1) > 1 else (x1 + x2) / 2
        ax.text(label_x, y + step*.90, sig_label(row['p_holm']), ha='center', va='bottom', fontsize=7)


def paired_raincloud(data: pd.DataFrame, order: list[str], colors: dict[str, str], ylabel: str,
                    stats: list[dict], output_stem: str, ylim: tuple[float, float] | None = (0, 1.13)) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)
    pivot = data.pivot(index='subject_id', columns='condition', values='value').reindex(columns=order)
    # Background subject trajectories are intentionally subordinate to observations.
    for _, row in pivot.iterrows(): ax.plot(range(len(order)), row.to_numpy(), color='#AFAFAF', lw=.45, alpha=.55, zorder=1)
    vals = [pivot[c].to_numpy() for c in order]
    violin = ax.violinplot(vals, positions=np.arange(len(order)), widths=.72, showmeans=False, showmedians=False, showextrema=False)
    for body, cond in zip(violin['bodies'], order):
        body.set_facecolor(colors[cond]); body.set_edgecolor(colors[cond]); body.set_alpha(.22); body.set_linewidth(.5)
    box = ax.boxplot(vals, positions=np.arange(len(order)), widths=.25, patch_artist=True, showfliers=False,
                     medianprops={'color': '#272727', 'linewidth': 1.2},
                     boxprops={'linewidth': .8, 'edgecolor': '#272727'}, whiskerprops={'linewidth': .75, 'color': '#4D4D4D'},
                     capprops={'linewidth': .75, 'color': '#4D4D4D'})
    for patch, cond in zip(box['boxes'], order): patch.set_facecolor(colors[cond]); patch.set_alpha(.55)
    for i, (cond, v) in enumerate(zip(order, vals)):
        jitter = np.linspace(-.09, .09, len(v))  # deterministic display offsets; all observed subjects retained
        ax.scatter(i + jitter, v, s=12, color=colors[cond], edgecolor='white', linewidth=.35, zorder=3)
    ax.set_xticks(range(len(order)), order); ax.set_ylabel(ylabel); ax.tick_params(axis='x', length=0, pad=5)
    ax.grid(axis='y', color='#E8E8E8', lw=.55); ax.set_axisbelow(True)
    if ylim:
        # Extra headroom is allocated only when confirmed annotations are present.
        ax.set_ylim(ylim[0], 1.30 if any(r['significant_holm_0_05'] == 'YES' for r in stats) else ylim[1])
    add_sig_brackets(ax, stats, order, top=.99 if ylim else max(data.value)*1.03, step=.075 if ylim else .03)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(FIG / f'{output_stem}.alignment.json'), overlay_svg=str(FIG / f'{output_stem}.alignment.svg'), strict=True)
    fig.savefig(FIG / f'{output_stem}.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{output_stem}.pdf', bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{output_stem}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def confound_figure(data: pd.DataFrame, output_stem: str) -> None:
    conditions = ['Raw rating MAE', 'Shuffled-label MAE', 'Task-adjusted MAE']; cols = ['#0F4D92', '#767676', '#B64342']
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.7), sharey=True, constrained_layout=True)
    for ax, rep in zip(axes, REP_ORDER):
        part = data[data.representation_display == rep]; pivot = part.pivot(index='subject_id', columns='analysis', values='value').reindex(columns=conditions)
        for _, row in pivot.iterrows(): ax.plot(range(3), row.to_numpy(), color='#B5B5B5', lw=.4, alpha=.5, zorder=1)
        for i, (condition, color) in enumerate(zip(conditions, cols)):
            values = pivot[condition].to_numpy(); jitter = np.linspace(-.08, .08, len(values)); ax.scatter(i+jitter, values, s=10, color=color, edgecolor='white', linewidth=.3, zorder=2)
            ax.plot([i-.14, i+.14], [np.median(values)]*2, color='#272727', lw=1.1, zorder=3)
        ax.set_title(rep, fontsize=7, pad=5); ax.set_xticks(range(3), ['Raw', 'Shuffled', 'Task-adjusted'], rotation=28, ha='right', rotation_mode='anchor'); ax.grid(axis='y', color='#E8E8E8', lw=.55); ax.set_axisbelow(True)
    axes[0].set_ylabel('Held-out subject MAE')
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(FIG / f'{output_stem}.alignment.json'), overlay_svg=str(FIG / f'{output_stem}.alignment.svg'), strict=True, require_panel_labels=False)
    fig.savefig(FIG / f'{output_stem}.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{output_stem}.pdf', bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{output_stem}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def write_caption(name: str, text: str) -> str:
    path = CAP / f'{name}_caption.txt'; path.write_text(text + '\n', encoding='utf-8'); return str(path.relative_to(FIG))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True); CAP.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('Figure1_primary_macro_f1', source_primary('trial_macro_f1'), REP_ORDER, REP_COLORS, 'Trial-level Macro-F1', 'Cross-subject representation comparison on trial-level Macro-F1'),
        ('Figure2_primary_balanced_accuracy', source_primary('trial_balanced_accuracy'), REP_ORDER, REP_COLORS, 'Trial-level Balanced Accuracy', 'Cross-subject representation comparison on trial-level Balanced Accuracy'),
        ('Figure3_primary_auroc', source_primary('trial_auroc'), REP_ORDER, REP_COLORS, 'Trial-level AUROC', 'Cross-subject representation comparison on trial-level AUROC'),
        ('Figure4_band_ablation', source_ablation('band'), BAND_ORDER, BAND_COLORS, 'Trial-level Macro-F1', 'Frequency-band ablation'),
        ('Figure5_region_ablation', source_ablation('region'), REGION_ORDER, REGION_COLORS, 'Trial-level Macro-F1', 'Regional ablation'),
        ('Figure6_cross_subject_variability', source_primary('trial_macro_f1'), REP_ORDER, REP_COLORS, 'Trial-level Macro-F1', 'Inter-individual variability in trial-level Macro-F1'),
    ]
    all_stats = []; manifest = []
    for fig_id, data, order, colors, ylabel, title in jobs:
        data = data.copy()
        expected = len(order) * 40
        if len(data) != expected or data.subject_id.nunique() != 40 or data.isna().any().any(): raise RuntimeError(f'{fig_id}: expected complete paired data; found {data.shape}')
        omnibus, pairs = paired_statistics(data, fig_id, order); all_stats.extend([omnibus, *pairs])
        export_data(data, f'{fig_id}_data.csv')
        # Figure 6 has no hypothesis annotation; it is a variability display, not a superiority claim.
        paired_raincloud(data, order, colors, ylabel, [] if fig_id == 'Figure6_cross_subject_variability' else pairs, fig_id)
        cv = data.groupby('condition').value.agg(lambda x: np.std(x, ddof=1)/np.mean(x)).to_dict()
        caveat = ' Gamma is shown as a sensitivity analysis because 30–45 Hz scalp EEG can contain residual EMG contribution.' if fig_id == 'Figure4_band_ablation' else ''
        cap = (f'Fig. {fig_id[6]} | {title}. Distribution of {ylabel} across n = 40 held-out subjects under strict leave-one-subject-out (LOSO) evaluation. '
               f'Each point represents one held-out subject; thin grey lines connect paired subject evaluations. Coloured violins show distributions and boxes show the median and interquartile range. '
               f'The model/configuration was LinearSVC RAW for representation comparisons; ablation panels use the corresponding controlled LinearSVC RAW ablation pipeline. '
               f'An omnibus two-sided Friedman test was followed by two-sided Wilcoxon signed-rank tests with Holm correction; marks, where present, denote corrected p values (* p_holm < 0.05, ** p_holm < 0.01, *** p_holm < 0.001). '
               f'No mark is shown for non-significant corrected comparisons. Coefficients of variation: ' + '; '.join(f'{k} = {v:.3f}' for k, v in cv.items()) + '.' + caveat)
        caption_file = write_caption(fig_id, cap)
        source_file = 'SAM40_DAY7_SUBJECT_METRICS.csv' if fig_id.startswith(('Figure1','Figure2','Figure3','Figure6')) else ('SAM40_DAY10_BAND_METRICS.csv' if fig_id == 'Figure4_band_ablation' else 'SAM40_DAY10_REGION_METRICS.csv')
        manifest.append({'figure_id': fig_id, 'filename': f'{fig_id}.png', 'metric': ylabel, 'data_source': source_file, 'n_subjects': 40, 'statistical_test': 'Friedman omnibus; paired Wilcoxon signed-rank', 'correction': 'Holm', 'NatureSkill_used': 'YES', 'png_available': 'YES', 'pdf_available': 'YES', 'svg_available': 'YES', 'caption_file': caption_file, 'status': 'COMPLETE'})
    # Optional robustness figure, rendered only because all three Day-9 conditions contain paired 40-subject data.
    conf = source_confound(); export_data(conf.rename(columns={'representation_display':'representation', 'analysis':'condition'}), 'Figure7_rating_task_confound_data.csv')
    confound_figure(conf, 'Figure7_rating_task_confound')
    cap7 = write_caption('Figure7_rating_task_confound', 'Fig. 7 | Rating-task confound robustness analysis. Held-out subject-level mean absolute error (MAE) is shown for raw ratings, deterministic shuffled-label controls, and task-adjusted ratings for Time, Frequency and Time-Frequency representations (n = 40 held-out subjects; strict LOSO). Each point is one held-out subject, grey lines connect the same subject across analyses, and horizontal black segments show the median. This robustness analysis is not a primary classification result; task-adjusted targets were calculated using task means estimated only from each outer training set.')
    manifest.append({'figure_id':'Figure7_rating_task_confound','filename':'Figure7_rating_task_confound.png','metric':'Held-out subject MAE','data_source':'SAM40_DAY9_RATING_LOSO_METRICS.csv; SAM40_DAY9_SHUFFLED_BASELINE.csv; SAM40_DAY9_TASK_ADJUSTED_RATING_METRICS.csv','n_subjects':40,'statistical_test':'Descriptive robustness display','correction':'Not applicable','NatureSkill_used':'YES','png_available':'YES','pdf_available':'YES','svg_available':'YES','caption_file':cap7,'status':'COMPLETE'})
    pd.DataFrame(all_stats).to_csv(OUT / 'DAY11_PAIRED_STATISTICS.csv', index=False, float_format='%.15g')
    pd.DataFrame(manifest).to_csv(FIG / 'FIGURE_MANIFEST.csv', index=False)
    (OUT / 'DAY11_FIGURE_CONTRACT.md').write_text('''# Day-11 figure contract\n\nCore claim: subject-level trial metrics under strict LOSO should be compared as paired outcomes, while retaining inter-individual dispersion.\n\nAll figures use unmodified subject-level estimates from the listed frozen source files. Figures 1–6 are single-panel quantitative comparison/variability figures; Figure 7 is an optional three-panel robustness display. Conditions remain in the protocol-specified order. Pairwise annotations are generated only from `DAY11_PAIRED_STATISTICS.csv`, only when the Friedman omnibus test and Holm-adjusted pairwise test are both significant.\n''', encoding='utf-8')
    print(f'Wrote {len(manifest)} figures and {len(all_stats)} Day-11 statistical rows to {FIG}')


if __name__ == '__main__':
    main()
