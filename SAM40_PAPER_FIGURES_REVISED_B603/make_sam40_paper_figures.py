#!/usr/bin/env python3
"""Render frozen SAM40 results; no training, resampling, or new tests.
Run from SAM40 root: python make_sam40_paper_figures.py
Dependencies: numpy, pandas, matplotlib. No dependencies are auto-installed.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import io
import json
import platform
import zipfile
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("SAM40_EXISTING_STATS_20261208_115831_982435.zip"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(args.input.is_file(), f"Input ZIP not found: {args.input}")
    raw = args.input.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        results = pd.read_csv(io.BytesIO(z.read("SNAPSHOT_TEST_RESULTS.csv")))
        obs = pd.read_csv(io.BytesIO(z.read("OBSERVED_METRICS.csv")))
        snapshot = json.loads(z.read("SNAPSHOT.json"))
        methods = json.loads(z.read("METHODS_AND_LIMITS.json"))
        names = ["eeg_minus_chance", "eeg_minus_trial_order"]
        nulls = {n: pd.read_csv(io.BytesIO(z.read(n + "_NULL.csv"))) for n in names}
    reps = ["time", "frequency", "time_frequency"]
    settings = ["raw", "pca64"]
    configs = list(itertools.product(reps, settings))
    subjects = [f"S{i:02d}" for i in range(1, 41)]
    models = ["EEG_pairwise", "Task_trial_order_baseline"]
    keys = ["outer_subject", "representation", "setting", "model"]
    expected = set(itertools.product(subjects, reps, settings, models))
    require(not obs.duplicated(keys).any(), "Duplicate observed keys")
    require(set(obs[keys].itertuples(index=False, name=None)) == expected, "Observed keys are incomplete or unexpected")
    require(np.isfinite(obs.pair_accuracy).all() and obs.pair_accuracy.between(0, 1).all(), "Invalid observed accuracy")
    ids = snapshot["completed_ids"]
    B = len(ids)
    require(B == 603 and len(set(ids)) == B, "Expected the fixed, unique B=603 snapshot")
    require(not snapshot.get("errors"), "Snapshot reports unresolved validation errors")
    require(methods["B"] == B, "Methods B mismatch")
    require(len(results) == 12 and not results.duplicated(["analysis", "representation", "setting"]).any(), "Unexpected result rows")
    require(set(results[["analysis", "representation", "setting"]].itertuples(index=False, name=None)) == set(itertools.product(names, reps, settings)), "Unexpected result configurations")
    require(results.B.eq(B).all(), "Result B mismatch")
    wide = obs.pivot(index=keys[:3], columns="model", values="pair_accuracy")
    labels = [f"{dict(time='Time', frequency='Frequency', time_frequency='Time-frequency')[r]} / {s.upper() if s == 'raw' else 'PCA64'}" for r, s in configs]
    checked = {}
    for name in names:
        n = nulls[name]
        columns = [f"{r}/{s}" for r, s in configs]
        require(list(n.columns) == ["permutation_id"] + columns, "Unexpected null columns")
        require(not n.permutation_id.duplicated().any() and set(n.permutation_id) == set(ids), "Null IDs mismatch")
        n = n.set_index("permutation_id").loc[sorted(ids), columns].to_numpy(dtype=float)
        require(np.isfinite(n).all(), "Nonfinite null statistic")
        tab = results[results.analysis.eq(name)].set_index(["representation", "setting"]).loc[configs]
        checked[name] = tab
        for j, config in enumerate(configs):
            w = wide.xs(config, level=(1, 2)).reindex(subjects)
            delta = w[models[0]] - (0.5 if name == names[0] else w[models[1]])
            row = tab.iloc[j]
            require(np.isclose(delta.mean(), row.mean_difference, atol=1e-12), "Observed difference mismatch")
            require(np.isclose(w[models[0]].mean(), row.eeg_mean) and np.isclose(w[models[1]].mean(), row.trial_order_mean), "Mean mismatch")
            require(row.ci_lower <= row.ci_upper, "Reversed bootstrap interval")
            # Count with the stored observed statistic, matching the original script.
            k = int((n[:, j] >= row.mean_difference).sum())
            km = int((n.max(axis=1) >= row.mean_difference).sum())
            require(k == row.exceedances and km == row.maxstat_exceedances, "Exceedance count mismatch")
            require(np.isclose((k + 1)/(B + 1), row.p_raw) and np.isclose((km + 1)/(B + 1), row.p_maxstat), "P-value arithmetic mismatch")
        nulls[name] = n
    out = args.out or Path("SAM40_PAPER_FIGURES_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    require(out.parent.is_dir(), f"Output parent missing: {out.parent}")
    out.mkdir(exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    blue, orange = "#0072B2", "#D55E00"

    def save(fig, name):
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(out / f"{name}.{ext}", dpi=400, bbox_inches="tight")
        plt.close(fig)

    # Figure 1: parallel EEG/order branches, never a serial classifier chain.
    fig, ax = plt.subplots(figsize=(10, 7.2))
    ax.set(xlim=(0, 10), ylim=(0, 8.6)); ax.axis("off")
    def box(x, y, text, color="#EDF5FA", width=3.7):
        ax.add_patch(FancyBboxPatch((x, y), width, .85, boxstyle="round,pad=0.08", facecolor=color, edgecolor="#8696A4", linewidth=.8))
        ax.text(x+width/2, y+.425, text, ha="center", va="center", fontsize=9)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle":"->", "color":"#52616B", "lw":1.1})
    ax.text(.25, 8.25, "A  Observed-rating evaluation", fontsize=12, weight="bold")
    box(2.6, 6.95, "SAM40: 40 evaluated participants\nWithin-task rating comparisons", width=4.8)
    box(.55, 5.35, "EEG representations\nTime / frequency / time-frequency")
    box(5.75, 5.35, "Task/trial-order comparator\nNon-EEG reference", "#FFF2E9")
    arrow((3.75,6.87),(2.4,6.28)); arrow((6.25,6.87),(7.6,6.28))
    box(.55, 3.8, "Nested subject-held-out predictions\nRAW / PCA64")
    box(5.75, 3.8, "Matched held-out participants\nSame rating-pair targets", "#FFF2E9")
    arrow((2.4,5.27),(2.4,4.73)); arrow((7.6,5.27),(7.6,4.73))
    box(2.6, 2.3, "Participant-equal pair accuracy\nPrimary contrast: EEG minus order", width=4.8)
    arrow((2.4,3.72),(3.75,3.23)); arrow((7.6,3.72),(6.25,3.23))
    ax.plot([.25,9.75],[1.95,1.95],color="#D5DCE1",lw=.8)
    ax.text(.25, 1.6, "B  Rating-permutation reference (separate full-pipeline runs)", fontsize=11, weight="bold")
    box(.35,.35,"Shuffle ratings within\nparticipant × task",width=2.7)
    box(3.65,.35,"Rebuild pairs; rerun\nfull nested pipeline",width=2.7)
    box(6.95,.35,"B = 603 frozen snapshot\nDirectional p; max-stat",width=2.7)
    arrow((3.15,.775),(3.55,.775)); arrow((6.45,.775),(6.85,.775))
    save(fig, "Fig1_evaluation_design")

    # Figure 2: reuse intervals already computed; never rerun bootstrap.
    chance, contrast = checked[names[0]], checked[names[1]]
    y = np.arange(6)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, tab, shift, title, xlabel in [
        (axes[0], contrast, 0, "A  EEG minus task/trial order", "Difference (percentage points)"),
        (axes[1], chance, .5, "B  EEG pair accuracy", "Participant-mean accuracy (%)")]:
        m = (tab.mean_difference.to_numpy()+shift)*100
        lo = (tab.ci_lower.to_numpy()+shift)*100
        hi = (tab.ci_upper.to_numpy()+shift)*100
        ax.hlines(y, lo, hi, color=blue, linewidth=1.6)
        ax.scatter(m, y, color=blue, s=35, zorder=3)
        ax.axvline(50 if shift else 0, color="#666666", ls="--", lw=1)
        if shift:
            require(np.allclose(tab.trial_order_mean, tab.trial_order_mean.iloc[0]), "Order baseline not constant")
            ax.axvline(tab.trial_order_mean.iloc[0]*100, color=orange, ls=":", label="Order baseline")
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8, frameon=False)
        ax.set_yticks(y, labels=labels)
        ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Frozen B=603 snapshot | Unadjusted descriptive 95% subject-bootstrap intervals", fontsize=10)
    save(fig, "Fig2_accuracy_and_order_contrast")

    # Separate readable six-panel pages, common bins and axes within each family.
    for family, name in enumerate(names, start=1):
        n, tab = nulls[name]*100, checked[name]
        values = np.r_[n.ravel(), tab.mean_difference.to_numpy()*100, 0.]
        low, high = float(values.min()), float(values.max())
        margin = .04*(high-low)
        bins = np.linspace(low-margin, high+margin, 25)
        ymax = max(np.histogram(n[:,j], bins=bins)[0].max() for j in range(6))*1.28
        fig, axes = plt.subplots(3, 2, figsize=(8.5, 9.5), sharex=True, sharey=True, constrained_layout=True)
        for j, ax in enumerate(axes.flat):
            ax.hist(n[:,j], bins=bins, color="#A8CADD", edgecolor="white", linewidth=.4)
            ax.axvline(tab.iloc[j].mean_difference*100, color=orange, lw=1.6)
            ax.axvline(0, color="#777777", lw=.8, ls=":")
            ax.set(xlim=(bins[0],bins[-1]), ylim=(0,ymax))
            ax.set_title(f"{chr(65+j)}  {labels[j]}", loc="left", fontsize=10)
            ax.text(.97,.96,f"p = {tab.iloc[j].p_raw:.4f}\np(max) = {tab.iloc[j].p_maxstat:.4f}",transform=ax.transAxes,ha="right",va="top",fontsize=8,bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":2})
            if j%2==0: ax.set_ylabel("Permutation count")
            if j>=4: ax.set_xlabel("Difference (percentage points)")
        title = "EEG minus 50%" if family==1 else "EEG minus task/trial order"
        fig.suptitle(title+" | B=603 snapshot\nOrange: observed; dotted: zero; common bins and axes",fontsize=11)
        save(fig, f"FigS{family}_rating_null_" + ("chance" if family==1 else "order"))

    delta = pd.DataFrame({f"{r}/{s}": (wide.xs((r,s), level=(1,2))[models[0]] - wide.xs((r,s), level=(1,2))[models[1]]).reindex(subjects) for r,s in configs})
    fig, ax = plt.subplots(figsize=(8, 10), constrained_layout=True)
    limit = max(float(np.abs(delta.to_numpy()).max()*100), 1.)
    im = ax.imshow(delta.to_numpy()*100, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_yticks(range(40), labels=subjects, fontsize=7)
    ax.set_xticks(range(6), labels=labels, rotation=35, ha="right")
    ax.set_title("Participant EEG-minus-order differences | Descriptive only")
    fig.colorbar(im, ax=ax, label="Difference (percentage points)", shrink=.6)
    save(fig, "FigS3_subject_contrast_heatmap")
    delta.to_csv(out/"PARTICIPANT_CONTRASTS.csv", index_label="outer_subject")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, name, title in zip(axes, names, ["EEG minus chance", "EEG minus order"]):
        t = checked[name]
        ax.hlines(y, t.mc_tail_lower, t.mc_tail_upper, color=blue, lw=1.8)
        ax.scatter(t.p_raw, y, color=blue, zorder=3)
        ax.axvline(.05, color="#777777", ls="--", lw=1)
        ax.set_yticks(y, labels=labels); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("Null tail probability / add-one p")
        ax.set_title(title)
    fig.suptitle("Monte Carlo uncertainty, B=603 | Marginal null tails, not performance intervals", fontsize=10)
    save(fig, "FigS4_monte_carlo_uncertainty")

    table = contrast.reset_index()[["representation", "setting", "eeg_mean", "trial_order_mean", "mean_difference", "ci_lower", "ci_upper"]].copy()
    for c in table.columns[2:]:
        table[c] *= 100
    table = table.rename(columns={"eeg_mean":"eeg_accuracy_pct", "trial_order_mean":"order_accuracy_pct", "mean_difference":"difference_pp", "ci_lower":"descriptive_ci_lower_pp", "ci_upper":"descriptive_ci_upper_pp"})
    table["participants_above_order"] = (delta.to_numpy() > 1e-12).sum(axis=0)
    table["participants_tied"] = (np.abs(delta.to_numpy()) <= 1e-12).sum(axis=0)
    table["participants_below_order"] = (delta.to_numpy() < -1e-12).sum(axis=0)
    table.to_csv(out/"Table1_observed_performance.csv", index=False)
    results.to_csv(out/"Table2_frozen_permutation_results.csv", index=False)
    # Standard LaTeX tabular export without optional pandas Styler dependencies.
    def tex(df, path):
        def esc(x):
            s = f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x)
            return s.replace("_", "\\_").replace("%", "\\%")
        lines = ["\\begin{tabular}{" + "l"*len(df.columns) + "}", "\\hline", " & ".join(map(esc, df.columns)) + r" \\", "\\hline"]
        lines += [" & ".join(esc(x) for x in row) + r" \\" for row in df.itertuples(index=False, name=None)]
        lines += ["\\hline", "\\end{tabular}"]
        path.write_text("\n".join(lines), encoding="utf-8")
    tex(table, out/"Table1_observed_performance.tex")
    tex(results[["analysis", "representation", "setting", "B", "exceedances", "maxstat_exceedances", "p_raw", "p_maxstat"]], out/"Table2_permutation_tests.tex")
    # Readable table pages; all figures use source statistics, not new inference.
    display1 = pd.DataFrame({"Configuration":labels,
        "EEG (%)":[f"{v:.2f}" for v in table.eeg_accuracy_pct],
        "Order (%)":[f"{v:.2f}" for v in table.order_accuracy_pct],
        "Difference (pp)":[f"{v:.2f}" for v in table.difference_pp],
        "Descriptive 95% CI":[f"[{a:.2f}, {b:.2f}]" for a,b in zip(table.descriptive_ci_lower_pp,table.descriptive_ci_upper_pp)]})
    p_rows = []
    for name in names:
        for j, (_, row) in enumerate(checked[name].iterrows()):
            p_rows.append(["EEG - 50%" if name==names[0] else "EEG - order", labels[j], str(int(row.exceedances)), f"{row.p_raw:.4f}", f"{row.p_maxstat:.4f}"])
    display2 = pd.DataFrame(p_rows,columns=["Contrast","Configuration","Exceedances","p (raw)","p (max-stat)"])
    for number, frame, title, foot in [
        (1,display1,"Observed participant-mean performance", "Intervals: existing unadjusted subject bootstrap; shared LOSO training uncertainty is not fully captured."),
        (2,display2,"Directional rating-permutation tests | B = 603", "p = (exceedances + 1) / 604. Max-stat adjustment: six configurations within each contrast family.")]:
        fig, ax = plt.subplots(figsize=(11, 3.8 if number==1 else 6))
        ax.axis("off")
        widths = [.30,.13,.14,.17,.26] if number==1 else [.19,.33,.16,.14,.18]
        artist = ax.table(cellText=frame.values,colLabels=frame.columns,cellLoc="center",colWidths=widths,loc="center")
        artist.auto_set_font_size(False); artist.set_fontsize(9); artist.scale(1,1.8)
        for (r,c), cell in artist.get_celld().items():
            cell.set_linewidth(.4); cell.set_edgecolor("#D0D9DF")
            cell.set_facecolor("#E8F0F6" if r==0 else ("#F6F8FA" if r%2==0 else "white"))
            if r==0: cell.set_text_props(weight="bold")
        ax.set_title(title,loc="left",pad=16,fontsize=12,weight="bold")
        fig.text(.5,.025,foot+"\nFixed snapshot; not final 999-permutation results.",ha="center",fontsize=8)
        save(fig,f"Table{number}_formatted")
    captions = '''SAM40 PAPER FIGURES — REVISED PACKAGE

STATUS: Fixed B=603 completed-permutation snapshot, not the planned 999 endpoint.
No training, resampling, or new hypothesis tests were run. Existing statistics were checked and rendered.

Figure 1. Conceptual evaluation design. EEG and task/trial order are parallel prediction branches evaluated on matched held-out participants and rating-pair targets. The separate rating-permutation branch summarizes previously executed full-pipeline runs. This schematic does not replace source-code and exchangeability auditing.

Figure 2. (A) EEG-minus-task/trial-order pair-accuracy differences and (B) EEG pair accuracy across six configurations. Points are equal-weight participant means. Lines reproduce the frozen package's unadjusted 95% percentile bootstrap intervals (50,000 participant resamples, no model refitting). Shared LOSO training sets induce dependence not fully captured by these descriptive intervals. The contrast reference is zero; accuracy references are 50% and the observed order mean (54.47%). A negative point estimate does not by itself establish inferiority or equivalence.

Figure S1. Rating-permutation reference distributions for EEG accuracy minus 50%. All six configurations are retained; common bins and axes are used. Orange lines mark observed statistics. p is the add-one directional value; p(max) uses a six-configuration max-stat reference within this family. Histograms are marginal, not the joint max-stat distribution.

Figure S2. Rating-permutation reference distributions for EEG-minus-task/trial-order accuracy, plotted as in Figure S1. The rating-shuffle null is not a general test of equal algorithm performance or a conditional test of all EEG information beyond order. Neither this test nor a nonsignificant result establishes absence of stress information.

Figure S3. Participant-level EEG-minus-order pair-accuracy differences in percentage points. Rows retain subject-ID order. Positive red values favor EEG descriptively; negative blue values favor order. No cellwise significance tests were conducted. Shared trials and LOSO training sets preclude treating cells as independent observations.

Figure S4. Monte Carlo uncertainty for marginal permutation tail probabilities. Dots show add-one p estimates and horizontal segments reproduce 95% Clopper-Pearson intervals for null tail probabilities. These are not performance intervals and are not an analysis of convergence under repeated stopping decisions.

Table 1. Observed performance and descriptive EEG-minus-order intervals. Percentages and percentage-point differences are distinguished. CSV and LaTeX contain source values and participant sign counts; formatted table pages show the core results.

Table 2. Actual B, exceedance counts, add-one directional p and max-stat p. Full CSV includes existing Monte Carlo intervals. Adjustments apply separately to two families of six configurations, not globally to twelve tests.

FILES: PDF and SVG are vector outputs; PNG is 400 dpi. Table CSV/LaTeX are editable. SOURCE_RESULTS.zip contains the exact frozen input. make_sam40_paper_figures.py reproduces the package with numpy, pandas and matplotlib. FIGURE_MANIFEST.json records the input SHA-256, permutation IDs, environment and limitations.

LIMITS: Completion-based subset selection and cross-permutation protocol consistency remain audit issues. No equivalence, inferiority or between-representation inferential claims are established. Do not mix rating-pair accuracy with trial macro-F1/AUROC from the separate C-search experiment.
'''
    (out/"CAPTIONS_AND_NOTES.txt").write_text(captions,encoding="utf-8")
    (out/"SOURCE_RESULTS.zip").write_bytes(raw)
    (out/"make_sam40_paper_figures.py").write_bytes(Path(__file__).read_bytes())
    manifest = {"input":str(args.input.resolve()), "input_sha256":hashlib.sha256(raw).hexdigest(),
        "B":B, "permutation_ids":sorted(ids), "python":platform.python_version(),
        "numpy":np.__version__, "pandas":pd.__version__, "matplotlib":matplotlib.__version__,
        "new_training":False, "new_tests":False, "new_bootstrap":False,
        "status":"Draft frozen snapshot; not final 999-permutation inference",
        "limitations":methods["limitations"],
        "files":[p.name for p in sorted(out.iterdir())]}
    (out/"FIGURE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = Path(str(out)+".zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, arcname=f.name)
    print("SUCCESS: rendered existing frozen results only.")
    print("Output:", out.resolve())
    print("Upload for visual review:", archive.resolve())


if __name__ == "__main__":
    main()
