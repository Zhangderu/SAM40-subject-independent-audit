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

    # Figure 1: conceptual only; no unverifiable implementation details.
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    ax.set(xlim=(0, 10), ylim=(0, 6))
    ax.axis("off")
    def box(x, y, text, color="#EDF5FA"):
        ax.add_patch(FancyBboxPatch((x, y), 2.7, 0.9, boxstyle="round,pad=0.1", facecolor=color, edgecolor="#8696A4"))
        ax.text(x+1.35, y+0.45, text, ha="center", va="center", fontsize=9)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#52616B"})
    box(.2, 4.8, "SAM40 EEG and ratings\n40 evaluated participants")
    box(3.65, 4.8, "Within-task rating pairs\nTie and direction rules: audit")
    box(7.1, 4.8, "Nested subject-held-out\nevaluation")
    arrow((3, 5.25), (3.55, 5.25)); arrow((6.45, 5.25), (7, 5.25))
    box(.2, 2.7, "EEG: three representations\nRAW / PCA64")
    box(3.65, 2.7, "Task/trial-order comparator\nMatched held-out targets", "#FFF2E9")
    box(7.1, 2.7, "Participant-equal accuracy\nEEG minus order")
    arrow((8.45, 4.7), (8.45, 3.7)); arrow((3, 3.15), (3.55, 3.15)); arrow((6.45, 3.15), (7, 3.15))
    box(.2, .65, "Rating shuffles within\nparticipant × task")
    box(3.65, .65, "Rebuild pairs and rerun\nfull nested pipeline")
    box(7.1, .65, "Frozen null: B = 603\nDirectional p and max-stat")
    arrow((3, 1.1), (3.55, 1.1)); arrow((6.45, 1.1), (7, 1.1))
    ax.text(5, .15, "Conceptual design; implementation and exchangeability require audit. Snapshot, not final 999 permutations.", ha="center", fontsize=8)
    save(fig, "Fig1_conceptual_workflow")

    # Figure 2: reuse intervals already computed; never rerun bootstrap.
    chance, contrast = checked[names[0]], checked[names[1]]
    y = np.arange(6)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, tab, shift, title, xlabel in [
        (axes[0], chance, .5, "A  EEG pair accuracy", "Participant-mean accuracy (%)"),
        (axes[1], contrast, 0, "B  EEG minus task/trial order", "Difference (percentage points)")]:
        m = (tab.mean_difference.to_numpy()+shift)*100
        lo = (tab.ci_lower.to_numpy()+shift)*100
        hi = (tab.ci_upper.to_numpy()+shift)*100
        ax.hlines(y, lo, hi, color=blue, linewidth=1.6)
        ax.scatter(m, y, color=blue, s=35, zorder=3)
        ax.axvline(50 if shift else 0, color="#666666", ls="--", lw=1)
        if shift:
            require(np.allclose(tab.trial_order_mean, tab.trial_order_mean.iloc[0]), "Order baseline not constant")
            ax.axvline(tab.trial_order_mean.iloc[0]*100, color=orange, ls=":", label="Order baseline")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_yticks(y, labels=labels)
        ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Frozen B=603 snapshot | Unadjusted descriptive 95% subject-bootstrap intervals", fontsize=10)
    save(fig, "Fig2_accuracy_and_order_contrast")

    # Figure 3: all marginal distributions, without selecting favorable configurations.
    fig, axes = plt.subplots(2, 6, figsize=(15, 6.3), constrained_layout=True)
    for i, name in enumerate(names):
        n, tab = nulls[name]*100, checked[name]
        for j in range(6):
            ax = axes[i, j]
            ax.hist(n[:, j], bins=22, color="#9FC5D9", edgecolor="white", linewidth=.3)
            ax.axvline(tab.iloc[j].mean_difference*100, color=orange, lw=1.5)
            ax.axvline(0, color="#777777", lw=.7, ls=":")
            ax.set_title(labels[j], fontsize=8)
            ax.text(.03, .97, f"p={tab.iloc[j].p_raw:.4f}\np(max)={tab.iloc[j].p_maxstat:.4f}", transform=ax.transAxes, va="top", fontsize=7)
            ax.set_xlabel("Difference (pp)", fontsize=8)
            if j == 0:
                ax.set_ylabel(("EEG - 50%" if i == 0 else "EEG - order") + "\nPermutation count")
    fig.suptitle("Rating-shuffle reference | B=603 snapshot | Orange: observed statistic", fontsize=11)
    save(fig, "Fig3_rating_permutation_distributions")

    delta = pd.DataFrame({f"{r}/{s}": (wide.xs((r,s), level=(1,2))[models[0]] - wide.xs((r,s), level=(1,2))[models[1]]).reindex(subjects) for r,s in configs})
    fig, ax = plt.subplots(figsize=(8, 10), constrained_layout=True)
    limit = max(float(np.abs(delta.to_numpy()).max()*100), 1.)
    im = ax.imshow(delta.to_numpy()*100, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_yticks(range(40), labels=subjects, fontsize=7)
    ax.set_xticks(range(6), labels=labels, rotation=35, ha="right")
    ax.set_title("Participant EEG-minus-order differences | Descriptive only")
    fig.colorbar(im, ax=ax, label="Difference (percentage points)", shrink=.6)
    save(fig, "FigS1_subject_contrast_heatmap")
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
    save(fig, "FigS2_monte_carlo_uncertainty")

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
