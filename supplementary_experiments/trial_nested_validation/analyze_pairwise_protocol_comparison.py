#!/usr/bin/env python3
"""Audit and analyze SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1.

Place in supplementary_experiments/trial_nested_validation/ and run:
  python analyze_pairwise_protocol_comparison.py

Reads TRAINING_V1; writes ANALYSIS_V1. Frozen splits and training outputs are read-only.
Primary inferential endpoint: subject-level accuracy (40 subjects).
"""

import hashlib, json, math, sys, traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "PAIRWISE_PROTOCOL_COMPARISON_V1"
FROZEN = PROJECT / "FROZEN_PROTOCOLS"
TRAIN = PROJECT / "TRAINING_V1"
SUMMARY = TRAIN / "summary"
OUT = PROJECT / "ANALYSIS_V1"
PROTOCOLS = ["random_pair", "subject_task_grouped", "loso"]
REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]
CONFIGS = [(r, s) for r in REPS for s in SETTINGS]
PAIRS = [
    ("random_pair", "subject_task_grouped"),
    ("random_pair", "loso"),
    ("subject_task_grouped", "loso"),
]
SEED, N_BOOT = 20261116, 10000


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jread(path):
    require(path.exists(), f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False, encoding="utf-8")


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty(len(ps), float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(ps)-rank)*ps[idx]))
        out[idx] = running
    return out


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0])
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    vals = x[idx].mean(axis=1)
    return tuple(map(float, np.quantile(vals, [.025, .975])))


def paired(a, b, rng):
    """Paired effect for delta=a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(len(a) == len(b) and np.isfinite(a).all() and np.isfinite(b).all(),
            "Invalid paired subject vectors")
    d = a-b
    if np.allclose(d, 0):
        p, stat, rbc = 1.0, 0.0, 0.0
    else:
        z = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
        p, stat = float(z.pvalue), float(z.statistic)
        nz = d[~np.isclose(d, 0)]
        ranks = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
        wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        rbc = float((wp-wm)/(wp+wm)) if wp+wm else 0.0
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    lo, hi = boot_ci(d, rng)
    return {
        "n_subjects": len(d), "mean_delta_a_minus_b": float(d.mean()),
        "median_delta_a_minus_b": float(np.median(d)),
        "delta_ci95_low": lo, "delta_ci95_high": hi,
        "cohens_dz": float(d.mean()/sd) if sd else 0.0,
        "wilcoxon_statistic": stat, "wilcoxon_p_raw": p,
        "wilcoxon_rank_biserial": rbc,
        "n_a_better": int((d > 0).sum()), "n_tied": int(np.isclose(d, 0).sum()),
        "n_b_better": int((d < 0).sum()),
    }


def subject_table(df, eeg=True):
    d = df.copy()
    d["correct"] = (d.true_label.astype(int) == d.predicted_label.astype(int)).astype(int)
    keys = ["protocol", "subject_id"] + (["representation", "setting"] if eeg else [])
    rows = []
    for key, g in d.groupby(keys, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(keys, key))
        y, p = g.true_label.astype(int).to_numpy(), g.predicted_label.astype(int).to_numpy()
        row.update(subject_accuracy=float(accuracy_score(y, p)),
                   n_pair_predictions=len(g), n_unique_pairs=g.pair_id.nunique(),
                   n_repeats=g.repeat_seed.nunique())
        if len(np.unique(y)) == 2:
            row["subject_balanced_accuracy"] = float(balanced_accuracy_score(y, p))
            row["subject_auroc"] = (float(roc_auc_score(y, g.decision_score.astype(float)))
                                    if "decision_score" in g else np.nan)
        else:
            row["subject_balanced_accuracy"] = np.nan
            row["subject_auroc"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def describe(subjects, eeg=True):
    rng = np.random.default_rng(SEED)
    keys = ["protocol", "representation", "setting"] if eeg else ["protocol"]
    rows = []
    for key, g in subjects.groupby(keys, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(keys, key))
        for metric in ["subject_accuracy", "subject_balanced_accuracy", "subject_auroc"]:
            x = g[metric].astype(float).to_numpy()
            x = x[np.isfinite(x)]
            lo, hi = boot_ci(x, rng)
            rows.append({
                **base, "endpoint": metric, "n_subjects_total": g.subject_id.nunique(),
                "n_subjects_valid": len(x),
                "coverage": len(x)/g.subject_id.nunique(),
                "mean": float(np.mean(x)) if len(x) else np.nan,
                "sd": float(np.std(x, ddof=1)) if len(x)>1 else np.nan,
                "median": float(np.median(x)) if len(x) else np.nan,
                "q1": float(np.quantile(x,.25)) if len(x) else np.nan,
                "q3": float(np.quantile(x,.75)) if len(x) else np.nan,
                "min": float(np.min(x)) if len(x) else np.nan,
                "max": float(np.max(x)) if len(x) else np.nan,
                "bootstrap_ci95_low": lo, "bootstrap_ci95_high": hi,
            })
    return pd.DataFrame(rows)


def load_and_audit():
    freeze_path = FROZEN / "SPLIT_FREEZE_MANIFEST.json"
    freeze = jread(freeze_path)
    runid = jread(TRAIN / "TRAINING_RUN_MANIFEST.json")
    audit = jread(TRAIN / "RUN_AUDIT.json")
    fhash = sha(freeze_path)
    require(freeze.get("status") == "FROZEN", "Frozen split status is not FROZEN")
    require(runid.get("freeze_manifest_sha256") == fhash, "Training/freeze hash mismatch")
    require(audit.get("freeze_manifest_sha256") == fhash, "Audit/freeze hash mismatch")
    require(audit.get("status") == "PASS" and audit.get("full_status") == "PASS"
            and audit.get("smoke_status") == "PASS", "Smoke/full run audit is not PASS")
    require(audit.get("completed_eeg_configs") == 540
            and audit.get("completed_baselines") == 90, "Training completion counts mismatch")
    for name, expected in freeze["output_sha256"].items():
        p = FROZEN / name
        require(p.exists() and sha(p) == expected, f"Frozen file hash mismatch: {name}")

    run = pd.read_csv(TRAIN / "RUN_MANIFEST.csv")
    br = pd.read_csv(TRAIN / "BASELINE_MANIFEST.csv")
    m = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_OUTER_METRICS.csv")
    p = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_OUTER_PREDICTIONS.csv")
    bm = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_BASELINE_METRICS.csv")
    bp = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_BASELINE_PREDICTIONS.csv")
    inner = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_INNER_CV.csv")
    audits = pd.read_csv(SUMMARY / "SAM40_THREE_PROTOCOL_AUDIT.csv")

    require(len(run)==540 and (run.status=="COMPLETE").all(), "RUN_MANIFEST not 540/540")
    require(len(br)==90 and (br.status=="COMPLETE").all(), "BASELINE_MANIFEST not 90/90")
    require(len(m)==540 and len(bm)==90 and len(audits)==540, "Metric/audit row counts mismatch")
    require(len(inner)==12960, "Inner CV must contain 12,960 rows")

    ek = ["protocol","repeat_seed","outer_fold","representation","setting"]
    bk = ["protocol","repeat_seed","outer_fold"]
    require(not m.duplicated(ek).any(), "Duplicate EEG metric key")
    require(not p.duplicated(ek+["pair_id"]).any(), "Duplicate EEG pair prediction")
    require(not bm.duplicated(bk).any(), "Duplicate baseline metric key")
    require(not bp.duplicated(bk+["pair_id"]).any(), "Duplicate baseline prediction")

    exp = {"random_pair":1475, "subject_task_grouped":1475, "loso":295}
    reps = {"random_pair":5, "subject_task_grouped":5, "loso":1}
    for protocol in PROTOCOLS:
        for rep in REPS:
            for setting in SETTINGS:
                g = p[(p.protocol==protocol)&(p.representation==rep)&(p.setting==setting)]
                require(len(g)==exp[protocol], f"Prediction row count mismatch: {protocol}/{rep}/{setting}")
                counts = g.groupby("pair_id").size()
                require(len(counts)==295 and (counts==reps[protocol]).all(),
                        f"Pair coverage mismatch: {protocol}/{rep}/{setting}")
        g = bp[bp.protocol==protocol]
        counts = g.groupby("pair_id").size()
        require(len(g)==exp[protocol] and len(counts)==295 and (counts==reps[protocol]).all(),
                f"Baseline pair coverage mismatch: {protocol}")

    require(p.groupby("pair_id").true_label.nunique().max()==1, "Pair labels vary across predictions")
    require(p.groupby("pair_id").subject_id.nunique().max()==1, "Pair subject identity varies")
    require(np.isfinite(p.decision_score.astype(float)).all(), "Non-finite decision score")

    # Ensure each EEG outer fold evaluates the exact same pair set as its baseline.
    for key, g in p.groupby(bk, sort=False):
        b = bp
        for col, val in zip(bk,key):
            b = b[b[col].astype(str)==str(val)]
        require(set(g.pair_id.astype(str))==set(b.pair_id.astype(str)),
                f"EEG/baseline held-out pair mismatch: {key}")

    # Reproduce each stored fold subject-macro accuracy from predictions.
    for keys, df, met in [(ek,p,m),(bk,bp,bm)]:
        for key,g in df.groupby(keys,sort=False):
            q=met
            for col,val in zip(keys,key):
                q=q[q[col].astype(str)==str(val)]
            require(len(q)==1, f"Missing fold metric {key}")
            corr=(g.true_label.astype(int)==g.predicted_label.astype(int))
            recomputed=pd.DataFrame({"sid":g.subject_id.to_numpy(),"ok":corr.to_numpy()}).groupby("sid").ok.mean().mean()
            require(abs(float(recomputed)-float(q.iloc[0].subject_macro_accuracy))<1e-10,
                    f"Fold subject-macro accuracy mismatch {key}")

    for key,g in inner.groupby(ek,sort=False):
        require(len(g)==24 and g.C.nunique()==4, f"Inner-CV structure mismatch {key}")
        for c,cg in g.groupby("C"):
            require((cg.inner_fold.astype(str)=="OOF_SUMMARY").sum()==1
                    and (cg.inner_fold.astype(str)!="OOF_SUMMARY").sum()==5,
                    f"Inner fold count mismatch {key}, C={c}")

    print("POST-TRAINING AUDIT PASS")
    print(f"EEG configs {len(run)}/540; baselines {len(br)}/90")
    print(f"EEG metrics {len(m)}; EEG predictions {len(p)}")
    print(f"Baseline metrics {len(bm)}; baseline predictions {len(bp)}")
    print(f"Inner-CV rows {len(inner)}; frozen SHA-256 PASS")
    print("Pair coverage, EEG/baseline held-out sets, and fold metrics: PASS")
    return fhash,audit,m,p,bm,bp


def analyze(fhash,audit,m,p,bm,bp):
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    es=subject_table(p,True)
    bs=subject_table(bp,False)
    save(es,"SUBJECT_LEVEL_EEG_METRICS.csv")
    save(bs,"SUBJECT_LEVEL_BASELINE_METRICS.csv")
    ed=describe(es,True); bd=describe(bs,False)
    save(ed,"EEG_SUBJECT_LEVEL_DESCRIPTIVES.csv")
    save(bd,"BASELINE_SUBJECT_LEVEL_DESCRIPTIVES.csv")

    pooled=[]
    for key,g in p.groupby(["protocol","representation","setting"]):
        pooled.append({"protocol":key[0],"representation":key[1],"setting":key[2],
                       "n_pair_predictions":len(g),"n_unique_pairs":g.pair_id.nunique(),
                       "pooled_pair_accuracy":float((g.true_label.astype(int)==g.predicted_label.astype(int)).mean()),
                       "n_outer_folds":g.outer_fold.nunique()})
    save(pd.DataFrame(pooled),"POOLED_PAIR_LEVEL_DESCRIPTIVES.csv")

    coverage=m.groupby(["protocol","representation","setting"]).agg(
        n_outer_folds=("outer_fold","nunique"),
        folds_with_both_classes=("test_has_both_classes","sum"),
        mean_fold_auroc=("pair_auroc","mean"),
        sd_fold_auroc=("pair_auroc","std"),
        mean_fold_balanced_accuracy=("pair_balanced_accuracy","mean"),
    ).reset_index()
    coverage["auroc_fold_coverage"]=coverage.folds_with_both_classes/coverage.n_outer_folds
    save(coverage,"FOLD_METRIC_COVERAGE.csv")

    omnibus=[]; pairrows=[]
    for rep,setting in CONFIGS:
        g=es[(es.representation==rep)&(es.setting==setting)]
        pivot=g.pivot(index="subject_id",columns="protocol",values="subject_accuracy").reindex(columns=PROTOCOLS)
        require(pivot.shape==(40,3) and not pivot.isna().any().any(),f"Incomplete matched subjects {rep}/{setting}")
        fr=friedmanchisquare(*(pivot[c].to_numpy() for c in PROTOCOLS))
        omnibus.append({"representation":rep,"setting":setting,"n_subjects":40,
                        "friedman_statistic":float(fr.statistic),"friedman_p_raw":float(fr.pvalue)})
        for a,b in PAIRS:
            d=paired(pivot[a].to_numpy(),pivot[b].to_numpy(),rng)
            pairrows.append({"representation":rep,"setting":setting,
                             "comparison":f"{a} - {b}","protocol_a":a,"protocol_b":b,**d})
    od=pd.DataFrame(omnibus); od["friedman_p_holm_6"]=holm(od.friedman_p_raw)
    pdw=pd.DataFrame(pairrows); pdw["wilcoxon_p_holm_18"]=holm(pdw.wilcoxon_p_raw)
    save(od,"FRIEDMAN_OMNIBUS_TESTS.csv")
    save(pdw,"PROTOCOL_PAIRED_WILCOXON_TESTS.csv")

    base_tests=[]; deltas=[]
    for rep,setting in CONFIGS:
        for protocol in PROTOCOLS:
            a=es[(es.protocol==protocol)&(es.representation==rep)&(es.setting==setting)].set_index("subject_id")
            b=bs[bs.protocol==protocol].set_index("subject_id")
            ids=sorted(set(a.index)&set(b.index))
            require(len(ids)==40,f"Baseline subject matching incomplete {protocol}/{rep}/{setting}")
            x=a.loc[ids].subject_accuracy.to_numpy()
            y=b.loc[ids].subject_accuracy.to_numpy()
            st=paired(x,y,rng); diff=x-y
            base_tests.append({"protocol":protocol,"representation":rep,"setting":setting,
                               "comparison":"EEG - task_trial_order_baseline",**st})
            deltas.append({"protocol":protocol,"representation":rep,"setting":setting,
                           "n_subjects":40,"mean_accuracy_gain":float(diff.mean()),
                           "gain_ci95_low":st["delta_ci95_low"],"gain_ci95_high":st["delta_ci95_high"],
                           "subjects_below_baseline":int((diff<0).sum()),
                           "below_baseline_rate":float((diff<0).mean()),
                           "subjects_equal_baseline":int(np.isclose(diff,0).sum()),
                           "subjects_above_baseline":int((diff>0).sum()),
                           "interpretation":"EEG-below-baseline rate; not classical adaptation negative transfer"})
    bt=pd.DataFrame(base_tests); bt["wilcoxon_p_holm_18"]=holm(bt.wilcoxon_p_raw)
    save(bt,"EEG_VS_BASELINE_PAIRED_TESTS.csv")
    save(pd.DataFrame(deltas),"EEG_VS_BASELINE_SUBJECT_DELTAS.csv")

    # Exploratory selective risk: rank by absolute, uncalibrated decision margin; no threshold tuning.
    risk=[]
    for key,g in p.groupby(["protocol","representation","setting"]):
        for frac in np.arange(.1,1.01,.1):
            risks=[]; actual_cov=[]
            for sid,sg in g.groupby("subject_id"):
                n=max(1,int(math.ceil(len(sg)*frac)))
                top=sg.assign(margin=sg.decision_score.astype(float).abs()).nlargest(n,"margin")
                acc=(top.true_label.astype(int)==top.predicted_label.astype(int)).mean()
                risks.append(1-float(acc)); actual_cov.append(len(top)/len(sg))
            risk.append({"protocol":key[0],"representation":key[1],"setting":key[2],
                         "nominal_coverage":round(float(frac),1),
                         "mean_subject_coverage":float(np.mean(actual_cov)),
                         "mean_subject_selective_risk":float(np.mean(risks)),
                         "n_subjects":len(risks),
                         "confidence_measure":"absolute uncalibrated SVM decision margin",
                         "status":"exploratory; no threshold tuning"})
    risk=pd.DataFrame(risk); save(risk,"EXPLORATORY_COVERAGE_RISK.csv")

    # Figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(15,9),sharey=True)
    for ax,(rep,setting) in zip(axs.flat,CONFIGS):
        g=es[(es.representation==rep)&(es.setting==setting)]
        vals=[g[g.protocol==pr].subject_accuracy.to_numpy() for pr in PROTOCOLS]
        ax.boxplot(vals,tick_labels=["Random Pair","Subject-Task Grouped","LOSO"])
        ax.set_title(f"{rep} / {setting}"); ax.set_ylabel("Subject-level accuracy")
        ax.tick_params(axis="x",labelrotation=10); ax.grid(axis="y",alpha=.25)
    fig.tight_layout(); fig.savefig(OUT/"FIGURE_1_SUBJECT_ACCURACY_BY_PROTOCOL.png",dpi=220); plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(15,9),sharey=True)
    for ax,(rep,setting) in zip(axs.flat,CONFIGS):
        g=risk[(risk.representation==rep)&(risk.setting==setting)]
        for pr in PROTOCOLS:
            q=g[g.protocol==pr].sort_values("mean_subject_coverage")
            ax.plot(q.mean_subject_coverage,q.mean_subject_selective_risk,marker="o",label=pr)
        ax.set_title(f"{rep} / {setting}"); ax.set_xlabel("Mean subject coverage")
        ax.set_ylabel("Mean subject selective risk"); ax.grid(alpha=.25)
    axs[0,0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT/"FIGURE_2_EXPLORATORY_COVERAGE_RISK.png",dpi=220); plt.close(fig)

    # Report.
    lines=[
      "# SAM40 Pairwise Protocol Comparison — Statistical Analysis","",
      f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
      f"- Frozen manifest SHA-256: `{fhash}`",
      "- Training: EEG 540/540; baseline 90/90; Smoke PASS; Full PASS.",
      "- Inferential unit: subject (n=40). Primary endpoint: subject-level accuracy.",
      "- Bootstrap: subject-level percentile 95% CI, 10,000 resamples.",
      "- Friedman omnibus; paired two-sided Wilcoxon; Holm correction.",
      "",
      "## Protocol meaning",
      "- Random Pair: subject overlap is expected; leakage-permissive pair-level benchmark.",
      "- Subject-Task Grouped: subject-task groups are isolated, but the same subject may occur in other tasks in both train and test.",
      "- LOSO: held-out subject is excluded from training; direct unseen-subject evaluation.",
      "",
      "## Subject-level accuracy",
      "| Protocol | Representation | Setting | Mean ± SD | Median [Q1,Q3] | Bootstrap 95% CI |",
      "|---|---|---|---:|---:|---:|"
    ]
    for r in ed[ed.endpoint=="subject_accuracy"].itertuples(index=False):
        lines.append(f"| {r.protocol} | {r.representation} | {r.setting} | {r.mean:.4f} ± {r.sd:.4f} | {r.median:.4f} [{r.q1:.4f},{r.q3:.4f}] | [{r.bootstrap_ci95_low:.4f},{r.bootstrap_ci95_high:.4f}] |")
    lines += ["","## Friedman tests","",
      "| Representation | Setting | Statistic | Raw p | Holm p (6) |","|---|---|---:|---:|---:|"]
    for r in od.itertuples(index=False):
        lines.append(f"| {r.representation} | {r.setting} | {r.friedman_statistic:.4f} | {r.friedman_p_raw:.6g} | {r.friedman_p_holm_6:.6g} |")
    lines += ["","## Paired protocol comparisons",
      "Delta = protocol A minus protocol B; Holm adjustment across 18 planned tests.",
      "| Configuration | Comparison | Mean delta | 95% CI | Cohen's dz | Raw p | Holm p |",
      "|---|---|---:|---:|---:|---:|---:|"]
    for r in pdw.itertuples(index=False):
        lines.append(f"| {r.representation}/{r.setting} | {r.comparison} | {r.mean_delta_a_minus_b:.4f} | [{r.delta_ci95_low:.4f},{r.delta_ci95_high:.4f}] | {r.cohens_dz:.3f} | {r.wilcoxon_p_raw:.6g} | {r.wilcoxon_p_holm_18:.6g} |")
    lines += ["","## EEG versus task/trial-order baseline",
      "Below-baseline rate is descriptive and is not called classical adaptation negative transfer.",
      "| Protocol | Representation | Setting | Mean gain | 95% CI | Below baseline | Rate | Holm p |",
      "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in pd.DataFrame(deltas).itertuples(index=False):
        t=bt[(bt.protocol==r.protocol)&(bt.representation==r.representation)&(bt.setting==r.setting)].iloc[0]
        lines.append(f"| {r.protocol} | {r.representation} | {r.setting} | {r.mean_accuracy_gain:.4f} | [{r.gain_ci95_low:.4f},{r.gain_ci95_high:.4f}] | {r.subjects_below_baseline}/40 | {r.below_baseline_rate:.1%} | {t.wilcoxon_p_holm_18:.6g} |")
    lines += ["","## AUROC fold coverage",
      "| Protocol | Representation | Setting | Folds | Both classes | Coverage | Mean fold AUROC |",
      "|---|---|---|---:|---:|---:|---:|"]
    for r in coverage.itertuples(index=False):
        lines.append(f"| {r.protocol} | {r.representation} | {r.setting} | {r.n_outer_folds} | {r.folds_with_both_classes} | {r.auroc_fold_coverage:.1%} | {r.mean_fold_auroc:.4f} |")
    lines += ["","## Interpretation constraints",
      "1. Random Pair is not unseen-subject generalization.",
      "2. Subject-Task Grouped is not fully subject-disjoint.",
      "3. LOSO is the unseen-subject protocol.",
      "4. The subject is the inferential unit; repeated pair predictions are not independent subjects.",
      "5. AUROC must be accompanied by coverage when a held-out subject/fold has one class only.",
      "6. EEG-below-baseline is not labelled classical negative transfer.",
      "7. Coverage-risk curves use absolute uncalibrated SVM margins; they are exploratory and no threshold was tuned.",
      "",
      "## Files",
      "- SUBJECT_LEVEL_EEG_METRICS.csv",
      "- SUBJECT_LEVEL_BASELINE_METRICS.csv",
      "- EEG_SUBJECT_LEVEL_DESCRIPTIVES.csv",
      "- BASELINE_SUBJECT_LEVEL_DESCRIPTIVES.csv",
      "- POOLED_PAIR_LEVEL_DESCRIPTIVES.csv",
      "- FOLD_METRIC_COVERAGE.csv",
      "- FRIEDMAN_OMNIBUS_TESTS.csv",
      "- PROTOCOL_PAIRED_WILCOXON_TESTS.csv",
      "- EEG_VS_BASELINE_PAIRED_TESTS.csv",
      "- EEG_VS_BASELINE_SUBJECT_DELTAS.csv",
      "- EXPLORATORY_COVERAGE_RISK.csv",
      "- FIGURE_1_SUBJECT_ACCURACY_BY_PROTOCOL.png",
      "- FIGURE_2_EXPLORATORY_COVERAGE_RISK.png"]
    (OUT/"STATISTICAL_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

    result={"experiment":"SAM40_PAIRWISE_PROTOCOL_COMPARISON_V1","status":"PASS",
            "eeg_configs_verified":540,"baselines_verified":90,"subjects":40,
            "inferential_unit":"subject","bootstrap_resamples":N_BOOT,
            "freeze_manifest_sha256":fhash,
            "generated_at":datetime.now().isoformat(timespec="seconds"),
            "frozen_inputs_modified":False}
    (OUT/"ANALYSIS_AUDIT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("\nANALYSIS RESULT: PASS")
    print("Output:",OUT)
    print("Report:",OUT/"STATISTICAL_REPORT.md")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fhash,audit,m,p,bm,bp=load_and_audit()
    analyze(fhash,audit,m,p,bm,bp)


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        print("ANALYSIS STOPPED:",repr(e),file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
