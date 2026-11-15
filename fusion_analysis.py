"""Fusion study analysis, as fixed in evaluation_protocol.md ("Fusion study: is DSTIM needed?"), on UCI HAR and
WISDM, conditions B and F, five subject folds.

Every variant is compared with the reported ML-DSTA (reply_core.csv) on the same subjects and episodes:
  - mean and 95% CI over test subjects;
  - variant minus reported ML-DSTA per subject, the folds favouring each side, Wilcoxon-Pratt, Holm over all
    variants x {B, F} of the dataset, firm when Holm p < 0.05 and at least 4 of 5 folds agree;
  - the three fold-level analyses of sensitivity_stats.py (mixed model with t on 4 df, Bayesian correlated t-test
    with ROPE +-1 point, hierarchical bootstrap interval);
  - for the seed repeats, the spread across the three seeds of DSTIM and of concatenation, per fold;
  - from the training logs, epochs trained and gradient norms, as a description of stability.

    python fusion_analysis.py --runs results_audit\\kaggle_fusion_s1\\results_audit

Writes results_audit\\fusion_study.csv and fusion_seeds.csv, and prints the summary.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import reply_tables as R
import sensitivity_stats as S
from strict_eval import subject_folds

# (tag, row model, group); the reported ML-DSTA is mldsta_separate in reply_core.csv
VARIANTS = [
    ("concat", "mldsta_concat2_separate", "fusion"), ("concatseed1", "mldsta_concatseed1_separate", "fusion"),
    ("concatseed2", "mldsta_concatseed2_separate", "fusion"), ("concatmlp", "mldsta_concatmlp_separate", "fusion"),
    ("gated", "mldsta_gated_separate", "fusion"), ("film", "mldsta_film_separate", "fusion"),
    ("noblend", "mldsta_noblend_separate", "fusion"), ("noattn", "mldsta_noattn_separate", "fusion"),
    ("nomult", "mldsta_nomult_separate", "fusion"), ("nocons", "mldsta_nocons_separate", "fusion"),
    ("fullseed1", "mldsta_fullseed1_separate", "seed"), ("fullseed2", "mldsta_fullseed2_separate", "seed"),
    ("temporal", "mldsta_temporal_separate", "ablation"), ("spectral", "mldsta_spectral_separate", "ablation"),
    ("k1", "mldsta_full1_separate", "ablation"), ("steps0", "mldsta_steps0_separate", "ablation"),
    ("sup", "mldsta_sup", "ablation"), ("shared", "mldsta_shared_shared", "ablation"),
    ("nograv", "mldsta_nograv_separate", "ablation"),
]
PARAMS = {"full": (483457, 398657), "concat": (252929, 168129), "concatmlp": (483801, 399001), "gated": (302081, 217281),
          "film": (351745, 266945), "noblend": (434049, 349249), "noattn": (417537, 332737), "nomult": (467073, 382273),
          "temporal": (102529, 100929), "spectral": (150400, 67200)}


def load_all(runs):
    core = R.load("reply_core.csv")
    parts = [core[core.model == R.US], R.load("reply_select.csv")]
    for f in glob.glob(os.path.join(runs, "fusion_*.csv")):
        d = pd.read_csv(f)
        parts.append(d[d.condition != "_done"].assign(acc=lambda x: x.acc * 100))
    a = pd.concat(parts, ignore_index=True)
    return a[a.condition.isin(["B", "F"])]


def compare(a):
    rows, pairs = [], []
    for ds in ("UCI HAR", "WISDM"):
        d = a[a.dataset == ds]
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        for c in ("B", "F"):
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            ref = R.ci(w[R.US])
            for tag, model, group in VARIANTS:
                if model not in w:
                    continue
                p = w[[R.US, model]].dropna()
                diff = p[model] - p[R.US]
                fd = diff.groupby([fold_of[s] for s in diff.index]).mean()
                m, h, n = R.ci(p[model])
                rows.append(dict(dataset=ds, condition=c, tag=tag, group=group, n=n, mean=m, ci95=h, ref_mean=ref[0],
                                 diff=diff.mean(), ahead=int((fd > 0).sum()), behind=int((fd < 0).sum()),
                                 p=R.pratt(diff)))
                pairs += [(ds, c, tag, s, fold_of[s], v) for s, v in diff.items()]
    r = pd.DataFrame(rows)
    r["holm"] = np.nan
    for ds, idx in r.groupby("dataset").groups.items():
        r.loc[idx, "holm"] = R.holm(r.loc[idx, "p"]).values
    r["firm"] = np.where((r.holm < 0.05) & (r["diff"] > 0) & (r.ahead >= 4), "variant ahead",
                         np.where((r.holm < 0.05) & (r["diff"] < 0) & (r.behind >= 4), "reported ahead", ""))
    pairs = pd.DataFrame(pairs, columns=["dataset", "condition", "tag", "subject", "fold", "d"])
    sens = []
    for (ds, c, tag), g in pairs.groupby(["dataset", "condition", "tag"], sort=False):
        mu, lo, hi, pm, ok = S.mixed(g)
        pb, pe, pw = S.bayes(g)
        blo, bhi = S.boot(g)
        sens.append(dict(dataset=ds, condition=c, tag=tag, mixed_p=pm, p_better=pb, p_equiv=pe, p_worse=pw,
                         boot_lo=blo, boot_hi=bhi, mixed_converged=ok))
    s = pd.DataFrame(sens)
    r = r.merge(s, on=["dataset", "condition", "tag"])
    r["mixed_holm"] = np.nan
    for ds, idx in r.groupby("dataset").groups.items():
        r.loc[idx, "mixed_holm"] = R.holm(r.loc[idx, "mixed_p"].fillna(1.0)).values
    r["bayes"] = np.select([r.p_better > S.DECIDE, r.p_equiv > S.DECIDE, r.p_worse > S.DECIDE],
                           ["variant better", "equivalent", "reported better"], "undecided")
    r["params"] = [PARAMS.get(t, (np.nan, np.nan))[0 if ds == "UCI HAR" else 1] for t, ds in zip(r.tag, r.dataset)]
    return r


def seeds(a):
    """Per fold and dataset/condition: mean of each of the three seeds, for DSTIM and for concatenation."""
    sets = {"DSTIM": [R.US, "mldsta_fullseed1_separate", "mldsta_fullseed2_separate"],
            "concat": ["mldsta_concat2_separate", "mldsta_concatseed1_separate", "mldsta_concatseed2_separate"]}
    out = []
    for ds in ("UCI HAR", "WISDM"):
        d = a[a.dataset == ds]
        fold_of = {s: i + 1 for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        for c in ("B", "F"):
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            for name, ms in sets.items():
                fm = w[ms].groupby([fold_of[s] for s in w.index]).mean()
                for fold, v in fm.iterrows():
                    out.append(dict(dataset=ds, condition=c, fusion=name, fold=fold, seed0=v.iloc[0], seed1=v.iloc[1],
                                    seed2=v.iloc[2], sd=v.std(ddof=1), mean3=v.mean()))
    return pd.DataFrame(out)


def logs(runs):
    pat = re.compile(r"epoch (\d+): act loss (\S+) grad (\S+) \| gait loss (\S+) grad (\S+) \| val (.*)")
    out = []
    for f in sorted(glob.glob(os.path.join(runs, "fusion_*.log"))):
        tag = os.path.basename(f)[7:-4]
        ep, ag, gg, runs_ = [], [], [], 0
        for line in open(f, encoding="utf-8", errors="replace"):
            m = pat.search(line)
            if m:
                e = int(m.group(1))
                if e == 1:
                    runs_ += 1
                ep.append(e); ag.append(float(m.group(3))); gg.append(float(m.group(5)))
        if not runs_:
            continue
        ag, gg = np.array(ag), np.array(gg)
        out.append(dict(tag=tag, trainings=runs_, mean_epochs=len(ep) / runs_, act_grad_median=np.nanmedian(ag),
                        act_grad_max=np.nanmax(ag), gait_grad_median=np.nanmedian(gg), gait_grad_max=np.nanmax(gg),
                        nan_epochs=int(np.isnan(ag).sum() + np.isnan(gg).sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    a = load_all(args.runs)
    r = compare(a)
    r.to_csv(os.path.join(R.RES, "fusion_study.csv"), index=False)
    sd = seeds(a)
    sd.to_csv(os.path.join(R.RES, "fusion_seeds.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    show = r[["dataset", "condition", "tag", "params", "mean", "ci95", "ref_mean", "diff", "ahead", "behind", "holm",
              "firm", "mixed_holm", "boot_lo", "boot_hi", "p_better", "p_equiv", "p_worse"]]
    print(show.to_string(index=False, float_format=lambda v: "%.3g" % v))
    print("\nseeds: per-fold spread (SD over 3 seeds), mean over folds; and the fold-mean gap concat - DSTIM")
    for (ds, c), g in sd.groupby(["dataset", "condition"]):
        dst, cat = g[g.fusion == "DSTIM"].set_index("fold"), g[g.fusion == "concat"].set_index("fold")
        gap = cat.mean3 - dst.mean3
        print("  %-8s %s  SD DSTIM %.2f  SD concat %.2f | gap per fold %s | mean gap %+.2f" % (
            ds, c, dst.sd.mean(), cat.sd.mean(), " ".join("%+.1f" % v for v in gap), gap.mean()))
    print("\ntraining logs:")
    print(logs(args.runs).to_string(index=False, float_format=lambda v: "%.3g" % v))


if __name__ == "__main__":
    main()
