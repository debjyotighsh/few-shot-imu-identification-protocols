"""Cosine-prototype head for the supervised baselines: the analysis (evaluation_protocol.md, "Cosine-prototype head for
the supervised baselines", fixed 2026-12-15, and its amendment "moved to Kaggle, both heads scored"). Written and
self-tested before any rescored output was read; run once on the Kaggle output.

Both heads come from the same Kaggle session (hd_ridge_*, hd_cos_*). The reported scores enter only as
  - the reproduction check of the Kaggle ridge scores, and
  - the scores of the four methods that keep their own heads (MDST-Net, IDNet, ProtoNet, Matching Networks).

  0. checks       every file present, 390 / 66 _done rows, no NaN; Kaggle ridge against the reported scores
  1. means        per dataset, condition and baseline: reported, Kaggle ridge, cosine, cosine - ridge
  2. rankings     per dataset and condition: Spearman between the heads over the 8 baselines and over all 12 methods;
                  the three most accurate methods and the most accurate one under each head
  3. comparisons  MDST-Net - each baseline in the primary conditions (families of 44, 44, 33), as reported: mixed model
                  (REML, t with k - 1 df), Holm; established = Holm p < 0.05 and the Bayesian correlated t-test
                  (rho = 1/5, ROPE +-1) does not decide equivalence; and the overlap-corrected t (rho = 1/5), Holm.
                  Counted for the reported scores, the Kaggle ridge scores and the cosine scores; every change listed
  4. protocol cost  C - F_s per method (UCI HAR, WISDM) and S-conv per method (SGRD-390), under each head

    python head_analysis.py DIR          # DIR holds results_audit/hd_*.csv (head_kaggle_out.zip, extracted)
    python head_analysis.py --selftest   # made-up cosine scores built from the reported ones; writes nothing

Writes results_audit\\head_analysis_{means,ranks,comparisons,cost}.csv and head_analysis_out.txt.
"""
import argparse
import io
import os
import sys

os.environ["MATCHED_SPLIT"] = "1"          # UCI HAR and WISDM on the activity-matched split, as reported

import numpy as np
import pandas as pd
from scipy import stats

import dependence_sensitivity as DS
import reply_tables as R
import sensitivity_stats as S
from strict_eval import subject_folds

BASE = ["mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "smodnn_full"]
OWN = ["mldsta_separate", "idnet_full", "protonet", "matching_full"]      # keep their own heads
US = "mldsta_separate"
NAMES = dict(S.SGRD_NAMES, mldsta_separate="MDST-Net")
CORE_TO = {"hdl": "hdl_full", "amccnn": "amccnn_full", "smodnn": "smodnn_full", "idnet": "idnet_full",
           "matching": "matching_full"}
UW_COND = {"B": "B", "H-har-k1": "H-har-k1", "F-strat": "F", "H-gait-k1-strat": "H-gait-k1", "C": "C"}
SG_COND = ["S-5", "S-5-k1", "S-50", "S-conv"]
PRIMARY = {"UCI HAR": R.PRIMARY, "WISDM": R.PRIMARY, "SGRD-390": ["S-5", "S-5-k1", "S-50"]}
DONE = {"sg": 390, "uw": 66}
REPORTED = {"UCI HAR": (0, 0), "WISDM": (1, 0), "SGRD-390": (24, 11)}      # established, of which overlap-corrected
TOL = 0.006                                                               # points; scores are stored to 0.01


def reported():
    """Reported per-subject accuracy (points) of all twelve methods, with folds as in the reported analyses."""
    core = R.load_core()
    rows = []
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        d = d[d.condition.isin(UW_COND.values())].copy()
        d["model"] = d.model.replace(CORE_TO)
        d = d[d.model.isin(BASE + OWN)]
        d["fold"] = d.subject.map(fold_of)
        rows.append(d[["dataset", "condition", "model", "subject", "fold", "acc"]])
    s = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    s = s[s.condition.isin(SG_COND) & s.model.isin(BASE + OWN)].assign(acc=lambda x: x.acc * 100, fold=lambda x: x.fold - 1)
    rows.append(s[["dataset", "condition", "model", "subject", "fold", "acc"]])
    return pd.concat(rows, ignore_index=True)


def load_kaggle(folder, rep):
    """{head: per-subject scores of the 8 baselines} from hd_<head>_<sg|uw>_<method>.csv; stops on a failed check."""
    fold = rep.drop_duplicates(["dataset", "subject"]).set_index(["dataset", "subject"]).fold
    out, problems = {}, []
    for h in ("ridge", "cos"):
        parts = []
        for ds in ("sg", "uw"):
            for b in BASE:
                p = os.path.join(folder, "results_audit", "hd_%s_%s_%s.csv" % (h, ds, b))
                if not os.path.exists(p):
                    problems.append("missing " + os.path.basename(p))
                    continue
                d = pd.read_csv(p)
                n = int((d.condition == "_done").sum())
                d = d[d.condition != "_done"]
                if n < DONE[ds] or d.acc.isna().any() or set(d.model) != {b}:
                    problems.append("%s: %d of %d _done rows, %d NaN, models %s" % (
                        os.path.basename(p), n, DONE[ds], int(d.acc.isna().sum()), sorted(set(d.model))))
                if ds == "uw":
                    d = d[d.condition.isin(UW_COND)].assign(condition=lambda x: x.condition.map(UW_COND))
                d = d.assign(acc=d.acc * 100)
                parts.append(d[["dataset", "condition", "model", "subject", "acc"]])
        if parts:
            k = pd.concat(parts, ignore_index=True)
            k["fold"] = [fold.get((a, b), np.nan) for a, b in zip(k.dataset, k.subject)]
            if k.fold.isna().any():
                problems.append("%s: %d rows of unknown subjects" % (h, int(k.fold.isna().sum())))
            out[h] = k
    if problems:
        raise SystemExit("checks failed, nothing analysed:\n  " + "\n  ".join(problems))
    return out


def combined(rep, k):
    """The twelve methods: the 8 baselines from k, the four with their own heads from the reported scores."""
    return pd.concat([k, rep[rep.model.isin(OWN)]], ignore_index=True)


def means(d):
    return d.groupby(["dataset", "condition", "model"]).acc.mean()


def established(d):
    """The reported rule and the overlap-corrected test on MDST-Net - baseline, per primary family."""
    out = []
    for ds, conds in PRIMARY.items():
        items = []
        for c in conds:
            w = d[(d.dataset == ds) & (d.condition == c)].pivot_table(index="subject", columns="model", values="acc")
            f = d[(d.dataset == ds) & (d.condition == c)].groupby("subject").fold.first()
            for b in BASE + OWN[1:]:
                p = w[[US, b]].dropna()
                items.append((c, b, pd.DataFrame(dict(d=(p[US] - p[b]).values, fold=f[p.index].values))))
        mp = [S.mixed(g)[3] for _, _, g in items]
        cp = [DS.corrected_t(g) for _, _, g in items]
        hm, hc = DS.holm(mp), DS.holm(cp)
        for i, (c, b, g) in enumerate(items):
            pe = DS.bayes(g, DS.RHO)[1]
            out.append(dict(dataset=ds, condition=c, baseline=b, diff=g.d.mean(), n=len(g), holm_mixed=hm[i],
                            holm_corrected=hc[i], established=bool(hm[i] < 0.05 and pe <= DS.DECIDE),
                            corrected=bool(hm[i] < 0.05 and hc[i] < 0.05 and pe <= DS.DECIDE)))
    return pd.DataFrame(out)


def analyse(rep, kag, out):
    pr = lambda *a: print(*a, file=out)
    # 0. reproduction of the reported scores by the Kaggle ridge scores
    pr("0. Kaggle ridge against the reported scores (8 baselines)")
    m = kag["ridge"].merge(rep, on=["dataset", "condition", "model", "subject"], suffixes=("", "_rep"))
    for ds, g in m.groupby("dataset"):
        dif = (g.acc - g.acc_rep).abs()
        pr("   %-9s %5d subject scores matched, %4d differ by more than %.3f points, largest %.2f, "
           "largest method-condition mean difference %.2f" % (
               ds, len(g), int((dif > TOL).sum()), TOL, dif.max(),
               g.assign(x=g.acc - g.acc_rep).groupby(["condition", "model"]).x.mean().abs().max()))
    pr("   Kaggle rows without a reported score: %d" % (len(kag["ridge"]) - len(m)))

    # 1. means
    mr, mk, mc = means(rep), means(kag["ridge"]), means(kag["cos"])
    mt = pd.DataFrame(dict(reported=mr, ridge=mk, cosine=mc)).dropna(subset=["ridge"]).reset_index()
    mt["cos_minus_ridge"] = mt.cosine - mt.ridge
    pr("\n1. Mean accuracy (%), cosine - ridge (Kaggle), per baseline")
    pr(mt.pivot_table(index=["dataset", "condition"], columns="model", values="cos_minus_ridge")[BASE]
       .rename(columns=NAMES).round(1).to_string())
    pr("   over all %d baseline-condition cells: median %+.1f, range %+.1f to %+.1f; cosine higher in %d" % (
        len(mt), mt.cos_minus_ridge.median(), mt.cos_minus_ridge.min(), mt.cos_minus_ridge.max(),
        int((mt.cos_minus_ridge > 0).sum())))

    # 2. rankings
    a12r, a12c = means(combined(rep, kag["ridge"])), means(combined(rep, kag["cos"]))
    rk = []
    for (ds, c), _ in mt.groupby(["dataset", "condition"]):
        r12, c12 = a12r.loc[(ds, c)], a12c.loc[(ds, c)]
        r8, c8 = r12[BASE], c12[BASE]
        top = lambda x: ", ".join(NAMES[i] for i in x.sort_values(ascending=False).index[:3])
        rk.append(dict(dataset=ds, condition=c, primary=c in PRIMARY[ds],
                       spearman_8=stats.spearmanr(r8, c8)[0], spearman_12=stats.spearmanr(r12, c12)[0],
                       top3_ridge=top(r12), top3_cos=top(c12),
                       top3_same=set(r12.nlargest(3).index) == set(c12.nlargest(3).index),
                       top1_same=r12.idxmax() == c12.idxmax(),
                       range_ridge="%.1f-%.1f" % (r12.min(), r12.max()), range_cos="%.1f-%.1f" % (c12.min(), c12.max())))
    rk = pd.DataFrame(rk)
    pr("\n2. Rankings, ridge against cosine (Kaggle; the four methods with their own heads at their reported means)")
    for _, r in rk.iterrows():
        pr("   %-9s %-10s %s  Spearman 8: %+.2f  12: %+.2f  top 3 %s, top 1 %s\n"
           "        ridge: %s | cosine: %s" % (
               r.dataset, r.condition, "primary" if r.primary else "       ", r.spearman_8, r.spearman_12,
               "same" if r.top3_same else "CHANGED", "same" if r.top1_same else "CHANGED", r.top3_ridge, r.top3_cos))
    p = rk[rk.primary]
    pr("   primary conditions (%d): Spearman 8 median %.2f (min %.2f), 12 median %.2f (min %.2f); top 3 changed in %d, "
       "top 1 in %d" % (len(p), p.spearman_8.median(), p.spearman_8.min(), p.spearman_12.median(), p.spearman_12.min(),
                        int((~p.top3_same).sum()), int((~p.top1_same).sum())))

    # 3. comparisons
    ver = {"reported": established(rep), "ridge": established(combined(rep, kag["ridge"])),
           "cosine": established(combined(rep, kag["cos"]))}
    cmp = ver["ridge"][["dataset", "condition", "baseline"]].copy()
    for v, e in ver.items():
        cmp["diff_" + v], cmp["est_" + v], cmp["corr_" + v] = e["diff"].values, e.established.values, e.corrected.values
        cmp["holm_" + v] = e.holm_mixed.values
    pr("\n3. Primary comparisons, MDST-Net - baseline: established (and also overlap-corrected)")
    for ds in PRIMARY:
        g = cmp[cmp.dataset == ds]
        pr("   %-9s n=%2d  paper %2d (%2d)  reported scores %2d (%2d)  Kaggle ridge %2d (%2d)  cosine %2d (%2d)" % (
            ds, len(g), *REPORTED[ds], g.est_reported.sum(), g.corr_reported.sum(), g.est_ridge.sum(),
            g.corr_ridge.sum(), g.est_cosine.sum(), g.corr_cosine.sum()))
    ch = cmp[(cmp.est_ridge != cmp.est_cosine) | (cmp.corr_ridge != cmp.corr_cosine)]
    pr("   changes, Kaggle ridge -> cosine (%d):" % len(ch))
    for _, r in ch.iterrows():
        lab = lambda e, c: "corrected" if c else "established" if e else "not established"
        pr("     %-9s %-10s %-14s diff %+6.2f -> %+6.2f  Holm %.3f -> %.3f  %s -> %s" % (
            r.dataset, r.condition, NAMES[r.baseline], r.diff_ridge, r.diff_cosine, r.holm_ridge, r.holm_cosine,
            lab(r.est_ridge, r.corr_ridge), lab(r.est_cosine, r.corr_cosine)))
    if ch.empty:
        pr("     none")
    sw = cmp[np.sign(cmp.diff_ridge) != np.sign(cmp.diff_cosine)]
    pr("   comparisons whose mean difference changes sign: %d of %d" % (len(sw), len(cmp)))

    # 4. protocol cost
    cost = []
    for ds in ("UCI HAR", "WISDM"):
        for h, a in (("ridge", a12r), ("cosine", a12c)):
            for mth in BASE + OWN:
                cost.append(dict(dataset=ds, head=h, model=mth, value=a.loc[(ds, "C", mth)] - a.loc[(ds, "F", mth)],
                                 measure="C - F_s"))
    for h, a in (("ridge", a12r), ("cosine", a12c)):
        for mth in BASE + OWN:
            cost.append(dict(dataset="SGRD-390", head=h, model=mth, value=a.loc[("SGRD-390", "S-conv", mth)],
                             measure="S-conv"))
    cost = pd.DataFrame(cost)
    pr("\n4. Protocol cost (twelve methods; the 8 baselines from each head)")
    for (ds, mea), g in cost.groupby(["dataset", "measure"], sort=False):
        line = "   %-9s %-8s" % (ds, mea)
        for h in ("ridge", "cosine"):
            x = g[g["head"] == h]
            b8 = x[x.model.isin(BASE)].value
            line += "  %s: 12 methods %.1f-%.1f, 8 baselines %.1f-%.1f" % (h, x.value.min(), x.value.max(), b8.min(), b8.max())
        pr(line)
    return mt, rk, cmp, cost


def selftest():
    """Kaggle ridge = the reported scores; cosine = reported + planted shifts. Checks the reproduction and the counts."""
    rep = reported()
    b = rep[rep.model.isin(BASE)]
    rng = np.random.default_rng(0)
    shift = {"mccnngru": 4.0, "wisnet": -4.0}                  # planted: MC-CNN-GRU gains, WISNet loses
    cos = b.assign(acc=b.acc + b.model.map(shift).fillna(0) + rng.normal(0, 1.0, len(b)))
    out = io.StringIO()
    mt, rk, cmp, cost = analyse(rep, {"ridge": b.copy(), "cos": cos}, out)
    print(out.getvalue())
    ok = True
    for ds, (e, c) in REPORTED.items():
        g = cmp[cmp.dataset == ds]
        good = g.est_ridge.sum() == e and g.est_reported.sum() == e and g.corr_ridge.sum() == c
        ok &= bool(good)
        print("selftest %-9s established %d (expected %d), corrected %d (expected %d): %s" % (
            ds, g.est_ridge.sum(), e, g.corr_ridge.sum(), c, "OK" if good else "MISMATCH"))
    s = mt.groupby("model").cos_minus_ridge.median()
    good = abs(s["mccnngru"] - 4) < 0.5 and abs(s["wisnet"] + 4) < 0.5 and abs(s.drop(["mccnngru", "wisnet"])).max() < 0.5
    ok &= bool(good)
    print("selftest planted shifts recovered: %s" % ("OK" if good else "MISMATCH"))
    print("SELFTEST %s" % ("PASSED" if ok else "FAILED"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rep = reported()
    kag = load_kaggle(a.folder, rep)
    out = io.StringIO()
    print("Cosine-prototype head for the supervised baselines (evaluation_protocol.md, fixed 2026-12-15)\n", file=out)
    mt, rk, cmp, cost = analyse(rep, kag, out)
    for name, d in (("means", mt), ("ranks", rk), ("comparisons", cmp), ("cost", cost)):
        d.to_csv(os.path.join(R.RES, "head_analysis_%s.csv" % name), index=False)
    open(os.path.join(R.RES, "head_analysis_out.txt"), "w", encoding="utf-8").write(out.getvalue())
    print(out.getvalue())


if __name__ == "__main__":
    main()
