"""New method study, development stage, with the SGRD-390 seed test: the analysis fixed in evaluation_protocol.md
("New method study, development stage ..." and "Output received and details fixed before the analysis").

Reads results_audit\\kaggle_newmodel\\results_audit\\nm_*.csv (24 runs, seeds 0-2). Run once.

  1. Reproduction check: seed-0 reruns against the benchmark rows (descriptive).
  2. Selection: per dataset (UCI HAR, WISDM), validation F of every candidate x alpha, averaged over seeds; the
     chosen design, combined over the two datasets by the fixed rule.
  3. Candidate analysis (test subjects): C1, C2, C2+rule, C3, C3+rule against C0, seed-averaged, D, F, H-gait-k1,
     H-gait-k5; Wilcoxon-Pratt, Holm over 20 per dataset, firm rule; mixed model, Bayesian test, bootstrap.
  4. SGRD-390 seed test: per-seed means, seed SD, ML-DSTA against MC-CNN-GRU and AMC-CNN (Holm over 4), the 3 x 3
     seed pairings per fold; C2 and C3 against C0, descriptive.
  5. Macro F1, precision and recall, seed-averaged, descriptive.

    python newmodel_analysis.py

Writes results_audit\\newmodel_*.csv.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
import sensitivity_stats as S
from strict_eval import subject_folds

D = os.path.join(R.RES, "kaggle_newmodel", "results_audit")
SEEDS = (0, 1, 2)
ALPHAS = (0, 25, 50, 75, 100)
UW = {"c0": "mccnngru", "c2": "mccnngru_fft", "c3": "mccnngru_vc"}
SIMPLE = ["c0", "c3", "c2"]                 # C0 < (C1) < C3 < C2, plain before rule
CONDS = ["D", "F", "H-gait-k1", "H-gait-k5"]
SG = {"mldsta": "mldsta", "mccnngru": "c0", "amccnn": "amc", "c2": "c2", "c3": "c3"}
SG_CONDS = ["S-5", "S-5-k1"]
NAMES = {"c0": "C0", "c0r": "C1", "c2": "C2", "c2r": "C2+rule", "c3": "C3", "c3r": "C3+rule"}
METRICS = ["f1", "precision", "recall"]


def rd(name):
    d = pd.read_csv(os.path.join(D, name))
    d = d[d.condition != "_done"].copy()
    for c in ["acc"] + METRICS:
        if c in d:
            d[c] = d[c] * 100
    return d


def uw_folds(ds, subjects):
    return {s: i for i, f in enumerate(subject_folds(sorted(subjects), 5)) for s in f}


# ---------------------------------------------------------------- loading
def load_uw():
    test, prf, val = [], [], []
    for c, base in UW.items():
        for s in SEEDS:
            stem = "nm_uw_%s_s%d" % (c, s)
            t, p, v = rd(stem + ".csv"), rd(stem + "_prf.csv"), rd(stem + "_val.csv")
            for d in (t, p):
                d["alpha"] = d.model.str.extract(r"_aa(\d{3})$")[0].astype(int)
            ex = v.model.str.extract(r"_aa(\d{3})@(\d+)$").astype(int)
            v["alpha"], v["key"] = ex[0], ex[1]
            test.append(t.assign(cand=c, seed=s)); prf.append(p.assign(cand=c, seed=s)); val.append(v.assign(cand=c, seed=s))
    return [pd.concat(x, ignore_index=True) for x in (test, prf, val)]


def val_f(val):
    """Validation F per dataset, candidate, seed, fold key and alpha: mean over validation subjects."""
    v = val[val.condition == "VAL-F"]
    return v.groupby(["dataset", "cand", "seed", "key", "alpha", "subject"]).acc.last().groupby(
        ["dataset", "cand", "seed", "key", "alpha"]).mean()


def select(vf):
    """Per dataset the best (candidate, alpha) by validation F averaged over folds, then seeds; and the combined design."""
    tab = vf.groupby(["dataset", "cand", "seed", "alpha"]).mean().groupby(["dataset", "cand", "alpha"]).mean()
    order = [(c, a) for c in SIMPLE for a in ALPHAS]          # simpler first; smaller alpha first
    picks = {}
    for ds in ("UCI HAR", "WISDM"):
        sc = {k: tab[(ds,) + k] for k in order}
        best = max(sc.values())
        picks[ds] = next(k for k in order if np.isclose(sc[k], best))
    design = lambda k: (k[0], k[1] > 0)
    if design(picks["UCI HAR"]) == design(picks["WISDM"]):
        chosen = design(picks["UCI HAR"])
    else:
        def score(dz):
            al = [a for a in ALPHAS if (a > 0) == dz[1]]
            return np.mean([max(tab[(ds, dz[0], a)] for a in al) for ds in ("UCI HAR", "WISDM")])
        cands = [design(picks["UCI HAR"]), design(picks["WISDM"])]
        rank = lambda dz: (SIMPLE.index(dz[0]), dz[1])
        s = {dz: score(dz) for dz in cands}
        top = max(s.values())
        chosen = min((dz for dz in cands if np.isclose(s[dz], top)), key=rank)
    return tab, picks, chosen


def ruled(test, vf, metric_rows=None):
    """Seed x fold choice of alpha on validation F (ties to the smaller), as in Part B; rows of the chosen alpha."""
    src = test if metric_rows is None else metric_rows
    out, picks = [], []
    for (ds, c, s), g in src.groupby(["dataset", "cand", "seed"]):
        fold_of = uw_folds(ds, g.subject.unique())
        for f in sorted(set(fold_of.values())):
            subs = [x for x, k in fold_of.items() if k == f]
            key = min(subs)
            sc = {a: vf.get((ds, c, s, key, a), np.nan) for a in ALPHAS}
            if all(np.isnan(list(sc.values()))):
                raise SystemExit("no validation rows for %s %s seed %d fold key %d" % (ds, c, s, key))
            best = np.nanmax(list(sc.values()))
            a = min(x for x in ALPHAS if np.isclose(sc[x], best))
            picks.append(dict(dataset=ds, cand=c, seed=s, fold=f + 1, alpha=a / 100))
            out.append(g[g.subject.isin(subs) & (g.alpha == a)])
    return pd.concat(out, ignore_index=True).assign(cand=lambda x: x.cand + "r"), pd.DataFrame(picks)


# ---------------------------------------------------------------- statistics
def compare(w, base, other, fold_of, tag):
    """other minus base on seed-averaged subject means; firm rule, mixed model, Bayesian test, bootstrap."""
    p = w[[base, other]].dropna()
    d = p[other] - p[base]
    g = pd.DataFrame(dict(d=d.values, fold=[fold_of[s] for s in d.index]))
    fd = g.groupby("fold").d.mean()
    mu, lo, hi, pm, ok = S.mixed(g)
    pb, pe, pw = S.bayes(g)
    blo, bhi = S.boot(g)
    return dict(tag, n=len(d), base_mean=p[base].mean(), mean=p[other].mean(), diff=d.mean(), ahead=int((fd > 0).sum()),
                behind=int((fd < 0).sum()), fold_diffs=" ".join("%+.1f" % v for v in fd), p=R.pratt(d.values),
                mixed_p=pm, mixed_ok=ok, p_better=pb, p_equiv=pe, p_worse=pw, boot_lo=blo, boot_hi=bhi)


def finish(r, family, nfold):
    r["holm"] = np.nan
    r["mixed_holm"] = np.nan
    for _, idx in r.groupby(family).groups.items():
        r.loc[idx, "holm"] = R.holm(r.loc[idx, "p"]).values
        r.loc[idx, "mixed_holm"] = R.holm(r.loc[idx, "mixed_p"].fillna(1.0)).values
    need = 4 if nfold == 5 else 8
    r["firm"] = np.where((r.holm < 0.05) & (r["diff"] > 0) & (r.ahead >= need), "ahead",
                         np.where((r.holm < 0.05) & (r["diff"] < 0) & (r.behind >= need), "behind", ""))
    r["bayes"] = np.select([r.p_better > S.DECIDE, r.p_equiv > S.DECIDE, r.p_worse > S.DECIDE],
                           ["better", "equivalent", "worse"], "undecided")
    return r


# ---------------------------------------------------------------- parts
def reproduction(test):
    rows = []
    sg_bench = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    sg_bench = sg_bench[sg_bench.condition.isin(SG_CONDS)].assign(acc=lambda x: x.acc * 100)
    for meth, bench in (("mldsta", "mldsta_separate"), ("c0", "mccnngru"), ("amc", "amccnn_full")):
        new = rd("nm_sg_%s_s0.csv" % meth)
        for c in SG_CONDS:
            j = pd.concat([new[new.condition == c].set_index("subject").acc,
                           sg_bench[(sg_bench.model == bench) & (sg_bench.condition == c)].set_index("subject").acc],
                          axis=1, keys=["new", "old"]).dropna()
            rows.append(dict(check="SGRD-390 " + bench, cond=c, n=len(j), mean_new=j.new.mean(), mean_old=j.old.mean(),
                             mean_diff=(j.new - j.old).mean(), max_abs=(j.new - j.old).abs().max(),
                             identical=int(np.isclose(j.new, j.old).sum())))
    c0 = test[(test.cand == "c0") & (test.seed == 0) & (test.alpha == 0)]
    pb = R.load("actaware_all.csv")
    pb = pb[pb.model == "mccnngru_aa000"]
    core = R.load_core()
    core = core[core.model == "mccnngru"]
    for name, ref in (("Part B mccnngru_aa000", pb), ("main table mccnngru", core)):
        for ds in ("UCI HAR", "WISDM"):
            for c in CONDS:
                a = c0[(c0.dataset == ds) & (c0.condition == c)].set_index("subject").acc
                b = ref[(ref.dataset == ds) & (ref.condition == c)].set_index("subject").acc
                j = pd.concat([a, b], axis=1, keys=["new", "old"]).dropna()
                if len(j):
                    rows.append(dict(check="%s %s" % (ds, name), cond=c, n=len(j), mean_new=j.new.mean(),
                                     mean_old=j.old.mean(), mean_diff=(j.new - j.old).mean(),
                                     max_abs=(j.new - j.old).abs().max(), identical=int(np.isclose(j.new, j.old).sum())))
    return pd.DataFrame(rows)


def candidates(test, prf, vf):
    plain = test[test.alpha == 0].copy()
    rule, rpicks = ruled(test[test.cand.isin(UW)], vf)
    allv = pd.concat([plain, rule], ignore_index=True)
    pplain = prf[prf.alpha == 0].copy()
    prule, _ = ruled(prf, vf, prf)
    allp = pd.concat([pplain, prule], ignore_index=True)
    means, comps, prfm = [], [], []
    for ds in ("UCI HAR", "WISDM"):
        for c in CONDS:
            d = allv[(allv.dataset == ds) & (allv.condition == c)]
            per_seed = d.groupby(["cand", "seed"]).acc.mean().unstack()
            w = d.groupby(["subject", "cand"]).acc.mean().unstack()           # seed-averaged subject means
            fold_of = uw_folds(ds, w.index)
            for v in NAMES:
                m, h, n = R.ci(w[v])
                means.append(dict(dataset=ds, cond=c, variant=NAMES[v], n=n, mean=m, ci95=h,
                                  seed0=per_seed.loc[v, 0], seed1=per_seed.loc[v, 1], seed2=per_seed.loc[v, 2],
                                  seed_sd=per_seed.loc[v].std(ddof=1)))
            for v in ("c0r", "c2", "c2r", "c3", "c3r"):
                comps.append(compare(w, "c0", v, fold_of, dict(dataset=ds, cond=c, variant=NAMES[v])))
            dp = allp[(allp.dataset == ds) & (allp.condition == c)]
            for v in NAMES:
                x = dp[dp.cand == v].groupby("subject")[METRICS].mean().mean()
                prfm.append(dict(dataset=ds, cond=c, variant=NAMES[v], **x.to_dict()))
    return pd.DataFrame(means), finish(pd.DataFrame(comps), "dataset", 5), pd.DataFrame(prfm), rpicks


def seed_test():
    bench = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    fold_of = bench.groupby("subject").fold.first().to_dict()
    rows, prf = [], []
    for meth, short in SG.items():
        for s in SEEDS:
            d = rd("nm_sg_%s_s%d.csv" % (short, s))
            p = rd("nm_sg_%s_s%d_prf.csv" % (short, s))
            rows.append(d.assign(meth=meth, seed=s)[["subject", "condition", "acc", "meth", "seed"]])
            prf.append(p.assign(meth=meth, seed=s))
    a = pd.concat(rows, ignore_index=True)
    missing = set(a.subject) - set(fold_of)
    if missing:
        raise SystemExit("%d SGRD-390 subjects without a fold" % len(missing))
    a["fold"] = a.subject.map(fold_of)
    prf = pd.concat(prf, ignore_index=True)
    desc, comps, pairs, prfm = [], [], [], []
    for c in SG_CONDS:
        d = a[a.condition == c]
        fm = d.groupby(["meth", "seed", "fold"]).acc.mean()
        for meth in SG:
            per_seed = d[d.meth == meth].groupby("seed").acc.mean()
            f = fm[meth].unstack("seed")
            desc.append(dict(cond=c, method=meth, seed0=per_seed[0], seed1=per_seed[1], seed2=per_seed[2],
                             mean=per_seed.mean(), seed_sd=per_seed.std(ddof=1),
                             fold_seed_sd_mean=f.std(axis=1, ddof=1).mean(), fold_seed_sd_max=f.std(axis=1, ddof=1).max()))
            x = prf[(prf.meth == meth) & (prf.condition == c)].groupby("subject")[METRICS].mean().mean()
            prfm.append(dict(cond=c, method=meth, **x.to_dict()))
        w = d.groupby(["subject", "meth"]).acc.mean().unstack()
        for b in ("mccnngru", "amccnn"):
            comps.append(compare(w, b, "mldsta", fold_of, dict(cond=c, base=b, other="mldsta")))
            for f in sorted(d.fold.unique()):
                ahead = sum(fm[("mldsta", i, f)] > fm[(b, j, f)] for i in SEEDS for j in SEEDS)
                pairs.append(dict(cond=c, base=b, fold=f, ahead_of_9=int(ahead)))
        for v in ("c2", "c3"):
            p = w[["mccnngru", v]].dropna()
            dd = (p[v] - p["mccnngru"])
            fd = dd.groupby([fold_of[s] for s in dd.index]).mean()
            comps.append(dict(cond=c, base="mccnngru", other=v, n=len(dd), base_mean=p["mccnngru"].mean(),
                              mean=p[v].mean(), diff=dd.mean(), ahead=int((fd > 0).sum()), behind=int((fd < 0).sum()),
                              fold_diffs=" ".join("%+.1f" % v_ for v_ in fd), descriptive=True))
    comps = pd.DataFrame(comps)
    tested = comps[comps.other == "mldsta"].copy().assign(family=1)
    tested = finish(tested, "family", 5).drop(columns="family")
    comps = pd.concat([tested, comps[comps.other != "mldsta"]], ignore_index=True)
    return pd.DataFrame(desc), comps, pd.DataFrame(pairs), pd.DataFrame(prfm)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    fmt = lambda v: "%.3g" % v
    test, prf, val = load_uw()
    vf = val_f(val)
    rep = reproduction(test)
    print("== 1. reproduction: seed-0 reruns minus benchmark rows (accuracy, points)")
    print(rep.to_string(index=False, float_format=lambda v: "%.2f" % v))

    tab, picks, chosen = select(vf)
    print("\n== 2. selection: validation F (%), mean over folds then seeds")
    print(tab.unstack("alpha").round(2).to_string())
    print("per-dataset picks (candidate, alpha x 100):", picks)
    print("CHOSEN DESIGN: %s%s" % (chosen[0].upper(), " + activity-aware rule" if chosen[1] else " (plain scoring)"))

    means, comps, prfm, rpicks = candidates(test, prf, vf)
    print("\n== 3. test subjects, seed-averaged (accuracy %)")
    print(means.to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\nalpha chosen per fold by the rule (seed x fold):")
    print(rpicks.pivot_table(index=["dataset", "cand", "seed"], columns="fold", values="alpha").to_string())
    print("\ncandidate minus C0, Holm over 20 per dataset")
    print(comps[["dataset", "cond", "variant", "n", "base_mean", "mean", "diff", "ahead", "behind", "fold_diffs", "p",
                 "holm", "firm", "mixed_holm", "p_better", "p_equiv", "p_worse", "bayes", "boot_lo", "boot_hi"]]
          .to_string(index=False, float_format=fmt))
    print("\nmacro F1, precision, recall (%), seed-averaged")
    print(prfm.to_string(index=False, float_format=lambda v: "%.2f" % v))

    desc, sc, pairs, sprf = seed_test()
    print("\n== 4. SGRD-390 seed test (accuracy %)")
    print(desc.to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\ncomparisons on seed-averaged subject means (ML-DSTA tested, Holm over 4; C2/C3 descriptive)")
    print(sc.to_string(index=False, float_format=fmt))
    print("\nseed pairings (of 9) in which ML-DSTA's fold mean is ahead")
    print(pairs.pivot_table(index=["cond", "base"], columns="fold", values="ahead_of_9").to_string())
    print("\nmacro F1, precision, recall (%), seed-averaged")
    print(sprf.to_string(index=False, float_format=lambda v: "%.2f" % v))

    out = lambda n: os.path.join(R.RES, n)
    rep.to_csv(out("newmodel_reproduction.csv"), index=False)
    tab.unstack("alpha").to_csv(out("newmodel_selection.csv"))
    means.to_csv(out("newmodel_uw_means.csv"), index=False)
    comps.to_csv(out("newmodel_uw_comparisons.csv"), index=False)
    prfm.to_csv(out("newmodel_uw_prf.csv"), index=False)
    rpicks.to_csv(out("newmodel_uw_alpha.csv"), index=False)
    desc.to_csv(out("newmodel_sgrd_seeds.csv"), index=False)
    sc.to_csv(out("newmodel_sgrd_comparisons.csv"), index=False)
    pairs.to_csv(out("newmodel_sgrd_pairings.csv"), index=False)
    sprf.to_csv(out("newmodel_sgrd_prf.csv"), index=False)
    print("\nwrote results_audit\\newmodel_*.csv")


if __name__ == "__main__":
    main()
