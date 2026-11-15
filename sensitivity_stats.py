"""Sensitivity analyses of the primary comparisons (evaluation_protocol.md, "Sensitivity analyses of the primary
comparisons", fixed before any of them was computed). The primary rule (Wilcoxon-Pratt, Holm, 4 of 5 folds) is
unchanged; these are secondary and reported whatever they show.

For each comparison, d is the per-subject difference ML-DSTA minus the baseline, in points, positive favouring
ML-DSTA, with the subject's fold:
  1. mixed model   d_ij = mu + u_fold + e (MixedLM, REML); p and 95% interval from t with folds - 1 = 4 df;
                   Holm within each family (44, 44, 33)
  2. Bayesian      correlated t-test on the five fold means, rho = 1/5, ROPE +-1 point; P(better), P(equivalent),
                   P(worse), decided when one exceeds 0.95
  3. effect size   mean d with a hierarchical bootstrap 95% interval (folds, then subjects; 10,000, seed 0) and the
                   matched-pairs rank-biserial correlation

    python sensitivity_stats.py                  # the real per-subject results
    python sensitivity_stats.py --fake DIR       # made-up data with planted effects, writes nothing else

Writes results_audit\\sensitivity_stats.csv and, with --tex DIR, table_sens_<dataset>.tex in DIR.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import reply_tables as R
from strict_eval import subject_folds

HERE = os.path.dirname(os.path.abspath(__file__))
ROPE, RHO, N_BOOT, SEED, DECIDE = 1.0, 0.2, 10000, 0, 0.95
SGRD_PRIMARY = ["S-5", "S-5-k1", "S-50"]
SGRD_NAMES = {"mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL", "blstm": "Bi-LSTM",
              "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
              "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
COND_TEX = {"B": "B", "F": "F", "H-har-k1": r"H: HAR, $K{=}1$", "H-gait-k1": r"H: ID, $K{=}1$",
            "S-5": "S-5", "S-5-k1": r"S-5, $K{=}1$", "S-50": "S-50"}
if os.environ.get("MATCHED_SPLIT") == "1":      # activity-matched F and H-gait-k1 (reply_tables.matched)
    COND_TEX.update({"F": r"F$_\text{s}$", "H-gait-k1": r"H$_\text{s}$: ID, $K{=}1$"})


# ---------------------------------------------------------------- data: one row per (comparison, subject)
def real_pairs():
    """Per-subject differences and the primary rule's verdict for every primary comparison."""
    rows, verdict = [], []
    core = R.load_core()
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        for c in R.PRIMARY:
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            for m in R.METHODS[1:]:
                p = w[[R.US, m]].dropna()
                rows += [(ds, c, m, s, fold_of[s], v) for s, v in (p[R.US] - p[m]).items()]
        comp = R.comparisons(core, ds)
        for _, r in comp.iterrows():
            v = "ahead" if "dagger" in r["mark"] and "ddagger" not in r["mark"] else (
                "behind" if "ddagger" in r["mark"] else "")
            verdict.append((ds, r["cond"], r["base"], v, r["p"], r["holm"]))
    s = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    s = s[s.condition.isin(SGRD_PRIMARY)].assign(acc=lambda x: x.acc * 100)
    for c in SGRD_PRIMARY:
        w = s[s.condition == c].pivot_table(index="subject", columns="model", values="acc")
        fold_of = s[s.condition == c].groupby("subject").fold.first()
        for m in SGRD_NAMES:
            p = w[["mldsta_separate", m]].dropna()
            rows += [("SGRD-390", c, m, sub, int(fold_of[sub]) - 1, v)
                     for sub, v in (p["mldsta_separate"] - p[m]).items()]
    sc = pd.read_csv(os.path.join(R.RES, "sgrd_comparisons.csv"))
    for _, r in sc[sc.family == "primary"].iterrows():
        v = {"ML-DSTA ahead": "ahead", "baseline ahead": "behind"}.get(r["firm"], "") if isinstance(r["firm"], str) else ""
        verdict.append(("SGRD-390", r["condition"], r["baseline"], v, r["p"], r["holm"]))
    return (pd.DataFrame(rows, columns=["dataset", "condition", "baseline", "subject", "fold", "d"]),
            pd.DataFrame(verdict, columns=["dataset", "condition", "baseline", "primary", "p_wilcoxon", "holm_wilcoxon"]))


def fake_pairs(seed=1):
    """Made-up differences with planted effects: (true mean, between-fold sd, within sd) per comparison."""
    rng = np.random.default_rng(seed)
    plan = {"clear win": (5.0, 0.5, 4.0), "clear loss": (-5.0, 0.5, 4.0), "equivalent": (0.0, 0.1, 1.0),
            "fold-driven": (1.5, 4.0, 2.0), "null, noisy": (0.0, 1.0, 8.0)}
    rows = []
    for name, (mu, sf, se) in plan.items():
        for f in range(5):
            u = rng.normal(0, sf)
            for j in range(30):
                rows.append(("FAKE", "F", name, f * 100 + j, f, mu + u + rng.normal(0, se)))
    d = pd.DataFrame(rows, columns=["dataset", "condition", "baseline", "subject", "fold", "d"])
    v = []
    for name, g in d.groupby("baseline"):
        p = R.pratt(g.d.values)
        fd = g.groupby("fold").d.mean()
        firm = "ahead" if p < 0.05 and (fd > 0).sum() >= 4 and g.d.mean() > 0 else (
            "behind" if p < 0.05 and (fd < 0).sum() >= 4 and g.d.mean() < 0 else "")
        v.append(("FAKE", "F", name, firm, p, p))
    return d, pd.DataFrame(v, columns=["dataset", "condition", "baseline", "primary", "p_wilcoxon", "holm_wilcoxon"])


# ---------------------------------------------------------------- the three analyses
def mixed(g):
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("d ~ 1", g, groups=g["fold"]).fit(reml=True)
            mu, se, ok = fit.fe_params["Intercept"], fit.bse_fe["Intercept"], bool(fit.converged)
        except Exception:
            mu, se, ok = g.d.mean(), np.nan, False
    if not np.isfinite(se) or se <= 0:
        return mu, np.nan, np.nan, np.nan, False
    df = g.fold.nunique() - 1
    t = stats.t.ppf(0.975, df) * se
    return mu, mu - t, mu + t, 2 * stats.t.sf(abs(mu / se), df), ok


def bayes(g):
    x = g.groupby("fold").d.mean().values
    n, m, s2 = len(x), x.mean(), x.var(ddof=1)
    scale = np.sqrt((1 / n + RHO / (1 - RHO)) * s2)
    if scale == 0:
        return float(m > ROPE), float(abs(m) <= ROPE), float(m < -ROPE)
    post = stats.t(df=n - 1, loc=m, scale=scale)
    return 1 - post.cdf(ROPE), post.cdf(ROPE) - post.cdf(-ROPE), post.cdf(-ROPE)


def boot(g):
    rng = np.random.default_rng(SEED)
    folds = [g.d.values[g.fold.values == f] for f in sorted(g.fold.unique())]
    k = len(folds)
    pick = rng.integers(0, k, size=(N_BOOT, k))
    tot, cnt = np.zeros(N_BOOT), np.zeros(N_BOOT)
    for slot in range(k):
        for f, x in enumerate(folds):
            rows = np.where(pick[:, slot] == f)[0]
            if len(rows):
                tot[rows] += x[rng.integers(0, len(x), size=(len(rows), len(x)))].sum(axis=1)
                cnt[rows] += len(x)
    b = tot / cnt
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def analyse(pairs, verdict):
    out = []
    for (ds, c, b), g in pairs.groupby(["dataset", "condition", "baseline"], sort=False):
        mu, lo, hi, p, ok = mixed(g)
        pb, pe, pw = bayes(g)
        blo, bhi = boot(g)
        out.append(dict(dataset=ds, condition=c, baseline=b, n=len(g), mean=g.d.mean(), boot_lo=blo, boot_hi=bhi,
                        rank_biserial=rank_biserial(g.d), mixed_mu=mu, mixed_lo=lo, mixed_hi=hi, mixed_p=p,
                        mixed_converged=ok, p_better=pb, p_equiv=pe, p_worse=pw))
    r = pd.DataFrame(out).merge(verdict, on=["dataset", "condition", "baseline"], how="left")
    r["mixed_holm"] = np.nan
    for ds, idx in r.groupby("dataset").groups.items():
        r.loc[idx, "mixed_holm"] = R.holm(r.loc[idx, "mixed_p"].fillna(1.0)).values
    r["mixed"] = np.where(r.mixed_holm < 0.05, np.where(r.mixed_mu > 0, "ahead", "behind"), "")
    r["bayes"] = np.select([r.p_better > DECIDE, r.p_equiv > DECIDE, r.p_worse > DECIDE],
                           ["better", "equivalent", "worse"], "undecided")
    r["boot_excl0"] = np.where(r.boot_lo > 0, "ahead", np.where(r.boot_hi < 0, "behind", ""))
    r["primary"] = r.primary.fillna("")
    return r


def report(r):
    for ds, g in r.groupby("dataset", sort=False):
        print("\n%s: %d comparisons" % (ds, len(g)))
        print("  primary firm      ahead %2d  behind %2d" % ((g.primary == "ahead").sum(), (g.primary == "behind").sum()))
        print("  mixed, Holm<0.05  ahead %2d  behind %2d  (not converged: %d)" % (
            (g.mixed == "ahead").sum(), (g.mixed == "behind").sum(), (~g.mixed_converged).sum()))
        print("  bootstrap CI      ahead %2d  behind %2d" % ((g.boot_excl0 == "ahead").sum(), (g.boot_excl0 == "behind").sum()))
        print("  Bayesian          better %2d  equivalent %2d  worse %2d  undecided %2d" % tuple(
            (g.bayes == k).sum() for k in ("better", "equivalent", "worse", "undecided")))
        dis = g[(g.primary != g.mixed) | ((g.primary == "ahead") & (g.bayes != "better"))
                | ((g.primary == "behind") & (g.bayes != "worse"))]
        for _, x in dis.iterrows():
            print("    differs: %-10s %-14s primary=%-6s mixed=%-6s bayes=%-10s mean %+.2f [%+.2f, %+.2f]" % (
                x.condition, x.baseline, x.primary or "-", x.mixed or "-", x.bayes, x["mean"], x.boot_lo, x.boot_hi))


def tex(r, ds, path, names):
    g = r[r.dataset == ds]
    mark = {"ahead": r"$^{\dagger}$", "behind": r"$^{\ddagger}$", "": ""}
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Sensitivity analyses of the %d primary comparisons on %s. $\Delta$: mean per-subject "
             r"difference, ML-DSTA minus the baseline, in points, with a 95\%% hierarchical bootstrap interval "
             r"(folds, then subjects); $r_{rb}$: matched-pairs rank-biserial correlation. Mixed: Holm-corrected "
             r"$p$ of the random-intercept model with fold as the group ($t$ with 4 degrees of freedom). Bayesian: "
             r"correlated $t$-test on the five fold means, posterior probabilities that ML-DSTA is better, "
             r"practically equivalent ($\pm$1 point) or worse. Inferential basis of Table \ref{%s}: established "
             r"when Mixed $p < 0.05$ and $P$(equiv.) $\le 0.95$; practically equivalent when $P$(equiv.) $> 0.95$. "
             r"Wilcoxon (descriptive only, as subjects of a fold share a model and queries): Holm-corrected "
             r"Wilcoxon-Pratt test with at least four of the five folds in the same direction; "
             r"$^{\dagger}$/$^{\ddagger}$: ML-DSTA/the baseline consistently ahead.}"
             % (len(g), ds, "tab:sgrd" if ds == "SGRD-390" else "tab:main_rev"),
             r"\label{tab:sens_%s}" % ds.lower().replace(" ", "").replace("-", ""),
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
             r"\begin{tabular}{@{}llrcrrcccc@{}}", r"\toprule",
             r"Condition & Baseline & $\Delta$ & 95\% CI & $r_{rb}$ & Mixed $p$ & $P$(better) & $P$(equiv.) & $P$(worse) & Wilcoxon \\",
             r"\midrule"]
    last = None
    for _, x in g.iterrows():
        c = COND_TEX[x.condition] if x.condition != last else ""
        if x.condition != last and last is not None:
            lines.append(r"\midrule")
        last = x.condition
        p = "%.3f" % x.mixed_holm if x.mixed_holm >= 0.001 else "$<$0.001"
        lines.append("%s & %s & %+.1f & [%+.1f, %+.1f] & %+.2f & %s & %.2f & %.2f & %.2f & %s \\\\" % (
            c, names[x.baseline], x["mean"], x.boot_lo, x.boot_hi, x.rank_biserial, p,
            x.p_better, x.p_equiv, x.p_worse, mark[x.primary]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    open(path, "w", encoding="utf-8").write("% Generated by sensitivity_stats.py. "
                                           "Do not edit by hand.\n" + "\n".join(lines) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", default="", help="test on made-up data, writing only into this folder")
    ap.add_argument("--tex", default="", help="folder for table_sens_<dataset>.tex")
    args = ap.parse_args()
    pairs, verdict = fake_pairs() if args.fake else real_pairs()
    r = analyse(pairs, verdict)
    out = os.path.join(args.fake, "sensitivity_fake.csv") if args.fake else os.path.join(R.RES, "sensitivity_stats.csv")
    r.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    if args.fake:
        print(r[["baseline", "mean", "boot_lo", "boot_hi", "mixed_lo", "mixed_hi", "mixed_p", "p_better", "p_equiv",
                 "p_worse", "primary", "mixed", "bayes"]].to_string(index=False, float_format=lambda v: "%.3f" % v))
        return
    report(r)
    if args.tex:
        names = dict(SGRD_NAMES, **{k: v.split(" \\cite")[0] for k, v in R.NAMES.items()})
        for ds in ("UCI HAR", "WISDM", "SGRD-390"):
            tex(r, ds, os.path.join(args.tex, "table_sens_%s.tex" % ds.lower().replace(" ", "").replace("-", "")), names)


if __name__ == "__main__":
    main()
