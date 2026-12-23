"""Dependence sensitivity of the established results (evaluation_protocol.md, "Dependence sensitivity of the
established results", fixed 2026-12-13 before any code or output). Run once.

Per-subject differences and folds come from the builders of the reported analyses (sensitivity_stats.real_pairs,
top3_pairs, newmodel_analysis.seed_test), whose test functions are replaced by a recorder; nothing is retrained or
re-scored. Families and Holm corrections are those reported. For every comparison:
  1. reproduction   mixed model (REML, t with k - 1 df), Holm; established = Holm p < 0.05 and the Bayesian test
                    (rho = 1/5) does not decide practical equivalence
  2. corrected t    t on the fold means with variance (1/k + rho/(1 - rho)) s^2, rho = 1/5, k - 1 df, Holm
  3. rho            Bayesian correlated t-test with rho = 0, 1/5, 1/3, 1/2
  4. leave one fold out   mixed model on the remaining folds (k - 2 df), Holm recomputed on the reduced data

    python dependence_sensitivity.py

Writes results_audit\\dependence_sensitivity.csv and results_audit\\dependence_sensitivity_out.txt.
"""
import io
import os
import sys
from contextlib import redirect_stdout

os.environ["MATCHED_SPLIT"] = "1"          # UCI HAR and WISDM on the activity-matched split, as reported

import numpy as np
import pandas as pd
from scipy import stats

import newmodel_analysis as N
import reply_tables as R
import sensitivity_stats as S
import top3_pairs as T

ROPE, DECIDE, RHO = S.ROPE, S.DECIDE, 0.2
RHOS = [0.0, 0.2, 1 / 3, 0.5]
EXPECTED = {"UCI HAR primary": 0, "WISDM primary": 1, "SGRD-390 primary": 24, "UCI HAR leading pairs": 0,
            "WISDM leading pairs": 0, "SGRD-390 leading pairs, single runs": 4,
            "SGRD-390 leading pairs, three seeds": 4, "SGRD-390 seed test": 4}

REC = []


def recorder(w, base, other, fold_of, tag):
    """Stands in for newmodel_analysis.compare: records other minus base per subject, with folds."""
    p = w[[base, other]].dropna()
    d = p[other] - p[base]
    g = pd.DataFrame(dict(d=d.values, fold=[fold_of[s] for s in d.index]))
    REC.append((dict(tag), g))
    fd = g.groupby("fold").d.mean()
    return dict(tag, n=len(d), base_mean=p[base].mean(), mean=p[other].mean(), diff=d.mean(),
                ahead=int((fd > 0).sum()), behind=int((fd < 0).sum()), fold_diffs="", p=1.0, mixed_p=1.0,
                mixed_ok=True, p_better=0.0, p_equiv=0.0, p_worse=0.0, boot_lo=0.0, boot_hi=0.0)


def bayes(g, rho):
    x = g.groupby("fold").d.mean().values
    n, m, s2 = len(x), x.mean(), x.var(ddof=1)
    scale = np.sqrt((1 / n + rho / (1 - rho)) * s2)
    if scale == 0:
        return float(m > ROPE), float(abs(m) <= ROPE), float(m < -ROPE)
    post = stats.t(df=n - 1, loc=m, scale=scale)
    return 1 - post.cdf(ROPE), post.cdf(ROPE) - post.cdf(-ROPE), post.cdf(-ROPE)


def decision(pb, pe, pw):
    return "better" if pb > DECIDE else "equivalent" if pe > DECIDE else "worse" if pw > DECIDE else "undecided"


def corrected_t(g, rho=RHO):
    x = g.groupby("fold").d.mean().values
    k, m, s2 = len(x), x.mean(), x.var(ddof=1)
    se = np.sqrt((1 / k + rho / (1 - rho)) * s2)
    return 1.0 if se == 0 else 2 * stats.t.sf(abs(m / se), k - 1)


def collect():
    """(family, label, per-subject differences with folds) for every comparison in scope."""
    out = []
    pairs, _ = S.real_pairs()
    for (ds, c, b), g in pairs.groupby(["dataset", "condition", "baseline"], sort=False):
        out.append(("%s primary" % ds, "%s %s: MDST-Net - %s" % (ds, c, b), g[["d", "fold"]].reset_index(drop=True)))
    T.compare = recorder
    N.compare = recorder
    with redirect_stdout(io.StringIO()):
        _, _, fold_of = T.sgrd_single()
        T.sgrd_seeds(fold_of)
        T.uw()
        N.seed_test()
    fam = {"SGRD-390, single runs": "SGRD-390 leading pairs, single runs",
           "SGRD-390, three seeds": "SGRD-390 leading pairs, three seeds",
           "UCI HAR": "UCI HAR leading pairs", "WISDM": "WISDM leading pairs"}
    for tag, g in REC:
        if "family" in tag:
            out.append((fam[tag["family"]], "%s %s: %s - %s" % (tag["dataset"], tag["cond"], tag["better"], tag["worse"]), g))
        elif tag.get("other") == "mldsta":
            out.append(("SGRD-390 seed test", "SGRD-390 %s: MDST-Net - %s (three seeds)" % (tag["cond"], tag["base"]), g))
    return out


def holm(p):
    return R.holm(pd.Series(p).fillna(1.0)).values


def main():
    comps = collect()
    rows = []
    for family in dict.fromkeys(f for f, _, _ in comps):
        items = [(lab, g) for f, lab, g in comps if f == family]
        mixed_p = [S.mixed(g)[3] for _, g in items]
        nb_p = [corrected_t(g) for _, g in items]
        hm, hn = holm(mixed_p), holm(nb_p)
        bay = {r: [bayes(g, r) for _, g in items] for r in RHOS}
        folds = sorted(set().union(*[set(g.fold) for _, g in items]))
        lofo = np.zeros(len(items), dtype=int)
        for f in folds:
            red = [g[g.fold != f] for _, g in items]
            h = holm([S.mixed(g)[3] for g in red])
            eq = [bayes(g, RHO)[1] for g in red]
            lofo += ((h < 0.05) & (np.array(eq) <= DECIDE)).astype(int)
        for i, (lab, g) in enumerate(items):
            pe02 = bay[0.2][i][1]
            r = dict(family=family, comparison=lab, diff=g.d.mean(), folds=g.fold.nunique(),
                     p_mixed=mixed_p[i], holm_mixed=hm[i], established=bool(hm[i] < 0.05 and pe02 <= DECIDE),
                     p_corrected=nb_p[i], holm_corrected=hn[i], established_corrected=bool(hn[i] < 0.05 and pe02 <= DECIDE),
                     lofo_established=int(lofo[i]), lofo_folds=len(folds))
            r["lofo_robust"] = bool(r["established"] and lofo[i] == len(folds))
            for rr in RHOS:
                pb, pe, pw = bay[rr][i]
                key = "rho%.2f" % rr
                r[key + "_decision"] = decision(pb, pe, pw)
                r[key + "_established"] = bool(hm[i] < 0.05 and pe <= DECIDE)
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(R.RES, "dependence_sensitivity.csv"), index=False)

    out = io.StringIO()
    print("Dependence sensitivity (evaluation_protocol.md, fixed 2026-12-13)\n", file=out)
    ok = True
    for family, g in d.groupby("family", sort=False):
        est = int(g.established.sum())
        exp = EXPECTED.get(family)
        ok &= est == exp
        print("%-38s n=%3d  established %2d (reported %s)  corrected t %2d  LOFO-robust %2d" % (
            family, len(g), est, exp, int(g.established_corrected.sum()), int(g.lofo_robust.sum())), file=out)
        for rr in RHOS:
            key = "rho%.2f" % rr
            c = g[key + "_decision"].value_counts()
            print("    rho %.2f: better %2d, worse %2d, equivalent %2d, undecided %3d; established %2d" % (
                rr, c.get("better", 0), c.get("worse", 0), c.get("equivalent", 0), c.get("undecided", 0),
                int(g[key + "_established"].sum())), file=out)
    print("\nreproduction of the reported established counts: %s" % ("OK" if ok else "MISMATCH"), file=out)
    lost = d[d.established & ~(d.established_corrected & d.lofo_robust)]
    print("\nestablished results that fail the corrected t-test or a leave-one-fold-out refit:", file=out)
    for _, r in lost.iterrows():
        print("  %-38s %-58s diff %+6.2f  Holm mixed %.3f  Holm corrected %.3f  LOFO %d of %d" % (
            r.family, r.comparison, r["diff"], r.holm_mixed, r.holm_corrected, r.lofo_established, r.lofo_folds), file=out)
    if lost.empty:
        print("  none", file=out)
    text = out.getvalue()
    open(os.path.join(R.RES, "dependence_sensitivity_out.txt"), "w", encoding="utf-8").write(text)
    print(text)
    if not ok:
        sys.exit("reproduction failed: stop and report")


if __name__ == "__main__":
    main()
