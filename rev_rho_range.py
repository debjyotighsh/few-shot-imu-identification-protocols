"""Correlation range and fold-level differences for every comparison family used for claims
(evaluation_protocol.md, "Correlation range and fold-level differences", fixed 2026-12-20 before any code or
output). Run once. No retraining or re-scoring.

Families and per-subject differences come from dependence_sensitivity.collect(); SGRD-390 primary and single-run
leading pairs are rebuilt with the Kaggle fold 1, as reported (same loading as rev_sgrd_supp.py).
For rho = 0, 0.2, 0.4, 0.6, 0.8:
  Bayesian correlated t-test decision (ROPE +-1 point, posterior 0.95);
  overlap-corrected fold-level t-test, variance (1/k + rho/(1 - rho)) s^2, k - 1 df, Holm within the family;
  established at rho: corrected Holm p < 0.05 and the Bayesian test at rho does not decide equivalence.
The reported rule (mixed model, Holm, Bayesian rho = 0.2) is reproduced first.

    python rev_rho_range.py
Writes results_audit\\rev_rho_range.csv and results_audit\\rev_rho_range_out.txt.
"""
import io
import itertools
import os
import sys
from contextlib import redirect_stdout

import dependence_sensitivity as DS      # sets MATCHED_SPLIT=1, as reported
import numpy as np
import pandas as pd
import reply_tables as R
import rev_analysis as RA
import sensitivity_stats as S

RHOS = [0.0, 0.2, 0.4, 0.6, 0.8]
NAME = {"mldsta_separate": "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
EXPECT = {"UCI HAR primary": (0, 0), "WISDM primary": (1, 0), "SGRD-390 primary": (25, 12)}


def sgrd_kaggle():
    """SGRD-390 primary and single-run leading pairs with the Kaggle fold 1 (as rev_sgrd_supp.py)."""
    with redirect_stdout(io.StringIO()):
        a, done = RA.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev_kaggle_results"))
        a = RA.add_folds(a, done)
    k = a[a.run.str.startswith("rv_sg1_")].copy()
    k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
    rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    new = pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)
    assert len(new) == len(rep) and new.acc.notna().all(), (len(new), len(rep))
    out = []
    for c in ("S-5", "S-5-k1", "S-50"):
        w = new[new.condition == c].pivot_table(index="subject", columns="model", values="acc") * 100
        fo = new[new.condition == c].groupby("subject").fold.first()
        for b in [m for m in NAME if m != "mldsta_separate"]:
            p = w[["mldsta_separate", b]].dropna()
            out.append(("SGRD-390 primary", "SGRD-390 %s: MDST-Net - %s" % (c, NAME[b]),
                        pd.DataFrame(dict(d=(p["mldsta_separate"] - p[b]).values, fold=fo[p.index].values))))
        top = w[[m for m in NAME if m in w]].mean().sort_values(ascending=False).index[:3]
        for x, y in itertools.combinations(top, 2):
            hi, lo = (x, y) if w[x].mean() >= w[y].mean() else (y, x)
            p = w[[hi, lo]].dropna()
            out.append(("SGRD-390 leading pairs, single runs", "SGRD-390 %s: %s - %s" % (c, NAME[hi], NAME[lo]),
                        pd.DataFrame(dict(d=(p[hi] - p[lo]).values, fold=fo[p.index].values))))
    return out


def main():
    comps = [x for x in DS.collect() if x[0] not in ("SGRD-390 primary", "SGRD-390 leading pairs, single runs")]
    comps += sgrd_kaggle()
    for _, lab, g in comps:
        assert g.d.notna().all() and len(g), lab
    rows = []
    for family in dict.fromkeys(f for f, _, _ in comps):
        items = [(lab, g) for f, lab, g in comps if f == family]
        hm = DS.holm([S.mixed(g)[3] for _, g in items])
        bay = {r: [DS.bayes(g, r) for _, g in items] for r in RHOS}
        hc = {r: DS.holm([DS.corrected_t(g, r) for _, g in items]) for r in RHOS}
        for i, (lab, g) in enumerate(items):
            fd = g.groupby("fold").d.mean().sort_index().values
            r = dict(family=family, comparison=lab, diff=g.d.mean(), n=len(g), folds=len(fd),
                     folds_positive=int((fd > 0).sum()), holm_mixed=hm[i],
                     established=bool(hm[i] < 0.05 and bay[0.2][i][1] <= DS.DECIDE))
            for rr in RHOS:
                pb, pe, pw = bay[rr][i]
                key = "rho%.1f" % rr
                r[key + "_decision"] = DS.decision(pb, pe, pw)
                r[key + "_holm_corrected"] = hc[rr][i]
                r[key + "_established"] = bool(hc[rr][i] < 0.05 and pe <= DS.DECIDE)
            for j, v in enumerate(fd):
                r["fold%d" % (j + 1)] = v
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(R.RES, "rev_rho_range.csv"), index=False)

    out = io.StringIO()
    print("Correlation range (evaluation_protocol.md, fixed 2026-12-20)\n", file=out)
    ok = True
    for family, g in d.groupby("family", sort=False):
        est, corr = int(g.established.sum()), int(g["rho0.2_established"].sum())
        if family in EXPECT:
            ok &= (est, corr) == EXPECT[family]
        print("%-38s n=%3d  reported rule %2d  corrected at rho 0.2: %2d  (paper %s)" % (
            family, len(g), est, corr, EXPECT.get(family, "-")), file=out)
        for rr in RHOS:
            key = "rho%.1f" % rr
            c = g[key + "_decision"].value_counts()
            print("    rho %.1f: Bayesian better %2d, worse %2d, equivalent %2d, undecided %3d; corrected test "
                  "established %2d" % (rr, c.get("better", 0), c.get("worse", 0), c.get("equivalent", 0),
                                       c.get("undecided", 0), int(g[key + "_established"].sum())), file=out)
    print("\nreproduction: %s" % ("OK" if ok else "MISMATCH"), file=out)
    print("\nclaimed differences (established under the reported rule): corrected test at rho 0 / 0.2 / 0.4 / 0.6 / "
          "0.8, Bayesian decision at the same, fold differences", file=out)
    for _, r in d[d.established].iterrows():
        surv = " ".join("Y" if r["rho%.1f_established" % rr] else "." for rr in RHOS)
        dec = " ".join(r["rho%.1f_decision" % rr][:3] for rr in RHOS)
        fds = " ".join("%+6.1f" % r["fold%d" % (j + 1)] for j in range(int(r.folds)))
        print("  %-36s %-52s %+6.2f  [%s]  [%s]  %s" % (r.family, r.comparison, r["diff"], surv, dec, fds), file=out)
    text = out.getvalue()
    open(os.path.join(R.RES, "rev_rho_range_out.txt"), "w", encoding="utf-8").write(text)
    print(text)
    if not ok:
        sys.exit("reproduction failed: stop and report")


if __name__ == "__main__":
    main()
