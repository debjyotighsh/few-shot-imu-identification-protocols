"""Extras for K2 (evaluation_protocol.md, 2026-12-23): 66 pairs on SGRD-390 at other rho and under the other heads."""
import io, itertools, os, sys
from contextlib import redirect_stdout
import pandas as pd
sys.argv = ["x", "sgrd"]
with redirect_stdout(io.StringIO()):
    import rev_checks_1223 as C
d = C.d[C.d.condition.isin(["S-5", "S-5-k1", "S-50"])].assign(fold=lambda x: x.fold - 1)
K = pd.concat([pd.read_csv("results_audit/head_local/scores_sg_%d.csv" % f) for f in range(1, 6)]); K["fold"] -= 1
for h in ("ridge", "cos", "tuned"):
    k = K[(K["head"] == h) & K.condition.isin(["S-5", "S-5-k1", "S-50"])]
    a = pd.concat([d[~d.model.isin(k.model.unique())], k])[["condition", "model", "subject", "fold", "acc"]]
    for c, g in a.groupby("condition"):
        w = g.pivot_table(index="subject", columns="model", values="acc"); f = g.groupby("subject").fold.first(); it = []
        for x, y in itertools.combinations(sorted(w.columns), 2):
            hi, lo = (x, y) if w[x].mean() >= w[y].mean() else (y, x)
            it.append((hi, lo, pd.DataFrame(dict(d=(w[hi] - w[lo]).values, fold=f[w.index].values))))
        hm = C.DS.holm([C.S.mixed(q)[3] for *_, q in it]); out = []
        for r in ((0.2, 0.4, 0.6) if h == "ridge" else (0.2,)):
            hc = C.DS.holm([C.DS.corrected_t(q, r) for *_, q in it])
            ok = [(hi, lo) for (hi, lo, q), m, z in zip(it, hm, hc) if m < .05 and z < .05 and C.DS.bayes(q, r)[1] <= C.DS.DECIDE]
            out.append("rho %.1f: %d" % (r, len(ok)))
            if r == 0.2:
                L = ("mldsta_separate", "mccnngru", "amccnn_full"); o2 = [(C.NAME[p], C.NAME[q]) for p, q in ok if p in L and q in L]
                n = [sum(p == m for p, _ in ok) for m in L]
        crit = sum(m < .05 and C.DS.bayes(q, .2)[1] <= C.DS.DECIDE for (*_, q), m in zip(it, hm))
        print(h, c, "criterion", crit, out, "among leaders", o2, "wins MDST/MC/AMC", n)
