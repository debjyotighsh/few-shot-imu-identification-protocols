"""K3 analysis (evaluation_protocol.md, "Review points 13-17 of 2026-12-23"), written before the scores were read.
Steps 1-4 of the 2026-12-15 head design, for the cosine and the tuned ridge head against ridge 0.5."""
import glob, io, os, sys
from contextlib import redirect_stdout
import numpy as np, pandas as pd
from scipy import stats
import head_analysis as H, reply_tables as R
sys.argv = ["x", "none"]
RES = os.path.join(R.RES, "head_local"); HEADS = ["ridge", "cos", "tuned"]
fs = [os.path.join(RES, "scores_%s_%d.csv" % (p, f)) for p in ("sg", "uw") for f in range(1, 6)]
K = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); K["fold"] -= 1
assert K.acc.notna().all() and (K.episodes == 100).all() and not K.duplicated(["dataset", "subject", "model", "head", "condition"]).any()
print("0. rows", len(K)); print(K[(K["head"] == "ridge") & (K.model == "mccnngru")].groupby(["dataset", "condition"]).size().to_string())


def sg_reported():
    import rev_analysis as RA
    with redirect_stdout(io.StringIO()):
        a, done = RA.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev_kaggle_results")); a = RA.add_folds(a, done)
    k = a[a.run.str.startswith("rv_sg1_")].copy(); k["model"] = k.model.replace({"mldsta": H.US})
    rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    new = pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)
    return new[new.condition.isin(H.SG_COND)].assign(acc=lambda x: x.acc * 100, fold=lambda x: x.fold - 1)[["dataset", "condition", "model", "subject", "fold", "acc"]]


SG = sg_reported(); L = pd.concat([pd.read_csv(f.replace("scores_", "lambda_")) for f in fs], ignore_index=True)
print("\nTuned lambda (median over folds; values per fold in lambda files)")
print(L.pivot_table(index=["dataset", "task"], columns="model", values="lam", aggfunc=lambda x: "/".join("%g" % v for v in x)).T.to_string())
print("choices at the edge of the grid: %d of %d (low %d, high %d)" % (L.edge.sum(), len(L), (L.lam < 1e-3).sum(), (L.lam > 400).sum()))
out = []
for split, env, mp in (("halves", "0", {"B": "B", "H-har-k1": "H-har-k1", "F": "F", "H-gait-k1": "H-gait-k1", "C": "C"}),
                       ("matched", "1", {"B": "B", "H-har-k1": "H-har-k1", "F-strat": "F", "H-gait-k1-strat": "H-gait-k1", "C": "C"})):
    os.environ["MATCHED_SPLIT"] = env; rep = H.reported(); rep = pd.concat([rep[rep.dataset != "SGRD-390"], SG], ignore_index=True)
    k = K[K.dataset.eq("SGRD-390") | K.condition.isin(mp)].copy(); u = k.dataset != "SGRD-390"; k.loc[u, "condition"] = k[u].condition.map(mp)
    hd = {h: k[k["head"] == h][["dataset", "condition", "model", "subject", "fold", "acc"]] for h in HEADS}
    print("\n######## split:", split)
    j = hd["ridge"].merge(rep, on=["dataset", "condition", "model", "subject"], suffixes=("", "_r")); j["x"] = j.acc - j.acc_r
    for ds, g in j.groupby("dataset"):
        print("check %-9s matched %d of %d, fold equal %s, differ > 0.006: %d, largest %.3f, largest cell-mean difference %.3f" % (
            ds, len(g), (hd["ridge"].dataset == ds).sum(), (g.fold == g.fold_r).all(), (g.x.abs() > .006).sum(), g.x.abs().max(), g.groupby(["condition", "model"]).x.mean().abs().max()))
    M = {h: H.means(H.combined(rep, hd[h])) for h in HEADS}; est = {h: H.established(H.combined(rep, hd[h])) for h in HEADS}
    est["reported"] = H.established(rep)
    for h in ("cos", "tuned"):
        d = (M[h] - M["ridge"]).unstack("model")[H.BASE]
        print("\n1. %s minus ridge 0.5" % h); print(d.rename(columns=H.NAMES).round(1).to_string())
        for ds in d.index.levels[0]:
            v = d.loc[ds].values.ravel(); print("   %-9s median %+.1f, range %+.1f to %+.1f, higher %d of %d" % (ds, np.median(v), v.min(), v.max(), (v > 0).sum(), len(v)))
        print("2. rankings against ridge 0.5")
        for (ds, c) in d.index:
            a, b = M["ridge"].loc[(ds, c)], M[h].loc[(ds, c)]; t = lambda x: ", ".join("%s %.1f" % (H.NAMES[i], x[i]) for i in x.nlargest(3).index)
            print("   %-9s %-9s rho8 %+.2f rho12 %+.2f | %s | %s%s" % (ds, c, stats.spearmanr(a[H.BASE], b[H.BASE])[0], stats.spearmanr(a, b[a.index])[0],
                  t(a), t(b), "" if set(a.nlargest(3).index) == set(b.nlargest(3).index) else "  TOP3 CHANGED"))
        e0, e1 = est["ridge"], est[h]; q = (e0.established != e1.established) | (e0.corrected != e1.corrected)
        print("3. changes"); print(pd.DataFrame(dict(ds=e0.dataset, c=e0.condition, b=e0.baseline.map(H.NAMES), d0=e0["diff"], d1=e1["diff"], est0=e0.established, cor0=e0.corrected,
              est1=e1.established, cor1=e1.corrected))[q].round(2).to_string(index=False))
        s = np.sign(e0["diff"]) != np.sign(e1["diff"]); print("   sign of mean difference changes in %d of %d" % (s.sum(), len(s)))
    print("3. counts criterion/corrected"); print(pd.DataFrame({h: e.groupby("dataset").apply(lambda g: "%d/%d" % (g.established.sum(), g.corrected.sum())) for h, e in est.items()}).to_string())
    print("4. protocol cost")
    for ds in ("UCI HAR", "WISDM"):
        for h in HEADS:
            c = M[h].loc[(ds, "C")] - M[h].loc[(ds, "F")]; b = c[H.BASE]
            print("   %-8s %-6s C-F eight %.1f-%.1f (median %.1f), twelve %.1f-%.1f; F eight %.1f-%.1f" % (ds, h, b.min(), b.max(), b.median(), c.min(), c.max(), M[h].loc[(ds, "F")][H.BASE].min(), M[h].loc[(ds, "F")][H.BASE].max()))
    if split == "halves":
        for h in HEADS:
            a, b = M[h].loc[("SGRD-390", "S-conv")], M[h].loc[("SGRD-390", "S-5")]; print("   SGRD-390 %-6s S-conv %.1f-%.1f, S-5 %.1f-%.1f" % (h, a.min(), a.max(), b.min(), b.max()))
        for h in HEADS:      # 2 x 2, time halves
            x = K[(K["head"] == h) & K.condition.isin(list("CDEF"))].groupby(["dataset", "model", "fold", "condition"]).acc.mean().unstack()
            i = (x.C - x.D) - (x.E - x.F); n = (i < 0).groupby(["dataset", "model"]).sum(); m = K[(K["head"] == h)].groupby(["dataset", "model", "condition"]).acc.mean().unstack()
            sh = ((m.C - m.E) + (m.D - m.F)) / 2 / (m.C - m.F)
            for ds in ("UCI HAR", "WISDM"):
                print("   2x2 %-8s %-6s interaction negative in every fold %d of 8, in 4+ %d; share median %.0f%%" % (ds, h, (n[ds] == 5).sum(), (n[ds] >= 4).sum(), 100 * sh[ds].median()))
    for h, e in est.items():
        out.append(e.assign(split=split, head=h))
    for h in HEADS:
        M[h].rename("acc").reset_index().assign(split=split, head=h).to_csv(os.path.join(RES, "means_%s_%s.csv" % (split, h)), index=False)
pd.concat(out).to_csv(os.path.join(RES, "comparisons.csv"), index=False)
