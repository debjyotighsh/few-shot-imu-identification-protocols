"""SGRD-390 rows of Supplementary Tables sens_sgrd390, depsens and depfolds with the Kaggle fold 1.
Uses the functions of sensitivity_stats, dependence_sensitivity and sgrd_analysis; writes only into argv[1]."""
import io, itertools, os, sys
from contextlib import redirect_stdout
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
import rev_analysis as RA, reply_tables as R, sensitivity_stats as S, dependence_sensitivity as DS
import sgrd_analysis as SG

OUT = sys.argv[1]
NAME = {"mldsta_separate": "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
BASES = [k for k in NAME if k != "mldsta_separate"]
CT = {"S-5": "S-5", "S-5-k1": "S-5, $K{=}1$", "S-50": "S-50"}
with redirect_stdout(io.StringIO()):
    a, done = RA.load(os.path.join(ROOT, "rev_kaggle_results")); a = RA.add_folds(a, done)
k = a[a.run.str.startswith("rv_sg1_")].copy(); k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
new = pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)
assert len(new) == len(rep) and new.acc.notna().all(), (len(new), len(rep))

# Wilcoxon (descriptive) as in sgrd_analysis
cp = SG.comparisons(new)
cp = cp[cp.family == "primary"].set_index(["condition", "baseline"])

# per-subject differences, MDST-Net minus each baseline
fam = {}
for c in ("S-5", "S-5-k1", "S-50"):
    w = new[new.condition == c].pivot_table(index="subject", columns="model", values="acc") * 100
    fo = new[new.condition == c].groupby("subject").fold.first() - 1
    for b in BASES:
        p = w[["mldsta_separate", b]].dropna()
        fam[(c, b)] = pd.DataFrame(dict(d=(p["mldsta_separate"] - p[b]).values, fold=fo[p.index].values))
    top = w[[m for m in NAME if m in w]].mean().sort_values(ascending=False).index[:3]
    for x, y in itertools.combinations(top, 2):
        hi, lo = (x, y) if w[x].mean() >= w[y].mean() else (y, x)
        p = w[[hi, lo]].dropna()
        fam[("pair", c, hi, lo)] = pd.DataFrame(dict(d=(p[hi] - p[lo]).values, fold=fo[p.index].values))
prim = [key for key in fam if key[0] != "pair"]
pairs = [key for key in fam if key[0] == "pair"]


def family_stats(keys):
    mixed = [S.mixed(fam[x]) for x in keys]
    hm = DS.holm([m[3] for m in mixed]); hn = DS.holm([DS.corrected_t(fam[x]) for x in keys])
    eq = [DS.bayes(fam[x], DS.RHO) for x in keys]
    lofo = np.zeros(len(keys), dtype=int)
    for f in range(5):
        red = [fam[x][fam[x].fold != f] for x in keys]
        h = DS.holm([S.mixed(g)[3] for g in red])
        e = [DS.bayes(g, DS.RHO)[1] for g in red]
        lofo += ((h < 0.05) & (np.array(e) <= DS.DECIDE)).astype(int)
    rows = []
    for i, x in enumerate(keys):
        est = bool(hm[i] < 0.05 and eq[i][1] <= DS.DECIDE)
        rows.append(dict(key=x, mixed=mixed[i], holm=hm[i], holm_corr=hn[i], bayes=eq[i], est=est,
                         corr=bool(hn[i] < 0.05 and eq[i][1] <= DS.DECIDE), lofo=int(lofo[i]),
                         robust=bool(est and lofo[i] == 5)))
    return rows


P = family_stats(prim)
Q = family_stats(pairs)
print("primary: established %d, corrected %d, LOFO-robust %d" % (
    sum(r["est"] for r in P), sum(r["corr"] for r in P), sum(r["robust"] for r in P)))
print("pairs single runs: established %d, corrected %d, LOFO-robust %d" % (
    sum(r["est"] for r in Q), sum(r["corr"] for r in Q), sum(r["robust"] for r in Q)))

# S13 rows (format of the supplement: with fold range)
lines, last = [], None
for r in P:
    c, b = r["key"]; g = fam[(c, b)]
    blo, bhi = S.boot(g); fm = g.groupby("fold").d.mean()
    pb, pe, pw = S.bayes(g)
    if last is not None and c != last:
        lines.append("\\midrule")
    hp = "%.3f" % r["holm"] if r["holm"] >= 0.001 else "$<$0.001"
    v = cp.loc[(c, b), "firm"]
    mk = "$^{\\dagger}$" if v == "ML-DSTA ahead" else "$^{\\ddagger}$" if v == "baseline ahead" else ""
    lines.append("%s & %s & %+.1f & [%+.1f, %+.1f] & [%+.1f, %+.1f] & %+.2f & %s & %.2f & %.2f & %.2f & %s \\\\" % (
        CT[c] if c != last else "", NAME[b], g.d.mean(), blo, bhi, fm.min(), fm.max(), S.rank_biserial(g.d), hp,
        pb, pe, pw, mk))
    last = c
open(os.path.join(OUT, "sens_sgrd_rows.tex"), "w", encoding="utf-8", newline="\n").write(
    "\n".join(lines).replace("+0.0]", "0.0]").replace("[-0.0", "[0.0").replace("[+0.0", "[0.0") + "\n")

# S18 SGRD rows
dl = []
for r in P:
    if r["est"]:
        c, b = r["key"]; fm = fam[(c, b)].groupby("fold").d.mean()
        dl.append("SGRD-390 & %s & MDST-Net $-$ %s & %+.1f & %s & %s & %d/5 \\\\" % (
            CT[c], NAME[b], fam[(c, b)].d.mean(), " & ".join("%+.1f" % v for v in fm.values),
            "yes" if r["corr"] else "no", r["lofo"]))
for r in Q:
    if r["est"]:
        _, c, hi, lo = r["key"]; fm = fam[r["key"]].groupby("fold").d.mean()
        dl.append("SGRD-390, pairs (single runs) & %s & %s $-$ %s & %+.1f & %s & %s & %d/5 \\\\" % (
            CT[c], NAME[hi], NAME[lo], fam[r["key"]].d.mean(), " & ".join("%+.1f" % v for v in fm.values),
            "yes" if r["corr"] else "no", r["lofo"]))
open(os.path.join(OUT, "depfolds_sgrd_rows.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(dl) + "\n")
for r in Q:
    print("pair", r["key"][1:], "diff %+.2f holm %.3f corr %.3f est %s corr %s lofo %d" % (
        fam[r["key"]].d.mean(), r["holm"], r["holm_corr"], r["est"], r["corr"], r["lofo"]))
lost = [r for r in P if r["est"] and not r["robust"]]
print("primary established not LOFO-robust:", [(r["key"], r["lofo"]) for r in lost])
