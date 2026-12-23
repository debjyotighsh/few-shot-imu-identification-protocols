"""K1 and K2 of evaluation_protocol.md, "Review points 13-17 of 2026-12-23". Saved scores only.
    python rev_checks_1223.py sgrd | uw 1 | uw 0      (1: activity-matched split, 0: time halves)"""
import io, itertools, os, sys
from contextlib import redirect_stdout
import numpy as np, pandas as pd
import dependence_sensitivity as DS, reply_tables as R, rev_analysis as RA, sensitivity_stats as S
H = RA.H
US = "mldsta_separate"
NAME = {US: "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL", "blstm": "Bi-LSTM",
        "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM", "idnet_full": "IDNet",
        "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}


def sgrd():
    with redirect_stdout(io.StringIO()):
        a, done = RA.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev_kaggle_results"))
        a = RA.add_folds(a, done)
    k = a[a.run.str.startswith("rv_sg1_")].copy()
    k["model"] = k.model.replace({"mldsta": US})
    rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    new = pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)
    assert len(new) == len(rep) and new.acc.notna().all()
    return new.assign(acc=new.acc * 100)


def allpairs(d, tag):
    rows = []
    for (ds, c), g in d.groupby(["dataset", "condition"]):
        w = g.pivot_table(index="subject", columns="model", values="acc"); f = g.groupby("subject").fold.first()
        assert w.shape[1] == 12, (ds, c, list(w.columns))
        it = []
        for x, y in itertools.combinations(sorted(w.columns), 2):
            p = w[[x, y]].dropna(); hi, lo = (x, y) if p[x].mean() >= p[y].mean() else (y, x)
            it.append((hi, lo, pd.DataFrame(dict(d=(p[hi] - p[lo]).values, fold=f[p.index].values))))
        hm = DS.holm([S.mixed(q)[3] for _, _, q in it]); hc = DS.holm([DS.corrected_t(q) for _, _, q in it])
        for i, (hi, lo, q) in enumerate(it):
            e = DS.bayes(q, DS.RHO)[1] <= DS.DECIDE; fm = q.groupby("fold").d.mean()
            rows.append(dict(dataset=ds, condition=c, better=NAME[hi], worse=NAME[lo], diff=q.d.mean(), min_fold=fm.min(),
                             ahead=int((fm > 0).sum()), holm=hm[i], holm_corr=hc[i], criterion=bool(hm[i] < .05 and e),
                             corrected=bool(hc[i] < .05 and e), both=bool(hm[i] < .05 and hc[i] < .05 and e)))
    r = pd.DataFrame(rows); r.to_csv(os.path.join(R.RES, "rev_allpairs_corr_%s.csv" % tag), index=False)
    print("== K2", tag); print(r.groupby(["dataset", "condition"])[["criterion", "corrected", "both"]].sum().to_string())
    for (ds, c), g in r[r.both].groupby(["dataset", "condition"]):
        b, w = g.better.value_counts(), g.worse.value_counts()
        print("  %s %s better/worse: " % (ds, c) + ", ".join("%s %d/%d" % (n, b.get(n, 0), w.get(n, 0)) for n in NAME.values()))
        print("     smallest corrected difference %.1f; smallest fold difference %.1f; all folds same sign %s" % (
            g["diff"].min(), g.min_fold.min(), bool((g.ahead == q_folds(ds)).all())))


def q_folds(ds):
    return 5


if sys.argv[1] == "sgrd":
    d = sgrd(); conv = set(d[d.condition == "S-conv"].subject); print("S-conv subjects", len(conv))
    n = d[d.condition == "S-conv"].groupby("model").subject.nunique(); assert (n == len(conv)).all()
    t = {}
    for c in ("S-5", "S-5-k1", "S-20", "S-50"):
        g = d[d.condition == c]
        t[c + " 390"] = g.groupby("model").acc.mean(); t[c + " 351"] = g[g.subject.isin(conv)].groupby("model").acc.mean()
    t["S-conv"] = d[d.condition == "S-conv"].groupby("model").acc.mean()
    t = pd.DataFrame(t).rename(index=NAME); t.to_csv(os.path.join(R.RES, "rev_sgrd351_means.csv"))
    print("== K1"); print(t.round(2).sort_values("S-5 390", ascending=False).to_string())
    for c in ("S-5", "S-5-k1", "S-20", "S-50"):
        ch = t[c + " 351"] - t[c + " 390"]; print(c, "change %.2f to %.2f" % (ch.min(), ch.max()),
            "range390 %.2f" % np.ptp(t[c + " 390"]), "range351 %.2f" % np.ptp(t[c + " 351"]),
            "same order", list(t[c + " 390"].sort_values().index) == list(t[c + " 351"].sort_values().index))
    print("S-conv %.2f to %.2f, range %.2f" % (t["S-conv"].min(), t["S-conv"].max(), np.ptp(t["S-conv"])))
    rows = []
    for m, g in d[d.subject.isin(conv)].groupby("model"):
        w = g.pivot_table(index=["subject", "fold"], columns="condition", values="acc"); q = (w["S-conv"] - w["S-5"]).reset_index(name="d")
        fm = q.groupby("fold").d.mean(); rows.append(dict(model=NAME[m], cost=q.d.mean(), **{"F%d" % i: v for i, v in fm.items()}))
    c = pd.DataFrame(rows); c.to_csv(os.path.join(R.RES, "rev_sgrd351_cost.csv"), index=False)
    print("S-conv minus S-5, same 351"); print(c.round(2).to_string(index=False))
    print("subjects without S-conv per fold", d[(d.condition == "S-5") & ~d.subject.isin(conv)].groupby("fold").subject.nunique().to_dict())
    allpairs(d[d.condition.isin(["S-5", "S-5-k1", "S-50"])], "sgrd")
else:
    os.environ["MATCHED_SPLIT"] = sys.argv[2]      # the imports above set it to 1
    rep = H.reported(); rep = rep[(rep.dataset != "SGRD-390") & rep.condition.isin(R.PRIMARY)]
    allpairs(rep, "uw_" + ("matched" if os.environ.get("MATCHED_SPLIT") == "1" else "halves"))
