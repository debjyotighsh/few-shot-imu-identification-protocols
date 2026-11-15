"""Comparisons among the three most accurate methods of each primary condition, all three pairs (evaluation_protocol.md,
"Comparisons among the leading methods, not only against ML-DSTA"). Run once.

  SGRD-390  S-5, S-5-k1, S-50 from the benchmark runs (sgrd_all.csv), Holm over 9; and S-5, S-5-k1 on seed-averaged
            subject means from the seed test (kaggle_newmodel), Holm over 6.
  UCI HAR, WISDM  B, F, H-har-k1, H-gait-k1 from the main table's rows, Holm over 12 per dataset.

Each pair is reported as the more accurate method minus the less accurate one. Tests as in newmodel_analysis.compare:
Wilcoxon-Pratt (firm: Holm p < 0.05 and at least four of five folds), mixed model, Bayesian correlated t-test, bootstrap.

    python top3_pairs.py

Writes results_audit\\top3_pairs.csv.
"""
import itertools
import os

import pandas as pd

import reply_tables as R
import sgrd_analysis as SG
from newmodel_analysis import compare, finish
from strict_eval import subject_folds

NAMES = {"mldsta_separate": "ML-DSTA", "mldsta": "ML-DSTA", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet",
         "hdl": "Hybrid DL", "hdl_full": "Hybrid DL", "blstm": "Bi-LSTM", "amccnn": "AMC-CNN", "amccnn_full": "AMC-CNN",
         "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM", "idnet": "IDNet", "idnet_full": "IDNet",
         "smodnn": "SMO-DNN", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching": "Matching Net.",
         "matching_full": "Matching Net."}
NM = os.path.join(R.RES, "kaggle_newmodel", "results_audit")


def pairs(w, fold_of, tag):
    """All pairs of the three columns of w with the highest means; positive differences favour the first."""
    top = w.mean().sort_values(ascending=False).index[:3]
    out = []
    for a, b in itertools.combinations(top, 2):
        hi, lo = (a, b) if w[a].mean() >= w[b].mean() else (b, a)
        r = compare(w, lo, hi, fold_of, dict(tag, better=NAMES[hi], worse=NAMES[lo]))
        out.append(r)
    return out, [NAMES[t] for t in top]


def sgrd_single():
    m = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    fold_of = m.groupby("subject").fold.first().to_dict()
    rows, tops = [], {}
    for c in ("S-5", "S-5-k1", "S-50"):
        w = m[m.condition == c].pivot_table(index="subject", columns="model", values="acc") * 100
        w = w[[x for x in SG.METHODS if x in w]]      # the twelve reported methods only
        r, tops[c] = pairs(w, fold_of, dict(family="SGRD-390, single runs", dataset="SGRD-390", cond=c))
        rows += r
    return rows, tops, fold_of


def sgrd_seeds(fold_of):
    rows, tops = [], {}
    parts = []
    for meth, short in (("mldsta", "mldsta"), ("mccnngru", "c0"), ("amccnn_full", "amc")):
        for s in (0, 1, 2):
            d = pd.read_csv(os.path.join(NM, "nm_sg_%s_s%d.csv" % (short, s)))
            d = d[d.condition != "_done"]
            parts.append(d.assign(meth=meth, acc=d.acc * 100)[["subject", "condition", "meth", "acc"]])
    a = pd.concat(parts, ignore_index=True)
    for c in ("S-5", "S-5-k1"):
        w = a[a.condition == c].groupby(["subject", "meth"]).acc.mean().unstack()
        r, tops[c] = pairs(w, fold_of, dict(family="SGRD-390, three seeds", dataset="SGRD-390", cond=c))
        rows += r
    return rows, tops


def uw():
    core = R.load_core()
    rows, tops = [], {}
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        subjects = sorted(int(s) for s in d[d.condition == "F"].subject.unique())
        fold_of = {s: i for i, f in enumerate(subject_folds(subjects, 5)) for s in f}
        for c in R.PRIMARY:
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            w = w[[m for m in R.METHODS if m in w]]      # the twelve reported methods only
            r, tops[(ds, c)] = pairs(w, fold_of, dict(family=ds, dataset=ds, cond=c))
            rows += r
    return rows, tops


def main():
    s1, t1, fold_of = sgrd_single()
    s2, t2 = sgrd_seeds(fold_of)
    u, t3 = uw()
    r = finish(pd.DataFrame(s1 + s2 + u), "family", 5)
    r.to_csv(os.path.join(R.RES, "top3_pairs.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print("top three per condition:")
    for t in (t1, t2, t3):
        for k, v in t.items():
            print("  %-28s %s" % (k, ", ".join(v)))
    cols = ["family", "cond", "better", "worse", "n", "diff", "ahead", "behind", "p", "holm", "firm", "mixed_p",
            "mixed_holm", "p_better", "p_equiv", "p_worse", "bayes", "boot_lo", "boot_hi"]
    print(r[cols].to_string(index=False, float_format=lambda v: "%.3g" % v))
    print("wrote results_audit\\top3_pairs.csv")


if __name__ == "__main__":
    main()
