"""Table 5 of the short version (tab:decomp): where the fall in identification accuracy comes from, with 95%
hierarchical bootstrap intervals and fold consistency (evaluation_protocol.md, "Uncertainty of the decomposition").

Per method and dataset (UCI HAR, WISDM; the main table's rows, reply_tables.load_core): per-subject C - D (overlap),
D - F (distractors) and C - F (total); intervals by resampling folds, then subjects within each fold (10,000
resamples, seed 0, as sensitivity_stats.boot); the share D - F over C - F from the same resamples; folds whose mean
difference is positive, and folds in which the distractors account for more than half of the fall.

    python decomp_table.py --out "paper\\table_decomp.tex"

Also writes results_audit\\decomp_intervals.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

import reply_tables as R
from strict_eval import subject_folds

N_BOOT, SEED = 10000, 0
SHOW = {"mldsta_separate": "ML-DSTA", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet": "IDNet", "smodnn": "SMO-DNN", "protonet": "ProtoNet", "matching": "Matching Net."}


def boot(cells, fold):
    """Resampled means of each column of cells (subjects x cells), folds then subjects, as sensitivity_stats.boot."""
    rng = np.random.default_rng(SEED)
    folds = [cells[fold == f] for f in sorted(np.unique(fold))]
    k = len(folds)
    pick = rng.integers(0, k, size=(N_BOOT, k))
    tot, cnt = np.zeros((N_BOOT, cells.shape[1])), np.zeros(N_BOOT)
    for slot in range(k):
        for f, x in enumerate(folds):
            rows = np.where(pick[:, slot] == f)[0]
            if len(rows):
                idx = rng.integers(0, len(x), size=(len(rows), len(x)))
                tot[rows] += x[idx].sum(axis=1)
                cnt[rows] += len(x)
    return tot / cnt[:, None]


def analyse(core):
    out = []
    for ds in ("UCI HAR", "WISDM"):
        d = core[(core.dataset == ds) & core.condition.isin(["C", "D", "F"])]
        for m in SHOW:
            w = d[d.model == m].pivot_table(index="subject", columns="condition", values="acc").dropna()
            fold_of = {s: i for i, f in enumerate(subject_folds(sorted(w.index), 5)) for s in f}
            fold = np.array([fold_of[s] for s in w.index])
            diff = np.column_stack([w.C - w.D, w.D - w.F, w.C - w.F])
            b = boot(diff, fold)
            share_b = b[:, 1] / b[:, 2]
            fm = pd.DataFrame(diff, columns=["o", "d", "t"]).groupby(fold).mean()
            ci = lambda v: np.percentile(v, [2.5, 97.5])
            mean = diff.mean(axis=0)
            out.append(dict(dataset=ds, method=SHOW[m], n=len(w), n_folds=len(fm),
                            overlap=mean[0], overlap_lo=ci(b[:, 0])[0], overlap_hi=ci(b[:, 0])[1],
                            overlap_folds=int((fm.o > 0).sum()),
                            distract=mean[1], distract_lo=ci(b[:, 1])[0], distract_hi=ci(b[:, 1])[1],
                            distract_folds=int((fm.d > 0).sum()),
                            total=mean[2], total_lo=ci(b[:, 2])[0], total_hi=ci(b[:, 2])[1],
                            total_folds=int((fm.t > 0).sum()),
                            share=mean[1] / mean[2], share_lo=ci(share_b)[0], share_hi=ci(share_b)[1],
                            share_folds=int((fm.d / fm.t > 0.5).sum())))
    return pd.DataFrame(out)


def tex(r):
    iv = lambda m, lo, hi: "%.1f [%.1f, %.1f]" % (m, lo, hi)
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Where the fall in identification accuracy comes from, in points, mean over test subjects with "
             r"a 95\% hierarchical bootstrap interval (folds, then subjects; with five folds these intervals are likely "
             r"too narrow). Overlap: the conventional random split against non-overlapping sampling, both with "
             r"familiar distractors (C $-$ D). Distractors: familiar against unseen distractors, both without overlap "
             r"(D $-$ F). Total: C $-$ F. Share: the part of the total fall due to the distractors; in bold when above "
             r"one half. Folds: the number of the five folds in which the difference is positive, or, for the share, "
             r"in which it is above one half. Conditions as in Table \ref{tab:protocol_rev}.}",
             r"\label{tab:decomp}",
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
             r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
             r"Dataset & Method & Overlap & Folds & Distractors & Folds & Total & Folds & Share & Folds \\",
             r"\midrule"]
    for ds, g in r.groupby("dataset", sort=False):
        for i, (_, x) in enumerate(g.iterrows()):
            share = r"%.0f\%% [%.0f, %.0f]" % (100 * x.share, 100 * x.share_lo, 100 * x.share_hi)
            if x.share > 0.5:
                share = r"\textbf{%s}" % share
            lead = (r"\multirow{%d}{*}{%s}" % (len(g), ds)) if i == 0 else ""
            lines.append(" & ".join([lead, x.method, iv(x.overlap, x.overlap_lo, x.overlap_hi), "%d/%d" % (x.overlap_folds, x.n_folds),
                                     iv(x.distract, x.distract_lo, x.distract_hi), "%d/%d" % (x.distract_folds, x.n_folds),
                                     iv(x.total, x.total_lo, x.total_hi), "%d/%d" % (x.total_folds, x.n_folds),
                                     share, "%d/%d" % (x.share_folds, x.n_folds)]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = analyse(R.load_core())
    r.to_csv(os.path.join(R.RES, "decomp_intervals.csv"), index=False)
    pd.set_option("display.width", 250)
    print(r.round(2).to_string(index=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("% Generated by decomp_table.py. Do not edit by hand.\n" + tex(r) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
