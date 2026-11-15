"""Full 2 x 2 decomposition of the protocol effect, as fixed in evaluation_protocol.md ("Full 2 x 2 decomposition of the
protocol effect: condition E" and "Uncertainty of the decomposition"). Run once.

Cells, all four re-scored in the same run from the saved fold models (results_audit\\kaggle_e2x2_out):
  C familiar distractors, random split    D familiar, non-overlapping
  E unseen distractors,   random split    F unseen,   non-overlapping
Per method and dataset (UCI HAR, WISDM: 12 methods, 5 folds; WISDM-2019: C0, C2, C3, AMC-CNN seed-averaged and
ML-DSTA seed 0, 10 folds):
  overlap effect C - D (familiar) and E - F (unseen); distractor effect C - E (with overlap) and D - F (without);
  interaction (C - D) - (E - F); total C - F; distractor share (D - F)/T (overlap removed first, as reported),
  (C - E)/T (distractors first) and the order-independent (Shapley) share ((C - E) + (D - F)) / 2T.
95% hierarchical bootstrap intervals (folds, then subjects; 10,000 resamples, seed 0) for every difference and share;
folds with a positive difference, with each share above one half, and with a positive interaction.
Also: the re-scored C, D, F against the reported rows (reproduction check).

    python e2x2_analysis.py

Writes results_audit\\e2x2_decomp.csv and e2x2_reproduction.csv.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
from decomp_table import boot
from strict_eval import subject_folds

E2 = os.path.join(R.RES, "kaggle_e2x2_out", "results_audit")
CF = os.path.join(R.RES, "kaggle_confirm_out", "results_audit")
UW = {"mldsta": "mldsta_separate", "mccnngru": "mccnngru", "wisnet": "wisnet", "hdl_full": "hdl", "blstm": "blstm",
      "amccnn_full": "amccnn", "cnnlstm": "cnnlstm", "deepconvlstm": "deepconvlstm", "idnet_full": "idnet",
      "smodnn_full": "smodnn", "protonet": "protonet", "matching_full": "matching"}
SHOW = {"mldsta_separate": "ML-DSTA", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet": "IDNet", "smodnn": "SMO-DNN", "protonet": "ProtoNet", "matching": "Matching Net."}
W19 = {"mldsta": "ML-DSTA (seed 0)", "mccnngru": "MC-CNN-GRU", "amccnn_full": "AMC-CNN", "mccnngru_fft": "C2",
       "mccnngru_vc": "C3"}
CELLS = ["C", "D", "E", "F"]


def rd(path):
    d = pd.read_csv(path)
    d = d.drop_duplicates(["dataset", "subject", "model", "condition"], keep="last")
    return d[d.condition.isin(CELLS)].assign(acc=lambda x: x.acc * 100)


def load():
    rows = []
    for run, rep in UW.items():
        d = rd(os.path.join(E2, "e2_uw_%s.csv" % run))
        rows.append(d.assign(method=SHOW[rep], seed=0))
    d = rd(os.path.join(E2, "e2_w19_mldsta.csv"))
    rows.append(d.assign(method=W19["mldsta"], seed=0))
    for m in ("mccnngru", "amccnn_full", "mccnngru_fft", "mccnngru_vc"):
        for s in (0, 1, 2):
            d = rd(os.path.join(E2, "e2_w19_%s_s%d.csv" % (m, s)))
            rows.append(d.assign(method=W19[m], seed=s))
    a = pd.concat(rows, ignore_index=True)
    return a.groupby(["dataset", "method", "subject", "condition"]).acc.mean().unstack("condition").reset_index()


def reproduction(a):
    out = []
    core = R.load_core()
    for rep, name in SHOW.items():
        for ds in ("UCI HAR", "WISDM"):
            for c in ("C", "D", "F"):
                r = core[(core.dataset == ds) & (core.model == rep) & (core.condition == c)].set_index("subject").acc
                n = a[(a.dataset == ds) & (a.method == name)].set_index("subject")[c]
                j = pd.concat([n, r], axis=1, keys=["new", "rep"]).dropna()
                out.append(dict(dataset=ds, method=name, cond=c, n=len(j), identical=int(np.isclose(j.new, j.rep).sum()),
                                mean_diff=(j.new - j.rep).mean(), max_abs=(j.new - j.rep).abs().max()))
    std = []
    for m in ("mccnngru", "amccnn_full", "mccnngru_fft", "mccnngru_vc"):
        short = {"mccnngru": "c0", "amccnn_full": "amc", "mccnngru_fft": "c2", "mccnngru_vc": "c3"}[m]
        for s in (0, 1, 2):
            d = pd.read_csv(os.path.join(CF, "cf_std_%s_s%d.csv" % (short, s)))
            std.append(d[d.condition.isin(["C", "D", "F"])].assign(method=W19[m], acc=lambda x: x.acc * 100))
    d = pd.read_csv(os.path.join(CF, "cf_mldsta_s0.csv"))
    std.append(d[d.condition.isin(["C", "D", "F"])].assign(method=W19["mldsta"], acc=lambda x: x.acc * 100))
    std = pd.concat(std).groupby(["method", "subject", "condition"]).acc.mean().unstack("condition")
    for name in W19.values():
        for c in ("C", "D", "F"):
            r = std.loc[name][c]
            n = a[(a.dataset == "WISDM-2019") & (a.method == name)].set_index("subject")[c]
            j = pd.concat([n, r], axis=1, keys=["new", "rep"]).dropna()
            out.append(dict(dataset="WISDM-2019", method=name, cond=c, n=len(j),
                            identical=int(np.isclose(j.new, j.rep).sum()), mean_diff=(j.new - j.rep).mean(),
                            max_abs=(j.new - j.rep).abs().max()))
    return pd.DataFrame(out)


def decompose(a):
    out = []
    ci = lambda v: np.percentile(v, [2.5, 97.5])
    for (ds, m), g in a.groupby(["dataset", "method"], sort=False):
        g = g.dropna(subset=CELLS)
        n_folds = 10 if ds == "WISDM-2019" else 5
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(g.subject), n_folds)) for s in f}
        fold = np.array([fold_of[s] for s in g.subject])
        C, D, E, F = (g[c].values for c in CELLS)
        diffs = np.column_stack([C - D, E - F, C - E, D - F, C - F, (C - D) - (E - F)])
        b = boot(diffs, fold)
        fm = pd.DataFrame(diffs, columns=["od", "ou", "dw", "dn", "t", "i"]).groupby(fold).mean()
        mean = diffs.mean(axis=0)
        sh = {"share_order": (b[:, 3] / b[:, 4], mean[3] / mean[4], fm.dn / fm.t),
              "share_rev": (b[:, 2] / b[:, 4], mean[2] / mean[4], fm.dw / fm.t),
              "share_sym": ((b[:, 2] + b[:, 3]) / (2 * b[:, 4]), (mean[2] + mean[3]) / (2 * mean[4]),
                            (fm.dw + fm.dn) / (2 * fm.t))}
        row = dict(dataset=ds, method=m, n=len(g), n_folds=len(fm), **{c: g[c].mean() for c in CELLS})
        for k, (name, col) in enumerate([("overlap_fam", "od"), ("overlap_unseen", "ou"), ("distract_overlap", "dw"),
                                         ("distract_nooverlap", "dn"), ("total", "t"), ("interaction", "i")]):
            lo, hi = ci(b[:, k])
            row.update({name: mean[k], name + "_lo": lo, name + "_hi": hi, name + "_folds": int((fm[col] > 0).sum())})
        for name, (bs, point, folds) in sh.items():
            lo, hi = ci(bs)
            row.update({name: point, name + "_lo": lo, name + "_hi": hi, name + "_folds": int((folds > 0.5).sum())})
        out.append(row)
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
    a = load()
    rep = reproduction(a)
    print("== reproduction: re-scored C, D, F minus the reported rows (points)")
    print(rep.groupby(["dataset", "cond"]).agg(n=("n", "sum"), identical=("identical", "sum"),
                                                 mean_abs_diff=("mean_diff", lambda v: v.abs().mean()),
                                                 max_abs=("max_abs", "max")).round(3).to_string())
    print("methods not reproduced exactly:", sorted(set(rep.loc[rep.identical < rep.n, "method"])))
    r = decompose(a)
    cols = ["dataset", "method", "C", "D", "E", "F", "overlap_fam", "overlap_unseen", "distract_overlap",
            "distract_nooverlap", "total", "interaction", "interaction_folds", "share_order", "share_rev", "share_sym",
            "share_sym_lo", "share_sym_hi", "share_sym_folds"]
    print("\n== 2 x 2 decomposition (points; shares as fractions)")
    print(r[cols].to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\n== summary over method-dataset pairs")
    for ds_set, label in ((["UCI HAR", "WISDM"], "UCI HAR + WISDM"), (["WISDM-2019"], "WISDM-2019")):
        s = r[r.dataset.isin(ds_set)]
        print("%s (%d pairs)" % (label, len(s)))
        for k in ("share_order", "share_rev", "share_sym"):
            print("  %-12s >1/2 in %2d | median %.2f | interval above 1/2 in %2d, below in %2d | >1/2 in every fold in %2d" % (
                k, (s[k] > 0.5).sum(), s[k].median(), (s[k + "_lo"] > 0.5).sum(), (s[k + "_hi"] < 0.5).sum(),
                (s[k + "_folds"] == s.n_folds).sum()))
        print("  E - F (overlap with unseen distractors): range %.1f to %.1f; C - E (distractors with overlap): %.1f to %.1f"
              % (s.overlap_unseen.min(), s.overlap_unseen.max(), s.distract_overlap.min(), s.distract_overlap.max()))
        print("  interaction: mean %.2f, range %.1f to %.1f; interval excludes 0 in %d (positive in %d)" % (
            s.interaction.mean(), s.interaction.min(), s.interaction.max(),
            ((s.interaction_lo > 0) | (s.interaction_hi < 0)).sum(), (s.interaction_lo > 0).sum()))
        print("  pairs with share_sym <= 1/2:", s.loc[s.share_sym <= 0.5, ["dataset", "method"]].values.tolist())
    r.to_csv(os.path.join(R.RES, "e2x2_decomp.csv"), index=False)
    rep.to_csv(os.path.join(R.RES, "e2x2_reproduction.csv"), index=False)
    print("\nwrote results_audit\\e2x2_decomp.csv, e2x2_reproduction.csv")


if __name__ == "__main__":
    main()
