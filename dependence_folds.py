"""Per-fold differences behind every established result (descriptive; companion to dependence_sensitivity.py).

The per-subject differences come from dependence_sensitivity.collect(); the verdicts from its output CSV. For each
established comparison: the mean difference and the mean difference in each of the five folds, in points.

    python dependence_folds.py --tex OUT.tex

Writes results_audit\\dependence_folds.csv and, with --tex, the LaTeX table rows.
"""
import argparse
import os
import re

import pandas as pd

import dependence_sensitivity as DS
import reply_tables as R

NAMES = {"mccnngru": "MC-CNN-GRU", "hdl_full": "Hybrid DL", "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN",
         "amccnn": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM", "idnet_full": "IDNet",
         "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net.", "wisnet": "WISNet",
         "ML-DSTA": "MDST-Net"}
COND = {"S-5": "S-5", "S-5-k1": r"S-5, $K{=}1$", "S-50": "S-50", "F": r"F$_\text{s}$"}


def tidy(label):
    ds, rest = label.split(" ", 1)
    cond, pair = rest.split(": ", 1)
    pair = pair.replace(" (three seeds)", "")
    a, b = pair.split(" - ")
    return ds, COND.get(cond, cond), "%s $-$ %s" % (NAMES.get(a, a), NAMES.get(b, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex")
    args = ap.parse_args()
    v = pd.read_csv(os.path.join(R.RES, "dependence_sensitivity.csv")).set_index(["family", "comparison"])
    rows = []
    for family, label, g in DS.collect():
        r = v.loc[(family, label)]
        if not r.established:
            continue
        fm = g.groupby("fold").d.mean().sort_index()
        rows.append(dict(family=family, comparison=label, diff=g.d.mean(),
                         **{"fold%d" % (i + 1): x for i, x in enumerate(fm.values)},
                         corrected=bool(r.established_corrected), lofo=int(r.lofo_established)))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(R.RES, "dependence_folds.csv"), index=False)
    print(d.round(2).to_string(index=False))
    if args.tex:
        fam_short = {"WISDM primary": "WISDM", "SGRD-390 primary": "SGRD-390",
                     "SGRD-390 leading pairs, single runs": "SGRD-390, pairs (single runs)",
                     "SGRD-390 leading pairs, three seeds": "SGRD-390, pairs (three seeds)",
                     "SGRD-390 seed test": "SGRD-390, seed test"}
        lines = []
        for _, r in d.iterrows():
            _, cond, pair = tidy(r.comparison)
            folds = " & ".join("%+.1f" % r["fold%d" % i] for i in range(1, 6))
            lines.append("%s & %s & %s & %+.1f & %s & %s & %d/5 \\\\" % (
                fam_short[r.family], cond, pair, r["diff"], folds, "yes" if r.corrected else "no", r.lofo))
        open(args.tex, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("wrote", args.tex, len(lines), "rows")


if __name__ == "__main__":
    main()
