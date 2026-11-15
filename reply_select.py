"""ML-DSTA (selected): per fold, the configuration with the best validation score, by the rule fixed in
evaluation_protocol.md ("Selected ML-DSTA configuration").

    python reply_select.py

Reads results_audit\\reply_select.csv (test subjects) and reply_select_val.csv (validation subjects), writes
results_audit\\reply_selected.csv with model "mldsta_selected", and prints the choices, the check of the
re-scored full k = 2 models against the reply run, and the comparison with every baseline.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
from strict_eval import subject_folds

CONFIGS = {"full2": "mldsta_separate", "concat2": "mldsta_concat2_separate",
           "full1": "mldsta_full1_separate", "concat1": "mldsta_concat1_separate"}
ACT = ["full2", "concat2"]           # k does not change the activity encoder
GAIT = ["full2", "concat2", "full1", "concat1"]
DEFAULT = "full2"                    # ties go to the reported setting


def choose(val, ds, fold_key, options, cond):
    scores = {}
    for c in options:
        v = val[(val.dataset == ds) & (val.model == "%s@%d" % (CONFIGS[c], fold_key)) & (val.condition == cond)]
        scores[c] = v.groupby("subject").acc.last().mean() if len(v) else np.nan
    best = max(scores.values())
    pick = DEFAULT if np.isclose(scores[DEFAULT], best) else max(scores, key=scores.get)
    return pick, scores


def main():
    test = R.load("reply_select.csv")
    val = pd.read_csv(os.path.join(R.RES, "reply_select_val.csv")).assign(acc=lambda x: x.acc * 100)
    core = R.load_core()
    rows, picks = [], []
    for ds in ("UCI HAR", "WISDM"):
        subjects = sorted(int(s) for s in core[core.dataset == ds].subject.unique())
        for i, fold in enumerate(subject_folds(subjects, 5)):
            key = min(fold)
            a, sa = choose(val, ds, key, ACT, "VAL-B")
            g, sg = choose(val, ds, key, GAIT, "VAL-F")
            picks.append(dict(dataset=ds, fold=i + 1, act=a, gait=g,
                              **{"valB_" + k: round(v, 1) for k, v in sa.items()},
                              **{"valF_" + k: round(v, 1) for k, v in sg.items()}))
            d = test[(test.dataset == ds) & test.subject.isin(fold)]
            for c, conds in ((a, ("B", "H-har-k1")), (g, ("F", "H-gait-k1"))):
                part = d[(d.model == CONFIGS[c]) & d.condition.isin(conds)]
                rows.append(part.assign(model="mldsta_selected"))
    sel = pd.concat(rows, ignore_index=True)
    sel.assign(acc=sel.acc / 100).to_csv(os.path.join(R.RES, "reply_selected.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print(pd.DataFrame(picks).to_string(index=False))

    print("\ncheck: re-scored full k=2 minus the reply run, per condition (episode noise only)")
    for ds in ("UCI HAR", "WISDM"):
        for c in R.PRIMARY:
            a = test[(test.dataset == ds) & (test.model == "mldsta_separate") & (test.condition == c)].set_index("subject").acc
            b = core[(core.dataset == ds) & (core.model == "mldsta_separate") & (core.condition == c)].set_index("subject").acc
            j = pd.concat([a, b], axis=1, keys=["new", "old"]).dropna()
            print("  %-8s %-10s n=%2d mean diff %+.2f, max |diff| %.2f" % (ds, c, len(j), (j.new - j.old).mean(),
                                                                         (j.new - j.old).abs().max()))

    print("\nmeans, test subjects")
    allm = pd.concat([test.assign(model=test.model.map({v: "sel_" + k for k, v in CONFIGS.items()})),
                      sel, core[core.model != "mldsta_separate"]], ignore_index=True)
    print(allm[allm.condition.isin(R.PRIMARY)].pivot_table(index="model", columns=["dataset", "condition"],
                                                           values="acc").round(1).to_string())

    print("\nML-DSTA (selected) against every baseline, Holm over 44 per dataset")
    R.US = "mldsta_selected"
    both = pd.concat([sel, core[core.model != "mldsta_separate"]], ignore_index=True)
    comp = pd.concat([R.comparisons(both, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    print(comp[["dataset", "cond", "base", "n", "diff", "ahead", "behind", "p", "holm", "mark"]].round(4).to_string())
    print(comp.groupby(["dataset", "mark"]).size())


if __name__ == "__main__":
    main()
