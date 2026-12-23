"""Review item 17 (2026-12-17): identification with one enrolment window under both splits for Supplementary
Table S10. H (time-halves) from reply_tables.load_core() without MATCHED_SPLIT, Hs from the activity-matched
strat_h runs; Hs - H with the hierarchical bootstrap of strat_analysis.shift (decomp_table.boot). Descriptive only.
Writes results_audit/rev_s10_halves.csv.
"""
import io
import os
from contextlib import redirect_stdout

os.environ.pop("MATCHED_SPLIT", None)
import numpy as np
import pandas as pd

import reply_tables as R
from decomp_table import boot
from strict_eval import subject_folds

NAME = dict(zip(R.METHODS, ["MDST-Net", "MC-CNN-GRU", "WISNet", "Hybrid DL", "Bi-LSTM", "AMC-CNN", "CNN-LSTM",
                            "DeepConvLSTM", "IDNet", "SMO-DNN", "ProtoNet", "Matching Net."]))


def main():
    with redirect_stdout(io.StringIO()):
        core = R.load_core()
        h = core[core.dataset.isin(["UCI HAR", "WISDM"]) & (core.condition == "H-gait-k1")]
        hs = R.matched(core)
        hs = hs[hs.dataset.isin(["UCI HAR", "WISDM"]) & (hs.condition == "H-gait-k1")]
    j = h[["dataset", "model", "subject", "acc"]].merge(hs[["dataset", "model", "subject", "acc"]],
                                                         on=["dataset", "model", "subject"], suffixes=("_h", "_hs"))
    out = []
    for (ds, m), g in j.groupby(["dataset", "model"], sort=False):
        g = g.sort_values("subject")
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(g.subject), 5)) for s in f}
        fold = np.array([fold_of[s] for s in g.subject])
        d = (g.acc_hs - g.acc_h).values
        b = boot(np.column_stack([d, d]), fold)
        lo, hi = np.percentile(b[:, 0], [2.5, 97.5])
        fm = pd.Series(d).groupby(fold).mean()
        out.append(dict(dataset=ds, method=NAME[m], n=len(g), nan=int(np.isnan(d).sum()), H=g.acc_h.mean(),
                        Hs=g.acc_hs.mean(), H_shift=d.mean(), H_shift_lo=lo, H_shift_hi=hi,
                        H_shift_pos_folds=int((fm > 0).sum()), n_folds=len(fm)))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(R.RES, "rev_s10_halves.csv"), index=False)
    print(o.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
