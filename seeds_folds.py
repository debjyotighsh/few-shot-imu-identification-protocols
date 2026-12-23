"""Fold differences and leave-one-fold-out refits for the established result(s) of the seed repeats.

The dependence check of evaluation_protocol.md (2026-12-13) applied to the one result the seed repeats added
(seeds_analysis.py, run 2026-12-14): the five fold means of the seed-averaged subject differences, and the
mixed model refitted with each fold left out (Holm over the 24 pairs of the dataset, Bayesian test rho 1/5).
"""
import itertools
import os

import numpy as np
import pandas as pd

import dependence_sensitivity as DS
import reply_tables as R
import seeds_analysis as SA
import sensitivity_stats as S
from strict_eval import subject_folds


def main():
    a = SA.load(False)
    pairs = pd.read_csv(os.path.join(R.RES, "seeds_analysis_pairs.csv"))
    rows = []
    for ds in SA.CHECK_N:
        subj = sorted(int(s) for s in a[a.dataset == ds].subject.unique())
        fold_of = {s: i for i, f in enumerate(subject_folds(subj, 5)) for s in f}
        items = []
        for c in SA.CONDS:
            d = a[(a.dataset == ds) & (a.condition == c)]
            avg = d.groupby(["subject", "method"]).acc.mean().unstack()
            for x, y in itertools.combinations(SA.METHODS, 2):
                diff = (avg[x] - avg[y]).dropna()
                items.append((c, x, y, pd.DataFrame(dict(d=diff.values, fold=[fold_of[int(s)] for s in diff.index]))))
        lofo = np.zeros(len(items), dtype=int)
        for f in range(5):
            red = [g[g.fold != f] for *_, g in items]
            h = DS.holm([S.mixed(g)[3] for g in red])
            eq = [DS.bayes(g, DS.RHO)[1] for g in red]
            lofo += ((h < 0.05) & (np.array(eq) <= S.DECIDE)).astype(int)
        est = pairs[(pairs.dataset == ds) & pairs.established]
        for i, (c, x, y, g) in enumerate(items):
            if ((est.condition == c) & (est.a == x) & (est.b == y)).any():
                fm = g.groupby("fold").d.mean()
                rows.append(dict(dataset=ds, condition=c, a=x, b=y, mean=g.d.mean(),
                                 **{"F%d" % (k + 1): fm[k] for k in range(5)}, lofo=int(lofo[i])))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R.RES, "seeds_folds.csv"), index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
