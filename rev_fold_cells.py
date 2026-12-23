"""Fold-mean range (min and max of the five fold means) for every cell of the main comparison and the SGRD-390
benchmark tables (review item 10, 2026-12-17). Descriptive only, no new test.

UCI HAR and WISDM: R.load_core() with MATCHED_SPLIT=1, as for the main comparison table. SGRD-390: sgrd_all.csv
with fold 1 replaced by the Kaggle rerun, as in rev_sgrd_supp.py. Writes results_audit/rev_fold_cells.csv.
"""
import io
import os
import sys
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["MATCHED_SPLIT"] = "1"

import pandas as pd

import reply_tables as R
import rev_analysis as RA
from strict_eval import subject_folds  # noqa: E402  (same partition as sensitivity_stats)

UW_CONDS = ["B", "F", "H-har-k1", "H-gait-k1"]
SG_CONDS = ["S-5", "S-5-k1", "S-50", "S-20", "S-conv", "S-eer"]


def uw_rows():
    core = R.load_core()
    rows = []
    for ds in ("UCI HAR", "WISDM"):
        d = core[(core.dataset == ds) & core.condition.isin(UW_CONDS)].copy()
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        d["fold"] = d.subject.map(fold_of)
        for (c, m), g in d.groupby(["condition", "model"]):
            fm = g.groupby("fold").acc.mean() * (100 if g.acc.max() <= 1 else 1)
            rows.append(dict(dataset=ds, condition=c, model=m, mean=g.acc.mean() * (100 if g.acc.max() <= 1 else 1),
                             n=len(g), folds=len(fm), lo=fm.min(), hi=fm.max()))
    return rows


def sgrd_rows():
    with redirect_stdout(io.StringIO()):
        a, done = RA.load(os.path.join(ROOT, "rev_kaggle_results"))
        a = RA.add_folds(a, done)
    k = a[a.run.str.startswith("rv_sg1_")].copy()
    k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
    rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv"))
    new = pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)
    assert len(new) == len(rep) and new.acc.notna().all(), (len(new), len(rep))
    rows = []
    for (c, m), g in new[new.condition.isin(SG_CONDS)].groupby(["condition", "model"]):
        fm = g.groupby("fold").acc.mean() * 100
        rows.append(dict(dataset="SGRD-390", condition=c, model=m, mean=g.acc.mean() * 100, n=len(g),
                         folds=len(fm), lo=fm.min(), hi=fm.max()))
    return rows


def main():
    d = pd.DataFrame(uw_rows() + sgrd_rows())
    d.to_csv(os.path.join(R.RES, "rev_fold_cells.csv"), index=False)
    print(d.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
