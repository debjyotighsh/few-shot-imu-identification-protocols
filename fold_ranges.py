"""Range of the five fold-mean differences for every primary comparison and every leading pair on UCI HAR and WISDM.

Descriptive only (review, 2026-12-15): no new test. Uses the same per-subject differences as
dependence_sensitivity.collect(); writes results_audit/fold_ranges.csv.
"""
import os

import pandas as pd

import dependence_sensitivity as DS
import reply_tables as R


def main():
    rows = []
    for family, label, g in DS.collect():
        if family.startswith("SGRD-390 leading") or family == "SGRD-390 seed test":
            continue
        fm = g.groupby("fold").d.mean()
        rows.append(dict(family=family, comparison=label, diff=g.d.mean(), folds=len(fm), lo=fm.min(), hi=fm.max(),
                         n_pos=int((fm > 0).sum())))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(R.RES, "fold_ranges.csv"), index=False)
    print(d.groupby("family").size())
    print(d.head(12).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
