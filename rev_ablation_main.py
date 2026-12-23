"""Compact ablation table for the main text (review item 11, 2026-12-17). Descriptive only: no new test; the
established/consistent verdicts are those of fusion_study.csv (fusion_analysis.py).

For MDST-Net: mean over test subjects and the standard deviation of its five fold means. For each variant: the mean
per-subject difference from MDST-Net and the standard deviation of the five fold-mean differences. Time-halves
split (conditions B and F), as the ablation was scored. Data: fusion_analysis.load_all on the five-fold fusion runs.

Writes results_audit/rev_ablation_main.csv.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd

import fusion_analysis as F
import reply_tables as R
from strict_eval import subject_folds

RUNS = os.path.join(R.RES, "kaggle_fusion_s1", "results_audit")
ROWS = ["temporal", "spectral", "concat", "nocons", "steps0", "sup"]


def main():
    a = F.load_all(RUNS)
    model = dict((t, m) for t, m, _ in F.VARIANTS)
    out = []
    for ds in ("UCI HAR", "WISDM"):
        d = a[a.dataset == ds]
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
        for c in ("B", "F"):
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            ref = w[R.US].dropna()
            fm = ref.groupby([fold_of[s] for s in ref.index]).mean()
            out.append(dict(dataset=ds, condition=c, tag="full", n=len(ref), value=ref.mean(), fold_sd=fm.std(ddof=1),
                            folds=len(fm)))
            for tag in ROWS:
                p = w[[R.US, model[tag]]].dropna()
                diff = p[model[tag]] - p[R.US]
                fd = diff.groupby([fold_of[s] for s in diff.index]).mean()
                out.append(dict(dataset=ds, condition=c, tag=tag, n=len(p), value=diff.mean(), fold_sd=fd.std(ddof=1),
                                folds=len(fd), ahead=int((fd > 0).sum()), behind=int((fd < 0).sum())))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(R.RES, "rev_ablation_main.csv"), index=False)
    print(o.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
