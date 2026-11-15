"""Self-inclusion check analysis, as fixed in evaluation_protocol.md ("Self-inclusion check: leave-one-out prototypes
in the inner loop"), on UCI HAR and WISDM, condition F, five subject folds.

Compared with the reported ML-DSTA (reply_core.csv, mldsta_separate) on the same subjects and episodes:
  - looT: the reported fold models adapted with leave-one-out (LOO) support prototypes (Kaggle session 1);
  - looR2: the identification encoder meta-trained with the LOO inner loop and scored with it (session 2, after the
    singleton fix; session 1's looR is invalid and not read).
Per dataset: mean and 95% CI over test subjects; difference per subject; folds favouring each side; Wilcoxon-Pratt,
Holm over the two comparisons of the dataset; firm when Holm p < 0.05 and at least 4 of 5 folds agree. Sensitivity:
mixed model, Bayesian correlated t-test (ROPE +-1 point), hierarchical bootstrap. looR2std (the looR2 models with the
standard adaptation) is described without a test.

    python loo_analysis.py

Writes results_audit\\loo_study.csv and prints the summary.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
import sensitivity_stats as S
from strict_eval import subject_folds

RUNS = [("looT", os.path.join("results_audit", "kaggle_loo_s1", "results_audit", "loo_looT.csv"), "mldsta_looT_separate_g010s05", True),
        ("looR2", os.path.join("results_audit", "kaggle_loo_s2", "results_audit", "loo2_looR2_uci.csv"), "mldsta_looR2_separate_g010s05", True),
        ("looR2", os.path.join("results_audit", "kaggle_loo_s2", "results_audit", "loo2_looR2_wisdm.csv"), "mldsta_looR2_separate_g010s05", True),
        ("looR2std", os.path.join("results_audit", "kaggle_loo_s2", "results_audit", "loo2_looR2std.csv"), "mldsta_looR2std_separate_g010s05", False)]


def load():
    core = R.load("reply_core.csv")
    ref = core[(core.model == R.US) & (core.condition == "F") & core.dataset.isin(["UCI HAR", "WISDM"])]
    parts = [ref[["dataset", "subject", "model", "acc"]]]
    for tag, path, model, _ in RUNS:
        d = pd.read_csv(path)
        d = d[(d.model == model) & (d.condition == "F")]
        parts.append(d.assign(acc=d.acc * 100, model=tag)[["dataset", "subject", "model", "acc"]])
    return pd.concat(parts, ignore_index=True)


def main():
    a = load()
    primary = {t for t, _, _, p in RUNS if p}
    rows, pairs = [], []
    for ds in ("UCI HAR", "WISDM"):
        d = a[a.dataset == ds]
        w = d.pivot_table(index="subject", columns="model", values="acc")
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(w.index), 5)) for s in f}
        ref = R.ci(w[R.US])
        for tag in ("looT", "looR2", "looR2std"):
            p = w[[R.US, tag]].dropna()
            diff = p[tag] - p[R.US]
            fd = diff.groupby([fold_of[s] for s in diff.index]).mean()
            m, h, n = R.ci(p[tag])
            rows.append(dict(dataset=ds, run=tag, primary=tag in primary, n=n, mean=m, ci95=h, ref_mean=ref[0],
                             ref_ci95=ref[1], diff=diff.mean(), ahead=int((fd > 0).sum()), behind=int((fd < 0).sum()),
                             fold_diffs=" ".join("%+.1f" % v for v in fd), p=R.pratt(diff) if tag in primary else np.nan))
            if tag in primary:
                pairs += [(ds, tag, s, fold_of[s], v) for s, v in diff.items()]
    r = pd.DataFrame(rows)
    r["holm"] = np.nan
    for ds in ("UCI HAR", "WISDM"):
        idx = r[(r.dataset == ds) & r.primary].index
        r.loc[idx, "holm"] = R.holm(r.loc[idx, "p"]).values
    r["firm"] = np.where((r.holm < 0.05) & (r["diff"] > 0) & (r.ahead >= 4), "LOO ahead",
                         np.where((r.holm < 0.05) & (r["diff"] < 0) & (r.behind >= 4), "reported ahead", ""))
    pairs = pd.DataFrame(pairs, columns=["dataset", "tag", "subject", "fold", "d"])
    sens = []
    for (ds, tag), g in pairs.groupby(["dataset", "tag"], sort=False):
        mu, lo, hi, pm, ok = S.mixed(g)
        pb, pe, pw = S.bayes(g)
        blo, bhi = S.boot(g)
        sens.append(dict(dataset=ds, run=tag, mixed_p=pm, p_better=pb, p_equiv=pe, p_worse=pw, boot_lo=blo,
                         boot_hi=bhi, mixed_converged=ok))
    r = r.merge(pd.DataFrame(sens), on=["dataset", "run"], how="left")
    r["mixed_holm"] = np.nan
    for ds in ("UCI HAR", "WISDM"):
        idx = r[(r.dataset == ds) & r.primary].index
        r.loc[idx, "mixed_holm"] = R.holm(r.loc[idx, "mixed_p"].fillna(1.0)).values
    r["bayes"] = np.where(r.primary, np.select([r.p_better > S.DECIDE, r.p_equiv > S.DECIDE, r.p_worse > S.DECIDE],
                                               ["LOO better", "equivalent", "reported better"], "undecided"), "")
    r.to_csv(os.path.join(R.RES, "loo_study.csv"), index=False)
    pd.set_option("display.width", 250)
    print(r[["dataset", "run", "n", "mean", "ci95", "ref_mean", "diff", "ahead", "behind", "fold_diffs", "p", "holm",
             "firm", "mixed_holm", "boot_lo", "boot_hi", "p_better", "p_equiv", "p_worse", "bayes"]].to_string(
        index=False, float_format=lambda v: "%.3g" % v))


if __name__ == "__main__":
    main()
