"""Training-seed repeats of the principal methods on UCI HAR and WISDM: the analysis fixed in evaluation_protocol.md
("Training-seed repeats of the principal methods on UCI HAR and WISDM", 2026-12-13), written before any output was
read. Run once on the Kaggle output.

Seed 0 is the reported run (reply_tables.load_core with MATCHED_SPLIT=1: B, H-har-k1, and F, H-gait-k1 holding the
activity-matched values). Seeds 1 and 2 come from results_audit/seeds_out/results_audit/sd_*.csv.
  1. per method, condition, dataset: three seed means, their mean and SD, and the mean over folds of the SD across
     seeds of each fold's mean
  2. per pair of methods (6), condition (4) and dataset: difference of the seed-averaged subject means; the number of
     the 9 seed pairings whose difference has the sign of the seed-averaged difference; mixed model and Bayesian test
     (rho = 1/5) on the seed-averaged subject means, Holm over the 24 pairs of the dataset; overlap-corrected t-test
  3. the ranking of the four methods per seed, condition and dataset

    python seeds_analysis.py                 # the real outputs
    python seeds_analysis.py --selftest      # made-up seeds 1 and 2 (seed 0 plus noise), writes nothing

Writes results_audit\\seeds_analysis_{means,pairs,ranks}.csv and seeds_analysis_out.txt.
"""
import argparse
import glob
import io
import itertools
import os

os.environ["MATCHED_SPLIT"] = "1"

import numpy as np
import pandas as pd

import dependence_sensitivity as DS
import reply_tables as R
import sensitivity_stats as S
from strict_eval import subject_folds

OUTDIR = os.path.join(R.RES, "seeds_out", "results_audit")
METHODS = ["MDST-Net", "MC-CNN-GRU", "AMC-CNN", "WISNet"]
SEED0 = {"mldsta_separate": "MDST-Net", "mccnngru": "MC-CNN-GRU", "amccnn": "AMC-CNN", "wisnet": "WISNet"}
COND0 = {"B": "B", "H-har-k1": "H-har-k1", "F": "F-strat", "H-gait-k1": "H-gait-k1-strat"}
CONDS = ["B", "H-har-k1", "F-strat", "H-gait-k1-strat"]
CHECK_N = {"UCI HAR": 30, "WISDM": 36}


def seed_name(model):
    for prefix, name in (("mldsta_seed", "MDST-Net"), ("mccnngru_s", "MC-CNN-GRU"), ("amccnn_full_s", "AMC-CNN"),
                         ("wisnet_s", "WISNet")):
        if model.startswith(prefix):
            return name, int(model[len(prefix)])
    raise ValueError(model)


def load(selftest):
    core = R.load_core()
    s0 = core[core.model.isin(SEED0) & core.condition.isin(COND0) & core.dataset.isin(CHECK_N)].copy()
    s0 = s0.assign(method=s0.model.map(SEED0), condition=s0.condition.map(COND0), seed=0)
    parts = [s0[["dataset", "subject", "method", "condition", "seed", "acc"]]]
    if selftest:
        rng = np.random.default_rng(0)
        for k in (1, 2):
            parts.append(parts[0].assign(seed=k, acc=parts[0].acc + rng.normal(0, 2, len(parts[0]))))
    else:
        files = sorted(glob.glob(os.path.join(OUTDIR, "sd_*.csv")))
        if len(files) != 8:
            raise SystemExit("expected 8 output files in %s, found %d" % (OUTDIR, len(files)))
        for f in files:
            d = pd.read_csv(f)
            done = d[d.condition == "_done"]
            d = d[d.condition != "_done"]
            if len(done) != 66 or d.acc.isna().any():
                raise SystemExit("%s: %d _done rows, %d NaN" % (f, len(done), d.acc.isna().sum()))
            scale = 100.0 if d.acc.max() <= 1.0 else 1.0
            names = d.model.map(seed_name)
            parts.append(pd.DataFrame(dict(dataset=d.dataset, subject=d.subject, method=[n for n, _ in names],
                                           condition=d.condition, seed=[k for _, k in names], acc=d.acc * scale)))
    a = pd.concat(parts, ignore_index=True)
    for (ds, c, m, k), g in a.groupby(["dataset", "condition", "method", "seed"]):
        if len(g) != (34 if ds == "WISDM" and c in ("B", "H-har-k1") else CHECK_N[ds]):     # 34: activity on WISDM
            raise SystemExit("%s %s %s seed %d: %d subjects" % (ds, c, m, k, len(g)))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    a = load(args.selftest)
    folds = {}
    for ds in CHECK_N:
        subj = sorted(int(s) for s in a[a.dataset == ds].subject.unique())
        folds[ds] = {s: i for i, f in enumerate(subject_folds(subj, 5)) for s in f}
    a["fold"] = [folds[ds][int(s)] for ds, s in zip(a.dataset, a.subject)]

    means = []
    for (ds, c, m), g in a.groupby(["dataset", "condition", "method"]):
        per = g.groupby("seed").acc.mean()
        fm = g.groupby(["fold", "seed"]).acc.mean().unstack()
        means.append(dict(dataset=ds, condition=c, method=m, seed0=per[0], seed1=per[1], seed2=per[2],
                          mean=per.mean(), sd=per.std(ddof=1), fold_seed_sd=fm.std(axis=1, ddof=1).mean()))
    means = pd.DataFrame(means)

    pairs = []
    for ds in CHECK_N:
        rows = []
        for c in CONDS:
            d = a[(a.dataset == ds) & (a.condition == c)]
            avg = d.groupby(["subject", "method"]).acc.mean().unstack()
            sm = d.groupby(["method", "seed"]).acc.mean()
            for x, y in itertools.combinations(METHODS, 2):
                diff = (avg[x] - avg[y]).dropna()
                g = pd.DataFrame(dict(d=diff.values, fold=[folds[ds][int(s)] for s in diff.index]))
                sign = np.sign(diff.mean())
                same = sum(np.sign(sm[(x, i)] - sm[(y, j)]) == sign for i in range(3) for j in range(3))
                pb, pe, pw = S.bayes(g)
                rows.append(dict(dataset=ds, condition=c, a=x, b=y, diff=diff.mean(), same_sign_of_9=int(same),
                                 p_mixed=S.mixed(g)[3], p_corrected=DS.corrected_t(g), p_better=pb, p_equiv=pe,
                                 p_worse=pw))
        r = pd.DataFrame(rows)
        r["holm_mixed"] = R.holm(r.p_mixed.fillna(1.0)).values
        r["holm_corrected"] = R.holm(r.p_corrected.fillna(1.0)).values
        r["established"] = (r.holm_mixed < 0.05) & (r.p_equiv <= S.DECIDE)
        r["established_corrected"] = (r.holm_corrected < 0.05) & (r.p_equiv <= S.DECIDE)
        r["bayes"] = np.select([r.p_better > S.DECIDE, r.p_equiv > S.DECIDE, r.p_worse > S.DECIDE],
                               ["better", "equivalent", "worse"], "undecided")
        pairs.append(r)
    pairs = pd.concat(pairs, ignore_index=True)

    ranks = []
    for (ds, c, k), g in a.groupby(["dataset", "condition", "seed"]):
        order = g.groupby("method").acc.mean().sort_values(ascending=False)
        ranks.append(dict(dataset=ds, condition=c, seed=k, ranking=" > ".join(order.index)))
    ranks = pd.DataFrame(ranks)

    out = io.StringIO()
    pd.set_option("display.width", 220)
    print("Seed repeats%s\n" % (" (SELF-TEST, made-up seeds)" if args.selftest else ""), file=out)
    print(means.round(2).to_string(index=False), file=out)
    print("\n" + pairs[["dataset", "condition", "a", "b", "diff", "same_sign_of_9", "holm_mixed", "holm_corrected",
                        "bayes", "established", "established_corrected"]].round(3).to_string(index=False), file=out)
    print("\n" + ranks.to_string(index=False), file=out)
    text = out.getvalue()
    print(text)
    if not args.selftest:
        means.to_csv(os.path.join(R.RES, "seeds_analysis_means.csv"), index=False)
        pairs.to_csv(os.path.join(R.RES, "seeds_analysis_pairs.csv"), index=False)
        ranks.to_csv(os.path.join(R.RES, "seeds_analysis_ranks.csv"), index=False)
        open(os.path.join(R.RES, "seeds_analysis_out.txt"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
