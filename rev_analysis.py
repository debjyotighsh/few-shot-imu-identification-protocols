"""Analysis of the revision experiments R1-R9 (evaluation_protocol.md, "Revision experiments R1-R9", read-outs fixed
2026-12-16 before any run). Reads the Kaggle output of run_kaggle_rev.py and the reported scores.

    python rev_analysis.py rev_kaggle_results        (folder holding part1/ and part2/)

Writes <folder>/analysis/rev_<section>.csv and rev_analysis_out.txt. Accuracy in points (EER in points too).
Tests: the paper's rule (Section 3.4): mixed model with a random intercept per fold (t with k - 1 df), Holm within the
stated family, and the Bayesian correlated t-test (rho = 1/5, ROPE +-1); "established" = Holm p < 0.05 and practical
equivalence not decided. Fold counts are given for every difference.
  R0  checks: rv_ctl re-scored from the reported fold models against the reported scores (same models)
  R1  memorisation C-tr - C-ho, D-tr-strat - D-ho-strat; familiarity C-ho - E-ho, D-ho-strat - F-ho-strat; closed set
      CS-ho-strat - F-ho-strat; and C - F-strat on the retrained models. Holm over the 12 methods per dataset/difference
  R2  each control on both splits (activity-matched minus time halves), descriptive with fold counts
  R3  C-walk-p - C-walk-other-p (Holm over 12 per dataset); WISDM jogging - stairs (mean of up and down); per activity
  R4  SGRD-390 fold 1: Kaggle minus laptop per method; the 33 MDST-Net comparisons (24 established, 11 corrected as
      reported) and the leading pairs recomputed with Kaggle fold 1
  R5  WISDM-2019 C - F-strat per variant against the 10-fold reference and against WISDM
  R6  all 66 pairs per primary condition (reported scores), Holm over 66 per condition
  R7  HHAR, RealWorld, MotionSense: F, F-strat, F-gstrat, XG; reproduction of B, F, XG against reply_groups.csv
  R8  static postures: per-method 95% interval and one-sided fold-level t-test against 20% (Holm over 12)
  R9  nograv - full and gframe - full in B, F-strat and C - F-strat
"""
import itertools
import os
import sys
import warnings

os.environ["MATCHED_SPLIT"] = "1"      # the reported analyses use the activity-matched F and H-gait-k1

import numpy as np
import pandas as pd
from scipy import stats

import dependence_sensitivity as DS
import e2x2_analysis as E
import head_analysis as H
import newmodel_analysis as NA
import reply_tables as R
import sensitivity_stats as S
import top3_pairs as T3

warnings.filterwarnings("ignore")
TWELVE = ["mldsta", "mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
          "smodnn_full", "protonet", "matching_full"]
SHOW = {"mldsta": "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def subject_folds(subjects, n):      # strict_eval.subject_folds
    order = np.random.default_rng(42).permutation([int(t) for t in subjects])
    return [[int(t) for t in g] for g in np.array_split(order, n)]


def load(folder):
    rows = []
    for part in ("part1", "part2"):
        d = os.path.join(folder, part, "rev_out", "results_audit")
        for f in sorted(os.listdir(d)):
            if f.startswith("rv_") and f.endswith(".csv"):
                x = pd.read_csv(os.path.join(d, f)).drop_duplicates(["dataset", "subject", "model", "condition"],
                                                                    keep="last")
                rows.append(x.assign(run=f[:-4]))
    a = pd.concat(rows, ignore_index=True)
    a["model"] = a.model.where(~a.model.str.startswith("mldsta"), "mldsta")
    done = a[a.condition == "_done"]
    a = a[a.condition != "_done"].assign(acc=lambda x: x.acc * 100)
    return a, done


def add_folds(a, done):
    """Fold of every row from its run's own subject list (every subject is a test subject once)."""
    nf = lambda run: 3 if run.startswith(("rv_grp_", "rv_grav_")) and "_uci_" not in run else \
        5 if run.startswith("rv_w19a") else 10 if run.startswith("rv_w19") else 5
    fold = {}
    for (run, ds), g in done.groupby(["run", "dataset"]):
        subs = sorted(g.subject.unique())
        if run.startswith("rv_sg1_"):      # fold 1 only: the folds come from all 390 subjects
            subs = list(range(1, 391))
        for i, f in enumerate(subject_folds(subs, nf(run))):
            for s in f:
                fold[(run, ds, s)] = i
    a["fold"] = [fold.get(k, np.nan) for k in zip(a.run, a.dataset, a.subject)]
    assert a.fold.notna().all(), "rows without a fold"
    return a


def test(g):
    """g: DataFrame(d, fold). Mean, folds ahead/behind, mixed-model p, Bayesian probabilities."""
    mu, lo, hi, p, _ = S.mixed(g)
    pb, pe, pw = DS.bayes(g, DS.RHO)
    fm = g.groupby("fold").d.mean()
    return dict(diff=g.d.mean(), lo=lo, hi=hi, n=len(g), folds=len(fm), ahead=int((fm > 0).sum()),
                behind=int((fm < 0).sum()), p=p, p_better=pb, p_equiv=pe, p_worse=pw)


def finish(r, family):
    r = pd.DataFrame(r)
    if r.empty:
        return r
    r["holm"] = np.nan
    for _, idx in r.groupby(family).groups.items():
        r.loc[idx, "holm"] = DS.holm(r.loc[idx, "p"].values)
    r["established"] = (r.holm < 0.05) & (r.p_equiv <= DS.DECIDE)
    return r


def paired(d, a, b):
    """Per-subject a - b within each (dataset, model) of d; returns rows with d and fold."""
    w = d[d.condition.isin([a, b])].pivot_table(index=["dataset", "model", "subject", "fold"], columns="condition",
                                                 values="acc")
    if a not in w or b not in w:
        return pd.DataFrame(columns=["dataset", "model", "subject", "fold", "d"])
    w = w.dropna(subset=[a, b])
    return (w[a] - w[b]).rename("d").reset_index()


def diffs(d, pairs, family=("dataset", "name")):
    out = []
    for name, a, b in pairs:
        p = paired(d, a, b)
        for (ds, m), g in p.groupby(["dataset", "model"]):
            out.append(dict(dataset=ds, model=SHOW.get(m, m), name=name, **test(g[["d", "fold"]])))
    return finish(out, list(family))


def table(r, cols=("dataset", "name", "model", "n", "diff", "lo", "hi", "ahead", "behind", "p", "holm", "established")):
    if r.empty:
        return "  (none)"
    return r[[c for c in cols if c in r]].to_string(index=False, float_format=lambda v: "%.3g" % v)


def means(d, conds):
    m = d[d.condition.isin(conds)].groupby(["dataset", "model", "condition"]).acc.mean().unstack("condition")
    m.index = m.index.set_levels([m.index.levels[0], [SHOW.get(x, x) for x in m.index.levels[1]]])
    return m[[c for c in conds if c in m]]


# ---------------------------------------------------------------------------------------------- sections
def r0(a, outdir):
    say("\n== R0 checks: rv_ctl from the reported fold models against the reported scores ==")
    rep = []
    for run, rmodel in E.UW.items():
        for path, conds in ((os.path.join(E.E2, "e2_uw_%s.csv" % run), ["C", "E"]),
                            (os.path.join(R.RES, "kaggle_strat_out", "results_audit", "st_uw_%s.csv" % run),
                             ["D-strat", "F-strat"])):
            x = pd.read_csv(path).drop_duplicates(["dataset", "subject", "model", "condition"], keep="last")
            rep.append(x[x.condition.isin(conds)].assign(model=run, acc=lambda v: v.acc * 100))
    rep = pd.concat(rep)
    k = a[a.run.str.startswith("rv_ctl_") & a.condition.isin(["C", "E", "D-strat", "F-strat"])]
    j = k.merge(rep, on=["dataset", "subject", "model", "condition"], suffixes=("", "_rep"))
    j["dev"] = (j.acc - j.acc_rep).abs()
    s = j.groupby(["model", "condition"]).agg(n=("dev", "size"), max_dev=("dev", "max"),
                                              within=("dev", lambda v: int((v <= 0.006).sum())))
    s.to_csv(os.path.join(outdir, "rev_r0_reproduction.csv"))
    say("rows compared %d; within 0.006 points: %d; largest deviation %.3f points" % (
        len(j), int((j.dev <= 0.006).sum()), j.dev.max()))
    say(s[s.within < s.n].to_string() if (s.within < s.n).any() else "  every row reproduced")


def r1(a, outdir):
    say("\n== R1 held-out time blocks (UCI HAR, WISDM; the twelve methods retrained without the held-out blocks) ==")
    d = a[a.run.str.startswith("rv_ho_")]
    conds = ["C", "E", "D-strat", "F-strat", "C-tr", "C-ho", "E-ho", "D-tr-strat", "D-ho-strat", "F-ho-strat",
             "CS-ho", "CS-ho-strat"]
    m = means(d, conds)
    m.to_csv(os.path.join(outdir, "rev_r1_means.csv"))
    say(m.to_string(float_format=lambda v: "%.1f" % v))
    r = diffs(d, [("memorisation, random (C-tr - C-ho)", "C-tr", "C-ho"),
                  ("memorisation, matched (D-tr-strat - D-ho-strat)", "D-tr-strat", "D-ho-strat"),
                  ("familiarity, random (C-ho - E-ho)", "C-ho", "E-ho"),
                  ("familiarity, matched (D-ho-strat - F-ho-strat)", "D-ho-strat", "F-ho-strat"),
                  ("closed set (CS-ho-strat - F-ho-strat)", "CS-ho-strat", "F-ho-strat"),
                  ("closed set, random (CS-ho - E-ho)", "CS-ho", "E-ho"),
                  ("full protocol effect, retrained (C - F-strat)", "C", "F-strat")])
    r.to_csv(os.path.join(outdir, "rev_r1_differences.csv"), index=False)
    say(table(r))
    say("\nsummary: per dataset and difference, median over methods [range], established count")
    for (ds, n), g in r.groupby(["dataset", "name"], sort=False):
        say("  %-8s %-50s %6.1f [%5.1f, %5.1f]  established %2d of %d" % (
            ds, n, g["diff"].median(), g["diff"].min(), g["diff"].max(), int(g.established.sum()), len(g)))


def r2(a, outdir):
    say("\n== R2 controls on the activity-matched split (saved fold models; matched minus time halves) ==")
    d = a[a.run.str.startswith("rv_ctl_")]
    pairs = [(c, c + "-strat", c) for c in ("C-static", "C-gal3", "C-gal6", "V-eer", "V-tar1", "F-noise", "F-drop")]
    m = means(d, [x for c in pairs for x in (c[2], c[1])] + ["D-strat", "F-strat", "C", "E", "B"])
    m.to_csv(os.path.join(outdir, "rev_r2_means.csv"))
    say(m.to_string(float_format=lambda v: "%.1f" % v))
    r = diffs(d, [("%s: matched - halves" % c, s, h) for c, s, h in pairs])
    r.to_csv(os.path.join(outdir, "rev_r2_differences.csv"), index=False)
    say("\nper control, median over methods of matched - halves [range]; methods with all folds the same sign "
        "(EER: lower is better)")
    for (ds, n), g in r.groupby(["dataset", "name"], sort=False):
        say("  %-8s %-26s %6.1f [%5.1f, %5.1f]  all folds up %2d, all down %2d, of %d" % (
            ds, n, g["diff"].median(), g["diff"].min(), g["diff"].max(), int((g.behind == 0).sum()),
            int((g.ahead == 0).sum()), len(g)))


def r3(a, outdir):
    say("\n== R3 Walk -> other with identical enrolment ==")
    d = a[a.run.str.startswith("rv_ctl_")]
    conds = ["C-walk", "C-walk-other", "C-walk-p", "C-walk-other-p", "C-walk-q1-p", "C-walk-q2-p", "C-walk-q3-p"]
    m = means(d, conds)
    m.to_csv(os.path.join(outdir, "rev_r3_means.csv"))
    say("UCI HAR: q1 = upstairs, q2 = downstairs; WISDM: q1 = jogging, q2 = upstairs, q3 = downstairs")
    say(m.to_string(float_format=lambda v: "%.1f" % v))
    st = d[d.condition.isin(["C-walk-q2-p", "C-walk-q3-p"]) & (d.dataset == "WISDM")]
    st = st.groupby(["dataset", "model", "subject", "fold", "run"], as_index=False).acc.mean().assign(
        condition="C-walk-stairs-p")      # subjects with both stair sets (the same draws of identities)
    d2 = pd.concat([d, st], ignore_index=True)
    r = diffs(d2, [("walking - other (paired)", "C-walk-p", "C-walk-other-p"),
                   ("walking - other (reported, unpaired)", "C-walk", "C-walk-other"),
                   ("jogging - stairs (paired, WISDM)", "C-walk-q1-p", "C-walk-stairs-p")])
    r.to_csv(os.path.join(outdir, "rev_r3_differences.csv"), index=False)
    say(table(r))


def r4(a, outdir):
    say("\n== R4 SGRD-390 fold 1 retrained on Kaggle (the environment of folds 2-5) ==")
    k = a[a.run.str.startswith("rv_sg1_")].copy()
    k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
    rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv")).assign(acc=lambda x: x.acc * 100)
    f1 = rep[rep.fold == 1]
    same = set(f1.subject) == set(k.subject)
    say("fold-1 subjects identical to the reported fold 1: %s (%d)" % (same, k.subject.nunique()))
    j = k.merge(f1, on=["subject", "model", "condition"], suffixes=("_kaggle", "_laptop"))
    t = j.groupby(["model", "condition"]).apply(lambda g: pd.Series(dict(
        laptop=g.acc_laptop.mean(), kaggle=g.acc_kaggle.mean(), change=(g.acc_kaggle - g.acc_laptop).mean()))).unstack()
    t.to_csv(os.path.join(outdir, "rev_r4_fold1.csv"))
    ch = t["change"]
    ch.index = [SHOW.get(x, "MDST-Net" if x == "mldsta_separate" else x) for x in ch.index]
    say("fold-1 mean, Kaggle minus laptop (points; EER in points, lower is better):")
    say(ch.to_string(float_format=lambda v: "%+.1f" % v))
    new = pd.concat([rep[rep.fold != 1], k.assign(fold=1)[rep.columns]], ignore_index=True)
    H.PRIMARY = {"SGRD-390": H.PRIMARY["SGRD-390"]}      # established() loops over H.PRIMARY's datasets
    for tag, src in (("reported (laptop fold 1)", rep), ("Kaggle fold 1", new)):
        d = src[src.condition.isin(H.SG_COND)].assign(fold=lambda x: x.fold - 1)
        e = H.established(d[["dataset", "condition", "model", "subject", "fold", "acc"]])
        e = e[e.dataset == "SGRD-390"]
        say("%-26s MDST-Net vs each baseline: established %d of %d, also overlap-corrected %d" % (
            tag, int(e.established.sum()), len(e), int(e.corrected.sum())))
        if tag.startswith("Kaggle"):
            e.to_csv(os.path.join(outdir, "rev_r4_established.csv"), index=False)
            old = H.established(rep[rep.condition.isin(H.SG_COND)].assign(fold=lambda x: x.fold - 1)[
                ["dataset", "condition", "model", "subject", "fold", "acc"]])
            old = old[old.dataset == "SGRD-390"].set_index(["condition", "baseline"])
            cur = e.set_index(["condition", "baseline"])
            flip = cur.established != old.established
            for (c, b) in cur.index[flip]:
                say("  changed: %s vs %s: %s -> %s (diff %.1f -> %.1f)" % (
                    c, b, old.established[(c, b)], cur.established[(c, b)], old["diff"][(c, b)], cur["diff"][(c, b)]))
    for tag, src in (("reported", rep), ("Kaggle fold 1", new)):
        fold_of = src.groupby("subject").fold.first().to_dict()
        rows, tops = [], {}
        for c in ("S-5", "S-5-k1", "S-50"):
            w = src[src.condition == c].pivot_table(index="subject", columns="model", values="acc")
            r, tops[c] = T3.pairs(w, fold_of, dict(family="SGRD-390", dataset="SGRD-390", cond=c))
            rows += r
        r = NA.finish(pd.DataFrame(rows), "family", 5)
        say("leading pairs, %s: top three %s" % (tag, tops))
        say(r[["cond", "better", "worse", "diff", "ahead", "behind", "mixed_p", "mixed_holm", "bayes"]].to_string(
            index=False, float_format=lambda v: "%.3g" % v))
        if tag.startswith("Kaggle"):
            r.to_csv(os.path.join(outdir, "rev_r4_leading_pairs.csv"), index=False)


def r5(a, outdir):
    say("\n== R5 WISDM-2019 one-factor variants (seed 0): C - F-strat ==")
    d = a[a.run.str.startswith("rv_w19")].copy()
    d["variant"] = d.run.str[6]
    ref = []
    for m, run in (("mldsta", "mldsta"), ("mccnngru", "mccnngru_s0"), ("amccnn_full", "amccnn_full_s0")):
        e2 = pd.read_csv(os.path.join(E.E2, "e2_w19_%s.csv" % run))
        st = pd.read_csv(os.path.join(R.RES, "kaggle_strat_out", "results_audit", "st_w19_%s.csv" % run))
        x = pd.concat([e2[e2.condition.isin(["C", "D", "E", "F"])], st[st.condition.isin(["D-strat", "F-strat"])]])
        ref.append(x.drop_duplicates(["dataset", "subject", "condition"], keep="last").assign(
            model=m, variant="ref (10 folds, all)", acc=lambda v: v.acc * 100))
    for m, run in (("mldsta", "mldsta"), ("mccnngru", "mccnngru"), ("amccnn_full", "amccnn_full")):
        e2 = pd.read_csv(os.path.join(E.E2, "e2_uw_%s.csv" % run))
        st = pd.read_csv(os.path.join(R.RES, "kaggle_strat_out", "results_audit", "st_uw_%s.csv" % run))
        x = pd.concat([e2[e2.condition.isin(["C", "D", "E", "F"])], st[st.condition.isin(["D-strat", "F-strat"])]])
        x = x[x.dataset == "WISDM"].drop_duplicates(["dataset", "subject", "condition"], keep="last")
        ref.append(x.assign(model=m, variant="WISDM (5 folds)", acc=lambda v: v.acc * 100))
    allv = pd.concat([d[["variant", "model", "subject", "condition", "acc"]],
                      pd.concat(ref)[["variant", "model", "subject", "condition", "acc"]]], ignore_index=True)
    w = allv.pivot_table(index=["variant", "model", "subject"], columns="condition", values="acc")
    w["C - F-strat"] = w["C"] - w["F-strat"]
    w["C - F"] = w["C"] - w["F"]
    t = w.groupby(["variant", "model"]).mean()[["C", "E", "D-strat", "F-strat", "C - F-strat", "C - F"]]
    t.index = t.index.set_levels([t.index.levels[0], [SHOW[x] for x in t.index.levels[1]]])
    t.to_csv(os.path.join(outdir, "rev_r5_means.csv"))
    say("a = 5 folds; b = 23 training subjects; c = accelerometer x, y, z and magnitude")
    say(t.to_string(float_format=lambda v: "%.1f" % v))


def r6(outdir):
    say("\n== R6 all pairs of the twelve methods (reported scores), Holm over the 66 pairs per condition ==")
    rep = H.reported()
    rep = rep[(rep.dataset != "SGRD-390") & rep.condition.isin(R.PRIMARY) |
              (rep.dataset == "SGRD-390") & rep.condition.isin(["S-5", "S-5-k1", "S-50"])]
    out = []
    for (ds, c), g in rep.groupby(["dataset", "condition"]):
        w = g.pivot_table(index="subject", columns="model", values="acc")
        f = g.groupby("subject").fold.first()
        for x, y in itertools.combinations(sorted(w.columns), 2):
            p = w[[x, y]].dropna()
            hi, lo = (x, y) if p[x].mean() >= p[y].mean() else (y, x)
            g2 = pd.DataFrame(dict(d=(p[hi] - p[lo]).values, fold=f[p.index].values))
            out.append(dict(dataset=ds, condition=c, better=H.NAMES.get(hi, hi), worse=H.NAMES.get(lo, lo),
                            **test(g2)))
    r = finish(out, ["dataset", "condition"])
    r.to_csv(os.path.join(outdir, "rev_r6_all_pairs.csv"), index=False)
    for (ds, c), g in r.groupby(["dataset", "condition"]):
        e = g[g.established]
        say("  %-8s %-10s established %2d of %d%s" % (ds, c, len(e), len(g), "" if e.empty else ": " + "; ".join(
            "%s > %s (%.1f)" % (b, w_, v) for b, w_, v in zip(e.better, e.worse, e["diff"]))))


def r7(a, outdir):
    say("\n== R7 HHAR, RealWorld, MotionSense (3 folds) ==")
    d = a[a.run.str.startswith("rv_grp_")]
    m = means(d, ["B", "F", "F-strat", "F-gstrat", "XG-within", "XG-cross"])
    m.to_csv(os.path.join(outdir, "rev_r7_means.csv"))
    say(m.to_string(float_format=lambda v: "%.1f" % v))
    rep = R.load("reply_groups.csv").assign(model=lambda x: x.model.replace({"mldsta_separate": "mldsta"}))
    j = d.merge(rep, on=["dataset", "subject", "model", "condition"], suffixes=("", "_rep"))
    s = j.groupby(["dataset", "model", "condition"]).apply(lambda g: pd.Series(dict(
        reported=g.acc_rep.mean(), now=g.acc.mean(), max_abs_dev=(g.acc - g.acc_rep).abs().max()))).unstack()
    s.to_csv(os.path.join(outdir, "rev_r7_reproduction.csv"))
    say("reproduction against reply_groups.csv (MDST-Net: same saved models; MC-CNN-GRU, ProtoNet retrained):")
    say(s.to_string(float_format=lambda v: "%.1f" % v))
    r = diffs(d, [("F-strat - F", "F-strat", "F"), ("F-gstrat - F", "F-gstrat", "F"),
                  ("XG-within - F-gstrat", "XG-within", "F-gstrat")])
    r.to_csv(os.path.join(outdir, "rev_r7_differences.csv"), index=False)
    say(table(r, ("dataset", "name", "model", "n", "diff", "ahead", "behind", "p")))
    say("  (3 folds: p-values are descriptive)")


def r8(a, outdir):
    say("\n== R8 static postures: 95% interval and one-sided fold-level t-test against 20% (Holm over the methods) ==")
    d = a[a.run.str.startswith("rv_ctl_") & a.condition.isin(["C-static", "C-static-strat"])]
    out = []
    for (ds, c, m), g in d.groupby(["dataset", "condition", "model"]):
        x = g.acc.values
        lo, hi = stats.t.interval(0.95, len(x) - 1, x.mean(), stats.sem(x))
        fm = g.groupby("fold").acc.mean().values
        t = (fm.mean() - 20) / (fm.std(ddof=1) / np.sqrt(len(fm)))
        out.append(dict(dataset=ds, condition=c, model=SHOW[m], n=len(x), mean=x.mean(), lo=lo, hi=hi,
                        folds=len(fm), fold_min=fm.min(), p=stats.t.sf(t, len(fm) - 1)))
    r = pd.DataFrame(out)
    r["holm"] = np.nan
    for _, idx in r.groupby(["dataset", "condition"]).groups.items():
        r.loc[idx, "holm"] = DS.holm(r.loc[idx, "p"].values)
    r.to_csv(os.path.join(outdir, "rev_r8_static.csv"), index=False)
    say(r.to_string(index=False, float_format=lambda v: "%.3g" % v))


def r9(a, outdir):
    say("\n== R9 gravity removed (nograv) and gravity-aligned frame (gframe) ==")
    g = a[a.run.str.startswith("rv_grav_")].copy()
    g["variant"] = g.run.str.split("_").str[2]
    ref = a[a.run.str.startswith("rv_ctl_") & (a.dataset == "UCI HAR") &
            a.model.isin(["mccnngru", "amccnn_full", "mldsta"])].assign(variant="full")
    d = pd.concat([g, ref], ignore_index=True)
    d = d[d.condition.isin(["B", "C", "E", "D-strat", "F-strat"])]
    w = d.pivot_table(index=["dataset", "model", "variant", "subject", "fold"], columns="condition", values="acc")
    w["C - F-strat"] = w["C"] - w["F-strat"]
    t = w.groupby(["dataset", "model", "variant"]).mean()
    t.index = t.index.set_levels([t.index.levels[0], [SHOW[x] for x in t.index.levels[1]], t.index.levels[2]])
    t.to_csv(os.path.join(outdir, "rev_r9_means.csv"))
    say(t.to_string(float_format=lambda v: "%.1f" % v))
    long = w.stack().rename("acc").reset_index()
    out = []
    for var in ("nograv", "gframe"):
        for cond in ("B", "F-strat", "C - F-strat"):
            x = long[(long.condition == cond) & long.variant.isin([var, "full"])]
            p = x.pivot_table(index=["dataset", "model", "subject", "fold"], columns="variant", values="acc").dropna()
            for (ds, m), gg in (p[var] - p["full"]).rename("d").reset_index().groupby(["dataset", "model"]):
                out.append(dict(dataset=ds, model=SHOW[m], name="%s - full, %s" % (var, cond),
                                **test(gg[["d", "fold"]])))
    r = finish(out, ["dataset", "name"])
    r.to_csv(os.path.join(outdir, "rev_r9_differences.csv"), index=False)
    say(table(r))
    say("  (MotionSense: 3 folds, p-values descriptive)")


def main():
    folder = sys.argv[1]
    outdir = os.path.join(folder, "analysis")
    os.makedirs(outdir, exist_ok=True)
    a, done = load(folder)
    a = add_folds(a, done)
    say("rows %d (no _done), NaN %d, runs %d" % (len(a), int(a.acc.isna().sum()), a.run.nunique()))
    r0(a, outdir)
    r1(a, outdir)
    r2(a, outdir)
    r3(a, outdir)
    r4(a, outdir)
    r5(a, outdir)
    r6(outdir)
    r7(a, outdir)
    r8(a, outdir)
    r9(a, outdir)
    with open(os.path.join(outdir, "rev_analysis_out.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")
    say("\nwrote %s" % outdir)


if __name__ == "__main__":
    main()
