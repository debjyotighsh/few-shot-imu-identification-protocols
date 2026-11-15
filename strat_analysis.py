"""Activity-stratified non-overlapping sampling: the analysis fixed in evaluation_protocol.md ("Activity-stratified
non-overlapping sampling", and its reduction for time). Run once.

Cells: C and E from the condition-E run (results_audit\\kaggle_e2x2_out), D-strat and F-strat from the stratified run
(results_audit\\kaggle_strat_out), same saved fold models; WISDM-2019 seed-averaged (ML-DSTA seed 0).
  1. The 2 x 2 of e2x2_analysis.decompose with D-strat and F-strat in place of D and F, beside the existing 2 x 2.
  2. Per method and dataset, F-strat - F and D-strat - D (F and D from the condition-E run): hierarchical bootstrap
     interval, folds with a positive difference.
  3. Sensitivity: the 44 primary comparisons per dataset (UCI HAR, WISDM) with F-strat in place of F (B, H-har-k1 and
     H-gait-k1 unchanged), under the inferential rule (reply_tables.comparisons), and the leading-method pairs
     (top3_pairs.pairs), beside the reported ones.

    python strat_analysis.py

Writes results_audit\\strat_decomp.csv, strat_shift.csv, strat_comparisons.csv and strat_top3.csv.
"""
import os

import numpy as np
import pandas as pd

import e2x2_analysis as E
import reply_tables as R
import top3_pairs as T
from decomp_table import boot
from newmodel_analysis import finish
from strict_eval import subject_folds

ST = os.path.join(R.RES, "kaggle_strat_out", "results_audit")
CORE_NAME = {"mldsta_strat_separate": "mldsta_separate", "amccnn_full": "amccnn", "hdl_full": "hdl",
             "idnet_full": "idnet", "smodnn_full": "smodnn", "matching_full": "matching"}


def rd(path):
    d = pd.read_csv(path)
    d = d.drop_duplicates(["dataset", "subject", "model", "condition"], keep="last")
    return d[d.condition.isin(["D-strat", "F-strat"])].assign(acc=lambda x: x.acc * 100)


def load_strat():
    rows = []
    for run, rep in E.UW.items():
        rows.append(rd(os.path.join(ST, "st_uw_%s.csv" % run)).assign(method=E.SHOW[rep], seed=0))
    rows.append(rd(os.path.join(ST, "st_w19_mldsta.csv")).assign(method=E.W19["mldsta"], seed=0))
    for m in ("mccnngru", "amccnn_full", "mccnngru_fft", "mccnngru_vc"):
        for s in (0, 1, 2):
            rows.append(rd(os.path.join(ST, "st_w19_%s_s%d.csv" % (m, s))).assign(method=E.W19[m], seed=s))
    raw = pd.concat(rows, ignore_index=True)
    a = raw.groupby(["dataset", "method", "subject", "condition"]).acc.mean().unstack("condition").reset_index()
    return a, raw


def shift(e2, st):
    """F-strat - F and D-strat - D per method and dataset."""
    j = e2.merge(st, on=["dataset", "method", "subject"])
    out = []
    ci = lambda v: np.percentile(v, [2.5, 97.5])
    for (ds, m), g in j.groupby(["dataset", "method"], sort=False):
        n_folds = 10 if ds == "WISDM-2019" else 5
        fold_of = {s: i for i, f in enumerate(subject_folds(sorted(g.subject), n_folds)) for s in f}
        fold = np.array([fold_of[s] for s in g.subject])
        diffs = np.column_stack([g["F-strat"] - g.F, g["D-strat"] - g.D])
        b = boot(diffs, fold)
        fm = pd.DataFrame(diffs, columns=["f", "d"]).groupby(fold).mean()
        row = dict(dataset=ds, method=m, n=len(g), F=g.F.mean(), F_strat=g["F-strat"].mean(), D=g.D.mean(),
                   D_strat=g["D-strat"].mean())
        for k, (name, col) in enumerate([("F_shift", "f"), ("D_shift", "d")]):
            lo, hi = ci(b[:, k])
            row.update({name: diffs[:, k].mean(), name + "_lo": lo, name + "_hi": hi,
                        name + "_pos_folds": int((fm[col] > 0).sum()), "n_folds": len(fm)})
        out.append(row)
    return pd.DataFrame(out)


def core_with_fstrat(raw):
    core = R.load_core()
    f = raw[(raw.dataset.isin(["UCI HAR", "WISDM"])) & (raw.condition == "F-strat")].copy()
    f["model"] = f.model.map(lambda x: CORE_NAME.get(x, x))
    f = f[["dataset", "subject", "model", "acc"]].assign(condition="F")
    return pd.concat([core[core.condition != "F"], f], ignore_index=True)


def leading(core):
    rows, tops = [], {}
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        subjects = sorted(int(s) for s in d[d.condition == "F"].subject.unique())
        fold_of = {s: i for i, f in enumerate(subject_folds(subjects, 5)) for s in f}
        for c in R.PRIMARY:
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            w = w[[m for m in R.METHODS if m in w]]
            r, tops[(ds, c)] = T.pairs(w, fold_of, dict(family=ds, dataset=ds, cond=c))
            rows += r
    return finish(pd.DataFrame(rows), "family", 5), tops


def summary(r, label):
    for ds_set, name in ((["UCI HAR", "WISDM"], "UCI HAR + WISDM"), (["WISDM-2019"], "WISDM-2019")):
        s = r[r.dataset.isin(ds_set)]
        print("%s, %s (%d pairs)" % (label, name, len(s)))
        print("  total C - F: %.1f to %.1f (median %.1f); D - F (distractors without overlap): %.1f to %.1f (median %.1f)"
              % (s.total.min(), s.total.max(), s.total.median(), s.distract_nooverlap.min(), s.distract_nooverlap.max(),
                 s.distract_nooverlap.median()))
        print("  C - D (overlap, familiar): %.1f to %.1f (median %.1f); E - F (overlap, unseen): %.1f to %.1f (median %.1f)"
              % (s.overlap_fam.min(), s.overlap_fam.max(), s.overlap_fam.median(), s.overlap_unseen.min(),
                 s.overlap_unseen.max(), s.overlap_unseen.median()))
        print("  interaction: range %.1f to %.1f, mean %.1f; negative in %d; interval excludes 0 in %d (below 0 in %d)"
              % (s.interaction.min(), s.interaction.max(), s.interaction.mean(), (s.interaction < 0).sum(),
                 ((s.interaction_lo > 0) | (s.interaction_hi < 0)).sum(), (s.interaction_hi < 0).sum()))
        ok = s[s.share_sym_lo >= 0]
        print("  order-independent share: median %.2f over %d estimable pairs (range %.2f-%.2f); >1/2 in %d; interval "
              "above 1/2 in %d, below in %d; not estimable: %s" % (
                  ok.share_sym.median(), len(ok), ok.share_sym.min(), ok.share_sym.max(), (ok.share_sym > 0.5).sum(),
                  (ok.share_sym_lo > 0.5).sum(), (ok.share_sym_hi < 0.5).sum(),
                  s.loc[s.share_sym_lo < 0, ["dataset", "method"]].values.tolist()))
        print("  share, overlap removed first: >1/2 in %d; distractors removed first: >1/2 in %d"
              % ((s.share_order > 0.5).sum(), (s.share_rev > 0.5).sum()))
        print("  E nearer C than F in %d; D nearer C than F in %d of %d"
              % (((s.C - s.E) < (s.E - s.F)).sum(), ((s.C - s.D) < (s.D - s.F)).sum(), len(s)))


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    e2 = E.load()
    st, raw = load_strat()
    a = e2[["dataset", "method", "subject", "C", "E"]].merge(
        st.rename(columns={"D-strat": "D", "F-strat": "F"})[["dataset", "method", "subject", "D", "F"]],
        on=["dataset", "method", "subject"])
    print("subjects per dataset (stratified 2 x 2):", a.groupby("dataset").subject.nunique().to_dict())
    new, old = E.decompose(a), E.decompose(e2)
    cols = ["dataset", "method", "C", "D", "E", "F", "overlap_fam", "overlap_unseen", "distract_overlap",
            "distract_nooverlap", "total", "interaction", "interaction_lo", "interaction_hi", "interaction_folds",
            "share_sym", "share_sym_lo", "share_sym_hi", "share_sym_folds"]
    print("\n== 1. stratified 2 x 2 (points; shares as fractions)")
    print(new[cols].to_string(index=False, float_format=lambda v: "%.2f" % v))
    print()
    summary(old, "existing 2 x 2")
    summary(new, "stratified 2 x 2")
    sh = shift(e2, st)
    print("\n== 2. F-strat - F and D-strat - D (points)")
    print(sh.to_string(index=False, float_format=lambda v: "%.2f" % v))
    for ds in ("UCI HAR", "WISDM", "WISDM-2019"):
        s = sh[sh.dataset == ds]
        print("  %-10s F-strat - F: %.1f to %.1f (median %.1f), interval above 0 in %d of %d | D-strat - D: %.1f to %.1f "
              "(median %.1f)" % (ds, s.F_shift.min(), s.F_shift.max(), s.F_shift.median(), (s.F_shift_lo > 0).sum(),
                                 len(s), s.D_shift.min(), s.D_shift.max(), s.D_shift.median()))
    core = R.load_core()
    core2 = core_with_fstrat(raw)
    comp_old = pd.concat([R.comparisons(core, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    comp_new = pd.concat([R.comparisons(core2, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    print("\n== 3. primary comparisons, ML-DSTA minus each baseline (F replaced by F-strat)")
    for lab, c in (("reported", comp_old), ("F-strat", comp_new)):
        for ds in ("UCI HAR", "WISDM"):
            x = c[c.dataset == ds]
            print("  %-8s %-7s consistent ahead %2d, behind %2d | established %s | equivalent %d" % (
                lab, ds, (x.mark == r"$^{\dagger}$").sum(), (x.mark == r"$^{\ddagger}$").sum(),
                x.verdict.value_counts().to_dict(), (x.verdict == "equivalent").sum()))
    f_new = comp_new[comp_new.cond == "F"][["dataset", "base", "diff", "ahead", "behind", "holm", "mark", "mixed_holm",
                                            "p_equiv", "verdict"]]
    f_old = comp_old[comp_old.cond == "F"][["dataset", "base", "diff", "mark", "verdict"]]
    print("  condition F, reported against F-strat:")
    print(f_old.merge(f_new, on=["dataset", "base"], suffixes=("_rep", "_strat")).to_string(
        index=False, float_format=lambda v: "%.3g" % v))
    top_old, t_old = leading(core)
    top_new, t_new = leading(core2)
    print("\n== 3b. leading-method pairs in F (Holm over 12 per dataset)")
    for lab, r, t in (("reported", top_old, t_old), ("F-strat", top_new, t_new)):
        for ds in ("UCI HAR", "WISDM"):
            x = r[(r.dataset == ds) & (r.cond == "F")]
            print("  %-8s %-7s top three %s" % (lab, ds, t[(ds, "F")]))
            print(x[["better", "worse", "diff", "ahead", "holm", "firm", "mixed_holm", "p_better", "p_equiv",
                     "bayes"]].to_string(index=False, float_format=lambda v: "%.3g" % v))
        print("  %s: firm %d, mixed Holm < 0.05 %d (all 24 pairs)" % (lab, int(r.firm.astype(bool).sum()),
                                                                         int((r.mixed_holm < 0.05).sum())))
    new.to_csv(os.path.join(R.RES, "strat_decomp.csv"), index=False)
    sh.to_csv(os.path.join(R.RES, "strat_shift.csv"), index=False)
    pd.concat([comp_old.assign(version="reported"), comp_new.assign(version="F-strat")]).to_csv(
        os.path.join(R.RES, "strat_comparisons.csv"), index=False)
    pd.concat([top_old.assign(version="reported"), top_new.assign(version="F-strat")]).to_csv(
        os.path.join(R.RES, "strat_top3.csv"), index=False)
    print("\nwrote results_audit\\strat_decomp.csv, strat_shift.csv, strat_comparisons.csv, strat_top3.csv")


if __name__ == "__main__":
    main()
