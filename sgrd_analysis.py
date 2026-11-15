"""SGRD-390: merge the five fold files and run the analysis fixed in evaluation_protocol.md ("SGRD-390",
Statistics), written before any SGRD-390 score was read.

    python sgrd_analysis.py --check                     # merge checks only, prints counts, no scores
    python sgrd_analysis.py                             # checks, then means and comparisons
    python sgrd_analysis.py --tex "paper\\sgrd_table.tex"

Merge: fold 1 from results_audit\\sgrd.csv (laptop), folds 2 to 5 from the Kaggle files. Only rows whose
(subject, method) has a _done row are kept, and only subjects of that file's fold; the laptop's unfinished rows
of folds 2 and 4 are dropped by this rule. Every fold must have all 12 methods _done for exactly its 78 planned
subjects, with no NaN and no duplicate (subject, method, condition); otherwise nothing is computed.

Analysis, per condition: mean and 95% Student-t interval over test subjects; ML-DSTA minus each baseline per
subject (in points, signed so that positive favours ML-DSTA, which for S-eer means a lower EER); the number of
folds whose mean difference favours either side; a two-sided Wilcoxon signed-rank test (Pratt) on the paired
subjects. The 33 primary comparisons (S-5, S-5-k1, S-50 x 11 baselines) are Holm-corrected together, and one is
firm when Holm p < 0.05 and at least 4 of the 5 folds agree in direction. Secondary conditions (S-20, S-conv,
S-eer) get uncorrected p and are never called firm.

Writes results_audit\\sgrd_all.csv (merged rows), sgrd_means.csv and sgrd_comparisons.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from strict_eval import subject_folds

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_audit")
FILES = {1: os.path.join(RES, "sgrd.csv"),
         2: os.path.join(RES, "kaggle_s2", "results_audit", "sgrd_k2.csv"),
         3: os.path.join(RES, "kaggle_s1", "results_audit", "sgrd_k3.csv"),
         4: os.path.join(RES, "kaggle_s2", "results_audit", "sgrd_k4.csv"),
         5: os.path.join(RES, "kaggle_s1", "results_audit", "sgrd_k5.csv")}
US = "mldsta_separate"
METHODS = [US, "mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
           "smodnn_full", "protonet", "matching_full"]
NAMES = {US: "ML-DSTA", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL", "blstm": "Bi-LSTM",
         "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM", "idnet_full": "IDNet",
         "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
CITES = {US: "", "mccnngru": "lu2022multichannel", "wisnet": "sharen2024wisnet", "hdl_full": "subna2025hybrid",
         "blstm": "alotaibi2025hybrid", "amccnn_full": "shi2022human", "cnnlstm": "mekruksavanich2021biometric",
         "deepconvlstm": "ordonez2016deep", "idnet_full": "gadaleta2018idnet", "smodnn_full": "kolkar2023human",
         "protonet": "NIPS2017_cb8da676", "matching_full": "vinyals2016matching"}
PRIMARY = ["S-5", "S-5-k1", "S-50"]
SECONDARY = ["S-20", "S-conv", "S-eer"]
LOWER_BETTER = {"S-eer"}
N_FOLDS = 5


def planned_folds(cache):
    s = np.load(cache)["s"]
    return {i + 1: set(f) for i, f in enumerate(subject_folds(np.unique(s), N_FOLDS))}


def merge(files, folds):
    """_done-backed rows of each fold's file, after the checks above. Prints counts only."""
    parts, problems = [], []
    for f in sorted(folds):
        path = files[f]
        if not os.path.exists(path):
            problems.append("fold %d: missing %s" % (f, path))
            continue
        d = pd.read_csv(path)
        done = d[(d.condition == "_done") & d.subject.isin(folds[f])]
        fin = set(zip(done.subject, done.model))
        rows = d[(d.condition != "_done") & pd.Series(list(zip(d.subject, d.model)), index=d.index).isin(fin)]
        per = done.groupby("model").subject.apply(set)
        short = [m for m in METHODS if per.get(m, set()) != folds[f]]
        dup = int(rows.duplicated(["subject", "model", "condition"]).sum())
        nan = int(rows.acc.isna().sum())
        extra = sorted(set(rows.model) - set(METHODS))
        print("fold %d: %s | %d _done rows, %d result rows, %d of 12 methods complete, %d duplicates, %d NaN"
              % (f, os.path.basename(path), len(done), len(rows), 12 - len(short), dup, nan))
        if short:
            problems.append("fold %d: incomplete methods %s" % (f, short))
        if dup or nan or extra:
            problems.append("fold %d: %d duplicates, %d NaN, unknown methods %s" % (f, dup, nan, extra))
        parts.append(rows.assign(fold=f))
    if problems:
        raise SystemExit("merge refused:\n  " + "\n  ".join(problems))
    m = pd.concat(parts, ignore_index=True)
    print("merged: %d subjects, %d rows, conditions %s" % (m.subject.nunique(), len(m), sorted(m.condition.unique())))
    return m


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan, len(v)
    return v.mean(), t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)), len(v)


def holm(p):
    p = pd.Series(p)
    out, top = pd.Series(index=p.index, dtype=float), 0.0
    for i, ix in enumerate(p.sort_values().index):
        top = max(top, min(1.0, p[ix] * (len(p) - i)))
        out[ix] = top
    return out


def pratt(diff):
    diff = np.asarray(diff, float)
    return wilcoxon(diff, zero_method="pratt").pvalue if len(diff) > 1 and (diff != 0).any() else 1.0


def means(m):
    rows = []
    for c in PRIMARY + SECONDARY:
        w = m[m.condition == c].pivot_table(index="subject", columns="model", values="acc") * 100
        for meth in METHODS:
            mean, h, n = ci(w[meth]) if meth in w else (np.nan, np.nan, 0)
            rows.append(dict(condition=c, method=meth, mean=mean, ci95=h, n=n))
    return pd.DataFrame(rows)


def comparisons(m):
    rows = []
    for c in PRIMARY + SECONDARY:
        w = m[m.condition == c].pivot_table(index="subject", columns="model", values="acc") * 100
        fold_of = m[m.condition == c].groupby("subject").fold.first()
        sign = -1 if c in LOWER_BETTER else 1
        for b in METHODS[1:]:
            if US not in w or b not in w:
                rows.append(dict(condition=c, baseline=b, n=0, adv=np.nan, ahead=0, behind=0, folds=0, p=np.nan))
                continue
            p = w[[US, b]].dropna()
            adv = sign * (p[US] - p[b])
            fd = adv.groupby(fold_of[adv.index].values).mean()
            rows.append(dict(condition=c, baseline=b, n=len(p), adv=adv.mean(), ahead=int((fd > 0).sum()),
                             behind=int((fd < 0).sum()), folds=len(fd), p=pratt(adv)))
    r = pd.DataFrame(rows)
    r["family"] = np.where(r.condition.isin(PRIMARY), "primary", "secondary")
    prim = r.family == "primary"
    r["holm"] = np.nan
    r.loc[prim, "holm"] = holm(r.loc[prim, "p"]).values
    r["firm"] = ""
    r.loc[prim & (r.holm < 0.05) & (r.adv > 0) & (r.ahead >= 4) & (r.folds == N_FOLDS), "firm"] = "ML-DSTA ahead"
    r.loc[prim & (r.holm < 0.05) & (r.adv < 0) & (r.behind >= 4) & (r.folds == N_FOLDS), "firm"] = "baseline ahead"
    return r


def report(mn, cp):
    pd.set_option("display.width", 160)
    w = mn.assign(cell=lambda x: x["mean"].map("{:.1f}".format) + " +- " + x.ci95.map("{:.1f}".format))
    t_ = w.pivot(index="method", columns="condition", values="cell").reindex(METHODS)[PRIMARY + SECONDARY]
    t_.index = [NAMES[i] for i in t_.index]
    print("\nmean +- 95% CI over test subjects (%; S-eer is EER, lower is better)")
    print(t_.to_string())
    print("\nsubjects per condition:", mn.groupby("condition").n.max().reindex(PRIMARY + SECONDARY).to_dict())
    print("\nML-DSTA minus baseline, points, positive favours ML-DSTA; primaries Holm-corrected over %d"
          % int((cp.family == "primary").sum()))
    show = cp.assign(baseline=cp.baseline.map(NAMES))[
        ["condition", "baseline", "n", "adv", "ahead", "behind", "p", "holm", "firm"]]
    print(show.to_string(index=False, float_format=lambda v: "%.3g" % v))
    prim = cp[cp.family == "primary"]
    print("\nprimary: %d firm ML-DSTA ahead, %d firm baseline ahead, %d not firm, of %d"
          % ((prim.firm == "ML-DSTA ahead").sum(), (prim.firm == "baseline ahead").sum(), (prim.firm == "").sum(),
             len(prim)))


def tex(mn, cp, path):
    heads = [r"S-5", r"S-5, $K{=}1$", r"S-50", r"S-20", r"S-conv", r"S-eer$\downarrow$"]
    conds = PRIMARY + SECONDARY
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{SGRD-390 identification from walking, 390 people, 5-fold subject-independent evaluation, "
             r"mean $\pm$ 95\% CI over test subjects (\%). Enrolment from walks 1--5, queries from walks 6--10. "
             r"S-5, S-20, S-50: 5-, 20- and 50-way identification of unseen people, 15 enrolment windows ($K{=}1$: "
             r"one); S-conv: conventional random split, distractors seen in training; S-eer: verification EER "
             r"(lower is better). Bold: best mean per column. Primary conditions S-5, S-5 $K{=}1$ and S-50, Holm "
             r"over "
              + str(int((cp.family == "primary").sum())) +
             r": $^{\dagger}$/$^{\ddagger}$: ML-DSTA ahead of/behind the baseline, $^{\approx}$: practically "
             r"equivalent, under the inferential rule of Section \ref{sec:testing}; secondary conditions are not "
             r"tested. Wilcoxon and fold-level results: Table \ref{tab:sens_sgrd390}.}",
             r"\label{tab:sgrd}", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
             r"\begin{tabular}{@{}l" + "c" * len(conds) + r"@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Primary} & \multicolumn{3}{c}{Secondary} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", "Method & " + " & ".join(heads) + r" \\", r"\midrule"]
    for meth in METHODS:
        row = [NAMES[meth] + (r" \cite{%s}" % CITES[meth] if CITES[meth] else "")]
        for c in conds:
            col = mn[mn.condition == c]
            r = col[col.method == meth].iloc[0]
            if np.isnan(r["mean"]):
                row.append("--")
                continue
            best = col["mean"].min() if c in LOWER_BETTER else col["mean"].max()
            s = "%.1f$\\pm$%.1f" % (r["mean"], r.ci95)
            s = r"\textbf{%s}" % s if abs(r["mean"] - best) < 1e-9 else s
            if meth != US:
                row_cp = cp[(cp.condition == c) & (cp.baseline == meth)].iloc[0]
                if "verdict" in cp:      # the inferential rule (inference.py); the Wilcoxon 'firm' is descriptive
                    v = row_cp.verdict if isinstance(row_cp.verdict, str) else ""
                    s += {"ahead": r"$^{\dagger}$", "behind": r"$^{\ddagger}$", "equivalent": r"$^{\approx}$"}.get(v, "")
                else:
                    s += {"ML-DSTA ahead": r"$^{\dagger}$", "baseline ahead": r"$^{\ddagger}$"}.get(row_cp.firm, "")
            row.append(s)
        lines.append(" & ".join(row) + r" \\")
        if meth == US:
            lines.append(r"\midrule")
    n = mn.groupby("condition").n.max()
    lines += [r"\midrule", "Test subjects & " + " & ".join(str(int(n[c])) for c in conds) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="merge checks only, no scores")
    ap.add_argument("--files", default="", help="override, e.g. 2=path,4=path")
    ap.add_argument("--cache", default=os.path.join(RES, "cache_sgrd.npz"))
    ap.add_argument("--out-dir", default=RES)
    ap.add_argument("--tex", default="", help="also write the LaTeX table here")
    args = ap.parse_args()
    files = dict(FILES)
    for kv in filter(None, args.files.split(",")):
        k, v = kv.split("=", 1)
        files[int(k)] = v
    m = merge(files, planned_folds(args.cache))
    if args.check:
        return
    mn, cp = means(m), comparisons(m)
    m.to_csv(os.path.join(args.out_dir, "sgrd_all.csv"), index=False)
    mn.to_csv(os.path.join(args.out_dir, "sgrd_means.csv"), index=False)
    cp.to_csv(os.path.join(args.out_dir, "sgrd_comparisons.csv"), index=False)
    report(mn, cp)
    if args.tex:
        tex(mn, cp, args.tex)


if __name__ == "__main__":
    main()
