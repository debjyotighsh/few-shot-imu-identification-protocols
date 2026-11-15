"""ML-DSTA (activity-aware): per fold, the alpha with the best validation F, by the rule fixed in
evaluation_protocol.md ("Activity-aware identification").

    python reply_actaware.py --out "paper\\table_actaware.tex"

Reads results_audit\\act_aware.csv (test subjects) and act_aware_val.csv (validation subjects), writes
results_audit\\act_aware_selected.csv with model "mldsta_aa", and prints the choices, the check of alpha = 0
against the reply run, the paired comparison with alpha = 0 from the same run, and the comparison with every
baseline. Activity recognition is unchanged, so the comparison with the baselines takes ML-DSTA's activity
scores from the reply run.
"""
import argparse
import os

import numpy as np
import pandas as pd

import reply_tables as R
from strict_eval import subject_folds

ALPHAS = [0, 25, 50, 75, 100]       # in hundredths, as in the row names
ROW = "mldsta_aa%03d_separate"
CONDS = ["D", "F", "H-gait-k5", "H-gait-k1"]
HEADS = ["D: ID, seen", "F: ID", "$K{=}5$", "$K{=}1$"]


def choose(val, ds, key):
    """The alpha with the highest mean validation F over the fold's validation subjects; ties to the smaller."""
    scores = {}
    for a in ALPHAS:
        v = val[(val.dataset == ds) & (val.model == "%s@%d" % (ROW % a, key)) & (val.condition == "VAL-F")]
        scores[a] = v.groupby("subject").acc.last().mean() if len(v) else np.nan
    best = np.nanmax(list(scores.values()))
    return min(a for a in ALPHAS if np.isclose(scores[a], best)), scores


def paired(d, ds, a, b, conds):
    """a minus b per test subject: mean, folds ahead and behind, Wilcoxon (Pratt) p, uncorrected."""
    d = d[d.dataset == ds]
    fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), 5)) for s in f}
    rows = []
    for c in conds:
        w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")[[a, b]].dropna()
        diff = w[a] - w[b]
        fd = diff.groupby([fold_of[s] for s in diff.index]).mean()
        import inference as I
        rows.append(dict(dataset=ds, cond=c, n=len(w), diff=diff.mean(), ahead=int((fd > 0).sum()),
                         behind=int((fd < 0).sum()), p=R.pratt(diff),
                         **I.fold_tests(diff.values, [fold_of[s] for s in diff.index])))
    return pd.DataFrame(rows)


def table(test, sel, core):
    rows = [(ROW % a, r"$\alpha = %s$%s" % (("%.2f" % (a / 100)).rstrip("0").rstrip("."),
                                              " (ML-DSTA scoring)" if a == 0 else "")) for a in ALPHAS]
    rows += [("mldsta_aa", r"$\alpha$ chosen on validation")]      # every baseline: reply_actaware_all.py
    d = pd.concat([test, sel], ignore_index=True)
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Activity-aware identification with the same trained ML-DSTA models: each query is compared "
             r"with the enrolment windows of its inferred activity, mixed with the usual score by $\alpha$. "
             r"Accuracy (\%), mean $\pm$ 95\% CI over test subjects, 5-way, same episodes in every row. D: seen "
             r"distractors; F: unseen distractors, $K{=}15$; $K{=}5$, $K{=}1$: F with fewer enrolment windows. "
             r"Chosen: per fold, the $\alpha$ with the highest validation F. Every baseline: Table "
             r"\ref{tab:actaware_all}.}",
             r"\label{tab:actaware}",
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",      # MDPI: full page width
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{UCI HAR} & \multicolumn{4}{c}{WISDM} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             "Scoring & " + " & ".join(HEADS * 2) + r" \\", r"\midrule"]
    for m, name in rows:
        cells = [name]
        for ds in ("UCI HAR", "WISDM"):
            for c in CONDS:
                mean, h, _ = R.ci(d[(d.dataset == ds) & (d.model == m) & (d.condition == c)].acc)
                cells.append(R.cell(mean, h))
        lines.append(" & ".join(cells) + r" \\")
        if m == ROW % ALPHAS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    test = R.load("act_aware.csv")
    val = pd.read_csv(os.path.join(R.RES, "act_aware_val.csv")).assign(acc=lambda x: x.acc * 100)
    core = R.load_core()
    rows, picks = [], []
    for ds in ("UCI HAR", "WISDM"):
        subjects = sorted(int(s) for s in core[core.dataset == ds].subject.unique())
        for i, fold in enumerate(subject_folds(subjects, 5)):
            a, scores = choose(val, ds, min(fold))
            picks.append(dict(dataset=ds, fold=i + 1, alpha=a / 100,
                              **{"valF_%03d" % k: round(v, 2) for k, v in scores.items()}))
            d = test[(test.dataset == ds) & test.subject.isin(fold) & (test.model == ROW % a)]
            rows.append(d.assign(model="mldsta_aa"))
    sel = pd.concat(rows, ignore_index=True)
    sel.assign(acc=sel.acc / 100).to_csv(os.path.join(R.RES, "act_aware_selected.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print(pd.DataFrame(picks).to_string(index=False))

    print("\ncheck: alpha = 0 minus the reply run's ML-DSTA, per condition (episode noise only)")
    for ds in ("UCI HAR", "WISDM"):
        for c in ("D", "F", "H-gait-k1"):
            a = test[(test.dataset == ds) & (test.model == ROW % 0) & (test.condition == c)].set_index("subject").acc
            b = core[(core.dataset == ds) & (core.model == R.US) & (core.condition == c)].set_index("subject").acc
            j = pd.concat([a, b], axis=1, keys=["new", "old"]).dropna()
            print("  %-8s %-10s n=%2d mean diff %+.2f, max |diff| %.2f" % (ds, c, len(j), (j.new - j.old).mean(),
                                                                         (j.new - j.old).abs().max()))

    print("\nmeans, test subjects")
    allm = pd.concat([test, sel], ignore_index=True)
    print(allm.pivot_table(index="model", columns=["dataset", "condition"], values="acc").round(2).to_string())

    print("\nactivity-aware (chosen alpha) minus alpha = 0, same episodes; Wilcoxon uncorrected")
    both = pd.concat([test[test.model == ROW % 0], sel], ignore_index=True)
    print(pd.concat([paired(both, ds, "mldsta_aa", ROW % 0, CONDS) for ds in ("UCI HAR", "WISDM")],
                    ignore_index=True).round(4).to_string(index=False))

    print("\nactivity-aware against every baseline, Holm over 44 per dataset (activity from the reply run)")
    act = core[(core.model == R.US) & core.condition.isin(["B", "H-har-k1"])].assign(model="mldsta_aa")
    ours = pd.concat([act, sel[sel.condition.isin(R.PRIMARY)]], ignore_index=True)
    R.US = "mldsta_aa"
    comp = pd.concat([R.comparisons(pd.concat([ours, core[core.model != "mldsta_separate"]], ignore_index=True), ds)
                      for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    print(comp[comp.cond.isin(["F", "H-gait-k1"])][["dataset", "cond", "base", "n", "diff", "ahead", "behind", "p",
                                                    "holm", "mark"]].round(4).to_string())
    print(comp.groupby(["dataset", "mark"]).size())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("% Generated by reply_actaware.py. Do not edit by hand.\n")
            f.write(table(test, sel, core) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
