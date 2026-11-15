"""Part B of "Fair baselines" (evaluation_protocol.md): the activity-aware rule for every baseline.

    python reply_actaware_all.py --out "paper\\table_actaware_all.tex"

Reads results_audit\\actaware_all.csv and actaware_all_val.csv (strict_eval.py --act-aware on the baselines),
act_aware_selected.csv (ML-DSTA, reply_actaware.py) and the main-table rows (reply_tables.load_core, with Part A's
restored rows from restored_full.csv). Per baseline and fold, alpha is the one with the best validation F, ties to
the smaller, the rule used for ML-DSTA. Writes results_audit\\actaware_all_selected.csv and prints:
  * the check of alpha = 0 against each method's own score (exact for models reused from Part A, training noise
    only for the baselines retrained here);
  * each method's chosen alpha against its own alpha = 0, paired, uncorrected;
  * activity-aware ML-DSTA against every activity-aware baseline, Holm over 44 per dataset as in the main table.
"""
import argparse
import os

import numpy as np
import pandas as pd

import reply_actaware as RA
import reply_tables as R
from strict_eval import subject_folds

# main-table name -> row prefix in actaware_all.csv
BASE = {"mccnngru": "mccnngru", "wisnet": "wisnet", "hdl": "hdl_full", "blstm": "blstm", "amccnn": "amccnn_full",
        "cnnlstm": "cnnlstm", "deepconvlstm": "deepconvlstm", "idnet": "idnet_full", "smodnn": "smodnn_full",
        "protonet": "protonet", "matching": "matching_full"}
REUSED = ("hdl", "amccnn", "idnet", "smodnn", "matching")      # models saved by Part A


def choose(val, ds, prefix, key):
    scores = {}
    for a in RA.ALPHAS:
        v = val[(val.dataset == ds) & (val.model == "%s_aa%03d@%d" % (prefix, a, key)) & (val.condition == "VAL-F")]
        scores[a] = v.groupby("subject").acc.last().mean() if len(v) else np.nan
    if all(np.isnan(list(scores.values()))):
        return None, scores
    best = np.nanmax(list(scores.values()))
    return min(a for a in RA.ALPHAS if np.isclose(scores[a], best)), scores


def table(own, ruled, gains, comp):
    """Every method with its own scoring and with the activity-aware rule, F and H-gait-k5 per dataset.

    own and ruled are rows named by the main table's method names. gains holds the paired tests of the rule
    (chosen alpha against alpha = 0) and comp the Holm comparisons of ML-DSTA with every baseline, both ruled."""
    conds = ["F", "H-gait-k5"]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Activity-aware identification for every method, accuracy (\%), mean over test subjects. "
             r"Own: the method's own scoring, with the time-halves split (F as in Table \ref{tab:shift}); Rule: the activity-aware rule in the "
             r"method's own embedding and scoring head, $\alpha$ chosen per fold on validation subjects, same "
             r"models and episodes. F: unseen distractors, $K{=}15$; $K{=}5$: five enrolment windows. $^{*}$: gain "
             r"of the rule over own scoring, mixed-model $p<0.05$ (uncorrected) and not practically equivalent. No "
             r"difference between ML-DSTA and a baseline under the rule is established (Holm over the 44 primary "
             r"comparisons).}",
             r"\label{tab:actaware_all}",
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{UCI HAR} & \multicolumn{4}{c}{WISDM} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r" & \multicolumn{2}{c}{F: ID} & \multicolumn{2}{c}{$K{=}5$} & \multicolumn{2}{c}{F: ID} & "
             r"\multicolumn{2}{c}{$K{=}5$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Method & Own & Rule & Own & Rule & Own & Rule & Own & Rule \\", r"\midrule"]
    for m in ["mldsta"] + list(BASE):
        cells = ["ML-DSTA" if m == "mldsta" else R.NAMES[m]]
        for ds in ("UCI HAR", "WISDM"):
            for c in conds:
                a = own[(own.dataset == ds) & (own.model == m) & (own.condition == c)].acc.mean()
                b = ruled[(ruled.dataset == ds) & (ruled.model == m) & (ruled.condition == c)].acc.mean()
                g = gains.query("dataset == @ds and cond == @c and base == @m")
                # the rule against the method's own scoring: established by the mixed model (uncorrected, as
                # before) and not practically equivalent (inference.py)
                star = "$^{*}$" if len(g) and g.mixed_p.iloc[0] < 0.05 and g.p_equiv.iloc[0] <= 0.95 else ""
                mk = "" if m == "mldsta" or c != "F" else comp.query("dataset == @ds and cond == @c and base == @m").mark_est.iloc[0]
                cells += ["%.1f" % a, "%.1f%s%s" % (b, star, mk)]
        lines.append(" & ".join(cells) + r" \\")
        if m == "mldsta":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="write the table of every method with and without the rule here")
    args = ap.parse_args()
    test = R.load("actaware_all.csv")
    val = pd.read_csv(os.path.join(R.RES, "actaware_all_val.csv")).assign(acc=lambda x: x.acc * 100)
    core = R.load_core()      # with Part A's restored baselines
    rows, picks = [], []
    for ds in ("UCI HAR", "WISDM"):
        subjects = sorted(int(s) for s in core[core.dataset == ds].subject.unique())
        for i, fold in enumerate(subject_folds(subjects, 5)):
            for base, prefix in BASE.items():
                a, scores = choose(val, ds, prefix, min(fold))
                if a is None:
                    continue
                picks.append(dict(dataset=ds, fold=i + 1, base=base, alpha=a / 100))
                d = test[(test.dataset == ds) & test.subject.isin(fold) & (test.model == "%s_aa%03d" % (prefix, a))]
                rows.append(d.assign(model=base + "_aa"))
    sel = pd.concat(rows, ignore_index=True)
    sel.assign(acc=sel.acc / 100).to_csv(os.path.join(R.RES, "actaware_all_selected.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    print(pd.DataFrame(picks).pivot_table(index="base", columns=["dataset", "fold"], values="alpha").to_string())

    print("\ncheck: alpha = 0 minus the method's own score (reused models: should be 0; retrained: training noise)")
    for base, prefix in BASE.items():
        for ds in ("UCI HAR", "WISDM"):
            for c in ("D", "F", "H-gait-k1"):
                a = test[(test.dataset == ds) & (test.model == prefix + "_aa000") & (test.condition == c)]
                b = core[(core.dataset == ds) & (core.model == base) & (core.condition == c)]
                j = pd.concat([a.set_index("subject").acc, b.set_index("subject").acc], axis=1, keys=["new", "old"]).dropna()
                if len(j):
                    print("  %-12s %-8s %-10s n=%2d mean diff %+.3f, max |diff| %.3f" % (
                        base, ds, c, len(j), (j.new - j.old).mean(), (j.new - j.old).abs().max()))

    print("\nchosen alpha minus alpha = 0, same episodes; Wilcoxon uncorrected")
    out = []
    for base, prefix in BASE.items():
        both = pd.concat([test[test.model == prefix + "_aa000"], sel[sel.model == base + "_aa"]], ignore_index=True)
        for ds in ("UCI HAR", "WISDM"):
            if (both.dataset == ds).any():
                out.append(RA.paired(both, ds, base + "_aa", prefix + "_aa000", RA.CONDS).assign(base=base))
    mine = R.load("act_aware_selected.csv")
    mine0 = R.load("act_aware.csv").query("model == 'mldsta_aa000_separate'")
    for ds in ("UCI HAR", "WISDM"):
        out.append(RA.paired(pd.concat([mine0, mine], ignore_index=True), ds, "mldsta_aa", "mldsta_aa000_separate",
                             RA.CONDS).assign(base="mldsta"))
    gains = pd.concat(out, ignore_index=True)
    print(gains.round(4).to_string(index=False))

    if not mine.empty:
        print("\nactivity-aware ML-DSTA against every activity-aware baseline, Holm over 44 per dataset")
        act = core[core.condition.isin(["B", "H-har-k1"])]
        act = act.assign(model=act.model.map({R.US: "mldsta_aa", **{b: b for b in BASE}}))
        gait = pd.concat([mine, sel.assign(model=sel.model.str[:-3])], ignore_index=True)
        R.US = "mldsta_aa"
        data = pd.concat([act.dropna(subset=["model"]), gait[gait.condition.isin(R.PRIMARY)]], ignore_index=True)
        comp = pd.concat([R.comparisons(data, ds) for ds in ("UCI HAR", "WISDM") if (sel.dataset == ds).any()],
                         ignore_index=True)
        comp.to_csv(os.path.join(R.RES, "actaware_all_holm.csv"), index=False)
        print(comp[["dataset", "cond", "base", "n", "diff", "ahead", "behind", "holm", "mark"]].round(4).to_string())
        print(comp.groupby(["dataset", "mark"]).size())
        if args.out:
            inv = {v: k for k, v in BASE.items()}
            own = pd.concat([mine0.assign(model="mldsta"),
                             test[test.model.str.endswith("_aa000")].assign(model=lambda x: x.model.str[:-6].map(inv))])
            ruled = pd.concat([mine.assign(model="mldsta"), sel.assign(model=sel.model.str[:-3])])
            with open(args.out, "w", encoding="utf-8") as f:
                f.write("% Generated by reply_actaware_all.py. Do not edit by hand.\n")
                f.write(table(own, ruled, gains, comp) + "\n")
            print("wrote", args.out)


if __name__ == "__main__":
    main()
