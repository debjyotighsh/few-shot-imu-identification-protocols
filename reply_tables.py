"""LaTeX tables built from the reply run's CSVs.

    python reply_tables.py --out "paper\\revision_tables.tex"

Reads results_audit\\reply_core.csv, reply_restored.csv, reply_groups.csv and reply_variants.csv. Accuracies
are percent, mean and 95% Student-t interval over test subjects. Folds are rebuilt with strict_eval.subject_folds.

A baseline is marked as firmly behind (dagger) or firmly ahead of ML-DSTA (double dagger) when the
Holm-corrected Wilcoxon p over that dataset's primary comparisons is below 0.05 and at least 4 of the 5 folds
agree in direction. Bi-LSTM comes from reply_restored.csv, its re-run after the authors restored it; the earlier
Bi-LSTM fold 1 rows in reply_core.csv are ignored. AMC-CNN, SMO-DNN, Hybrid DL, IDNet and Matching Networks come
from restored_full.csv, with the components the reply run omitted (load_core).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from strict_eval import subject_folds

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_audit")
US = "mldsta_separate"
PRIMARY = ["B", "F", "H-har-k1", "H-gait-k1"]
METHODS = ["mldsta_separate", "mccnngru", "wisnet", "hdl", "blstm", "amccnn", "cnnlstm", "deepconvlstm", "idnet",
           "smodnn", "protonet", "matching"]
NAMES = {
    "mldsta_separate": r"ML-DSTA",
    "mccnngru": r"MC-CNN-GRU \cite{lu2022multichannel}",
    "wisnet": r"WISNet \cite{sharen2024wisnet}",
    "hdl": r"Hybrid DL \cite{subna2025hybrid}",
    "blstm": r"Bi-LSTM \cite{alotaibi2025hybrid}",
    "amccnn": r"AMC-CNN \cite{shi2022human}",
    "cnnlstm": r"CNN-LSTM \cite{mekruksavanich2021biometric}",
    "deepconvlstm": r"DeepConvLSTM \cite{ordonez2016deep}",
    "idnet": r"IDNet \cite{gadaleta2018idnet}",
    "smodnn": r"SMO-DNN \cite{kolkar2023human}",
    "protonet": r"ProtoNet \cite{NIPS2017_cb8da676}",
    "matching": r"Matching Net. \cite{vinyals2016matching}",
}
VARIANTS = [
    ("concat", "mldsta_concat_separate", "Concatenation, no DSTIM"),
    ("temporal", "mldsta_temporal_separate", "Temporal stream only"),
    ("spectral", "mldsta_spectral_separate", "Spectral stream only"),
    ("k1", "mldsta_k1_separate", "One sub-center ($k{=}1$)"),
    ("steps0", "mldsta_steps0_separate", "No inner loop"),
    ("sup", "mldsta_sup", "Supervised loss"),
    ("shared", "mldsta_shared_shared", "One encoder, both tasks"),
    ("nograv", "mldsta_nograv_separate", "No total-accel. channels"),
]


def load(name):
    d = pd.read_csv(os.path.join(RES, name))
    return d[d.condition != "_done"].assign(acc=lambda x: x.acc * 100)


FULL = ("amccnn", "smodnn", "hdl", "idnet", "matching")      # restored in Part A of "Fair baselines"


def load_core(simplified=False):
    """The core comparison: reply_core.csv without its unused Bi-LSTM rows, plus the re-run baselines.

    By the rule fixed in evaluation_protocol.md ("Fair baselines", Part A), the five baselines re-run with their
    omitted components (restored_full.csv) replace the simplified ones; simplified=True keeps those instead.
    """
    core = load("reply_core.csv")
    core = pd.concat([core[core.model != "blstm"], load("reply_restored.csv")], ignore_index=True)
    if simplified:
        return core
    full = load("restored_full.csv")
    core = pd.concat([core[~core.model.isin(FULL)], full.assign(model=full.model.str.replace("_full", ""))],
                     ignore_index=True)
    return matched(core) if os.environ.get("MATCHED_SPLIT") == "1" else core


MATCHED = {"F": ("F-strat", os.path.join(RES, "kaggle_strat_out", "results_audit"), "st_uw_%s.csv"),
           "H-gait-k1": ("H-gait-k1-strat", os.path.join(RES, "strat_h"), "st_h_%s.csv")}
MATCHED_RUNS = {"mldsta": "mldsta_separate", "mccnngru": "mccnngru", "wisnet": "wisnet", "hdl_full": "hdl",
                "blstm": "blstm", "amccnn_full": "amccnn", "cnnlstm": "cnnlstm", "deepconvlstm": "deepconvlstm",
                "idnet_full": "idnet", "smodnn_full": "smodnn", "protonet": "protonet", "matching_full": "matching"}


def matched(core):
    """With MATCHED_SPLIT=1 (evaluation_protocol.md, "Matched splits become primary"): the identification conditions
    F and H-gait-k1 on UCI HAR and WISDM are replaced by their activity-matched versions Fs and Hs, scored from the
    same saved fold models. Every other condition and dataset is unchanged."""
    keep = core[~(core.dataset.isin(["UCI HAR", "WISDM"]) & core.condition.isin(list(MATCHED)))]
    rows = []
    for cond, (strat, folder, pattern) in MATCHED.items():
        for run, model in MATCHED_RUNS.items():
            d = pd.read_csv(os.path.join(folder, pattern % run))
            d = d[d.condition == strat].drop_duplicates(["dataset", "subject", "condition"], keep="last")
            rows.append(d.assign(model=model, condition=cond, acc=d.acc * 100)[keep.columns])
    return pd.concat([keep] + rows, ignore_index=True)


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


def comparisons(core, ds, n_folds=5):
    """ML-DSTA minus each baseline on the primaries: mean, folds ahead, p and Holm p."""
    d = core[core.dataset == ds]
    fold_of = {s: i for i, f in enumerate(subject_folds(sorted(d.subject.unique()), n_folds)) for s in f}
    rows = []
    for c in PRIMARY:
        w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
        for m in METHODS[1:]:
            p = w[[US, m]].dropna()
            diff = p[US] - p[m]
            fd = diff.groupby([fold_of[s] for s in diff.index]).mean()
            import inference as I
            rows.append(dict(dataset=ds, cond=c, base=m, n=len(p), diff=diff.mean(), ahead=int((fd > 0).sum()),
                             behind=int((fd < 0).sum()), folds=len(fd), p=pratt(diff),
                             **I.fold_tests(diff.values, [fold_of[s] for s in diff.index])))
    r = pd.DataFrame(rows)
    r["holm"] = holm(r.p).values
    # descriptive (the former primary rule): Holm-corrected Wilcoxon and at least four of five folds
    r["mark"] = ""
    r.loc[(r.holm < 0.05) & (r["diff"] > 0) & (r.ahead >= r.folds - 1), "mark"] = r"$^{\dagger}$"
    r.loc[(r.holm < 0.05) & (r["diff"] < 0) & (r.behind >= r.folds - 1), "mark"] = r"$^{\ddagger}$"
    # inferential (evaluation_protocol.md, "Change of inferential basis"): mixed model, Holm over the same family,
    # and the Bayesian test's equivalence
    import inference as I
    r = I.holm_mixed(r, ["dataset"])
    r["verdict"] = [I.verdict(h, mu, pe) for h, mu, pe in zip(r.mixed_holm, r.mixed_mu, r.p_equiv)]
    r["mark_est"] = r.verdict.map(I.mark)
    return r


def cell(m, h, bold=False, mark=""):
    if np.isnan(m):
        return "--"
    s = "%.1f$\\pm$%.1f" % (m, h)
    return ("\\textbf{%s}" % s if bold else s) + mark


def main_table(core, comp):
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Main comparison under 5-fold subject-independent evaluation, accuracy (\%), mean $\pm$ 95\% "
             r"CI over test subjects. B: activity recognition, 6-way 5-shot. F: identification of an unseen subject "
             r"against four unseen distractors, 5-way 15-shot (chance 20\%). H: the same tasks with one example per "
             r"class. Support and query windows never overlap. The best mean per column is in bold. $^{\dagger}$: "
             r"ML-DSTA is ahead of this baseline and $^{\ddagger}$: this baseline is ahead of ML-DSTA, in both cases "
             r"with Holm-corrected Wilcoxon $p<0.05$ over the " + str(len(PRIMARY) * (len(METHODS) - 1)) +
             r" primary comparisons of the dataset and at least four of the five folds in the same direction.}",
             r"\label{tab:main_rev}",
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{UCI HAR (30 subjects)} & \multicolumn{4}{c}{WISDM (36 subjects; 34 in activity recognition)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Method & B: HAR & F: ID & H: HAR, $K{=}1$ & H: ID, $K{=}1$ & B: HAR & F: ID & H: HAR, $K{=}1$ & H: ID, $K{=}1$ \\",
             r"\midrule"]
    stats = {}
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        for c in PRIMARY:
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            stats[ds, c] = {m: ci(w[m]) if m in w else (np.nan, np.nan, 0) for m in METHODS}
    for m in METHODS:
        row = [NAMES[m]]
        for ds in ("UCI HAR", "WISDM"):
            for c in PRIMARY:
                mean, h, _ = stats[ds, c][m]
                best = max(v[0] for v in stats[ds, c].values())
                mk = "" if m == US else comp.query("dataset == @ds and cond == @c and base == @m").mark.iloc[0]
                row.append(cell(mean, h, abs(mean - best) < 1e-9, mk))
        lines.append(" & ".join(row) + r" \\")
        if m == US:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def common_rows(core, conds):
    """Keeps, per dataset, the rows of conds only for subjects that have every one of them for every method,
    so that those columns are compared on the same people (Walk and Walk->other, evaluation_protocol.md,
    "Walking controls on common subjects")."""
    keep = []
    for ds, d in core[core.condition.isin(conds)].groupby("dataset"):
        have = d.groupby(["model", "subject"]).condition.nunique()
        full = have[have == len(conds)].reset_index()
        subs = set.intersection(*[set(g.subject) for _, g in full.groupby("model")])
        keep.append(d[d.subject.isin(subs)])
    return pd.concat([core[~core.condition.isin(conds)]] + keep, ignore_index=True)


def means_table(core, conds, heads, caption, label, fmt="%.1f"):
    """Rows dataset x method, columns conditions, means only."""
    cols = len(conds)
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{%s}" % caption, r"\label{%s}" % label,
             r"\begin{tabular}{@{}ll%s@{}}" % ("c" * cols), r"\toprule",
             "Dataset & Method & " + " & ".join(heads) + r" \\", r"\midrule"]
    for k, ds in enumerate(("UCI HAR", "WISDM")):
        d = core[core.dataset == ds]
        piv = d[d.condition.isin(conds)].pivot_table(index="model", columns="condition", values="acc")
        cnt = d[d.condition.isin(conds)].pivot_table(index="model", columns="condition", values="subject",
                                                    aggfunc="nunique")
        for i, m in enumerate(METHODS):
            name = r"\multirow{%d}{*}{%s}" % (len(METHODS), ds) if i == 0 else ""
            vals = []
            for c in conds:
                v = piv.at[m, c] if (m in piv.index and c in piv.columns) else np.nan
                vals.append("--" if np.isnan(v) else fmt % v)
            lines.append(" & ".join([name, NAMES[m].split(" \\cite")[0]] + vals) + r" \\")
        sub = cnt.loc[US] if US in cnt.index else None
        if sub is not None:
            lines.append(r" & \textit{test subjects} & " + " & ".join(
                "%d" % sub[c] if c in sub and not np.isnan(sub[c]) else "0" for c in conds) + r" \\")
        if k == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def groups_table(g):
    order = [("MotionSense", "walking trial"), ("HHAR", "phone model"), ("RealWorld", "body position")]
    meths = ["mldsta_separate", "mccnngru", "protonet"]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\caption{Identification across recording conditions, 3 folds per dataset, accuracy (\%), mean $\pm$ "
             r"95\% CI over test subjects. XG-within: enrolment and queries in the same group (walking trial, phone "
             r"model or body position), on walking, without overlap. XG-cross: enrolment in one group and queries in "
             r"another. $N$: test subjects; way: gallery size, with chance $1/\text{way}$. B and F as in Table "
             r"\ref{tab:main_rev}.}",
             r"\label{tab:groups_rev}",
             r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Dataset & Method & B: HAR & F: ID & XG-within & XG-cross \\", r"\midrule"]
    for k, (ds, grp) in enumerate(order):
        d = g[g.dataset == ds]
        n = d.subject.nunique()
        way = min(5, -(-n // 3))       # the smallest fold's test subjects, at most 5 identities
        for i, m in enumerate(meths):
            name = r"\multirow{3}{*}{\shortstack[l]{%s\\%s\\$N{=}%d$, %d-way}}" % (
                ds, grp, n, way) if i == 0 else ""
            vals = []
            for c in ("B", "F", "XG-within", "XG-cross"):
                mean, h, _ = ci(d[(d.model == m) & (d.condition == c)].acc)
                vals.append(cell(mean, h))
            lines.append(" & ".join([name, NAMES[m].split(" \\cite")[0]] + vals) + r" \\")
        if k < len(order) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def variants_table(v, core):
    full = core[core.model == US]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Ablation on the first two of the five folds (12 UCI HAR and 15 WISDM test subjects), each "
             r"variant retrained and compared with full ML-DSTA on the same subjects and episodes. The first row is "
             r"full ML-DSTA's accuracy (\%) on these subjects; the others are the variant minus full ML-DSTA, in "
             r"points. $^{*}$: Wilcoxon $p<0.01$, uncorrected. With two folds, these show direction and size, not "
             r"significance in any strict sense.}",
             r"\label{tab:ablation_rev}",
             r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{UCI HAR} & \multicolumn{2}{c}{WISDM} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Variant & B: HAR & F: ID & B: HAR & F: ID \\", r"\midrule"]
    subs = {ds: sorted(v[v.dataset == ds].subject.unique()) for ds in ("UCI HAR", "WISDM")}
    row = ["Full ML-DSTA"]
    for ds in ("UCI HAR", "WISDM"):
        for c in ("B", "F"):
            mean, h, _ = ci(full[(full.dataset == ds) & (full.condition == c) & full.subject.isin(subs[ds])].acc)
            row.append(cell(mean, h))
    lines += [" & ".join(row) + r" \\", r"\midrule"]
    out = []
    for tag, model, label in VARIANTS:
        row = [label]
        for ds in ("UCI HAR", "WISDM"):
            for c in ("B", "F"):
                a = v[(v.dataset == ds) & (v.condition == c) & (v.model == model)].set_index("subject").acc
                b = full[(full.dataset == ds) & (full.condition == c)].set_index("subject").acc
                j = pd.concat([a, b], axis=1, keys=["v", "f"]).dropna()
                if not len(j):
                    row.append("--")
                    continue
                diff = j.v - j.f
                p = pratt(diff)
                out.append(dict(variant=tag, dataset=ds, cond=c, n=len(j), diff=diff.mean(), p=p))
                row.append("%+.1f%s" % (diff.mean(), "$^{*}$" if p < 0.01 else ""))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines), pd.DataFrame(out)


def selected_table(core):
    """ML-DSTA with its configuration chosen per fold on validation subjects (reply_select.py), beside the
    reported ML-DSTA and the two strongest baselines."""
    sel = load("reply_selected.csv")
    d = pd.concat([core, sel], ignore_index=True)
    rows = [("mldsta_separate", "ML-DSTA"), ("mldsta_selected", "ML-DSTA (selected)"),
            ("mccnngru", NAMES["mccnngru"]), ("amccnn", NAMES["amccnn"])]
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{ML-DSTA with its fusion (DSTIM or concatenation) and number of sub-centers (1 or 2) chosen "
             r"separately for each fold and each encoder on that fold's validation subjects, beside the reported "
             r"ML-DSTA and the two strongest baselines. Accuracy (\%), mean $\pm$ 95\% CI over test subjects; "
             r"conditions as in Table \ref{tab:main_rev}.}",
             r"\label{tab:selected_rev}",
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{UCI HAR} & \multicolumn{4}{c}{WISDM} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Method & B: HAR & F: ID & H: HAR, $K{=}1$ & H: ID, $K{=}1$ & B: HAR & F: ID & H: HAR, $K{=}1$ & H: ID, $K{=}1$ \\",
             r"\midrule"]
    for m, name in rows:
        cells = [name]
        for ds in ("UCI HAR", "WISDM"):
            for c in PRIMARY:
                mean, h, _ = ci(d[(d.dataset == ds) & (d.model == m) & (d.condition == c)].acc)
                cells.append(cell(mean, h))
        lines.append(" & ".join(cells) + r" \\")
        if m == "mldsta_selected":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def steps_table(core):
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{ML-DSTA identification (condition F, \%) with 0, 1, 5 and 10 test-time inner-loop steps, "
             r"using the same trained models; 5 is the setting used everywhere else.}",
             r"\label{tab:steps_rev}",
             r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Dataset & 0 & 1 & 5 & 10 \\", r"\midrule"]
    for ds in ("UCI HAR", "WISDM"):
        d = core[(core.dataset == ds) & (core.model == US)]
        vals = [cell(*ci(d[d.condition == c].acc)[:2]) for c in ("F-steps0", "F-steps1", "F", "F-steps10")]
        lines.append(" & ".join([ds] + vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    core, groups, variants = load_core(), load("reply_groups.csv"), load("reply_variants.csv")
    comp = pd.concat([comparisons(core, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    abl, abl_stats = variants_table(variants, core)
    parts = [
        "% Generated by reply_tables.py from results_audit\\reply_*.csv. Do not edit by hand.",
        main_table(core, comp),
        means_table(core, ["A", "B", "C", "D", "F"],
                    ["A: HAR, overlap", "B: HAR", "C: ID, seen, overlap", "D: ID, seen", "F: ID, unseen"],
                    r"Effect of the evaluation protocol, accuracy (\%), mean over test subjects. A and C use the "
                    r"random support/query split of the first submission, in which neighbouring windows that share "
                    r"half their samples can fall on both sides; B, D and F do not. C and D use distractors seen in "
                    r"training, as in the first submission; F uses unseen distractors.",
                    "tab:protocol_rev"),
        means_table(common_rows(core, ["C-walk", "C-walk-other"]),
                    ["C-static", "C-walk", "C-walk-other", "C-gal3", "F", "C-gal6", "V-eer", "V-tar1"],
                    ["Static", "Walk", "Walk$\\to$other", "3-way", "5-way (F)", "6-way", "EER$\\downarrow$",
                     "TAR@1\\%"],
                    r"What identification depends on, mean over test subjects (\%). Static: identification on "
                    r"sitting and standing (and lying on UCI HAR) windows, 5-way. Walk: enrolment and queries on "
                    r"walking. Walk$\to$other: enrolment on walking, queries on the other dynamic activities; both "
                    r"columns use the same test subjects, those with enough walking windows for Walk. 3-, 5- "
                    r"and 6-way: galleries of unseen identities. EER and TAR@1\%: verification by cosine similarity "
                    r"to the enrolment mean, without adaptation, against impostors from the other test subjects "
                    r"(lower EER is better). The last row gives the number of test subjects with enough data for "
                    r"each test.",
                    "tab:controls_rev"),
        means_table(core, ["B", "B-noise", "B-drop", "F", "F-noise", "F-drop"],
                    ["B", "B, noise", "B, drop", "F", "F, noise", "F, drop"],
                    r"Robustness of activity recognition (B) and identification (F) to corrupted query windows, "
                    r"mean over test subjects (\%). Noise: Gaussian noise of 0.2 channel standard deviations. Drop: "
                    r"a random third of the channels replaced by the channel mean. Levels were fixed before any run.",
                    "tab:robust_rev"),
        groups_table(groups),
        abl,
        steps_table(core),
        selected_table(core),
    ]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(comp.round(4).to_string())
    print(abl_stats.round(4).to_string())
    print("wrote", args.out)
