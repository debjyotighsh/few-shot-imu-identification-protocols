"""Supplementary tables for the R1-R9 revision experiments, generated from the revision CSVs.
Writes LaTeX table fragments into the output folder and prints the values quoted in the text."""
import io, itertools, os, sys
from contextlib import redirect_stdout
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
import rev_analysis as RA, reply_tables as R, head_analysis as H

OUT = sys.argv[1]
A = os.path.join(ROOT, "rev_kaggle_results", "analysis")
rd = lambda f: pd.read_csv(os.path.join(A, f))
ORDER = ["MDST-Net", "MC-CNN-GRU", "WISNet", "Hybrid DL", "Bi-LSTM", "AMC-CNN", "CNN-LSTM", "DeepConvLSTM",
         "IDNet", "SMO-DNN", "ProtoNet", "Matching Net."]
KEY = {"mldsta_separate": "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL",
       "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
       "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
EST = "$^{*}$"


def f1(v):
    s = "%.1f" % v
    return "0.0" if s == "-0.0" else s


def sg(v):
    s = "%+.1f" % v
    return "0.0" if s in ("+0.0", "-0.0") else s


def ci(r):
    return "%s [%s, %s]" % (sg(r["diff"]), sg(r.lo), sg(r.hi))


def write(name, s):
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write(s)


def tab(label, caption, colspec, head, body, size="\\scriptsize", sep="3pt", wide=False):
    s = "\\begin{table}[H]\n\\centering\n%s\n\\setlength{\\tabcolsep}{%s}\n\\caption{%s}\n\\label{%s}\n" % (
        size, sep, caption, label)
    if wide:
        s += "\\begin{adjustwidth}{-\\extralength}{0cm}\n\\centering\n"
    s += "\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n" % (colspec, head, body)
    if wide:
        s += "\\end{adjustwidth}\n"
    return s + "\\end{table}\n"


def blocks(parts):
    return "\n\\midrule\n".join(parts)


# ---------------------------------------------------------------- time-halves controls
m2 = rd("rev_r2_means.csv").set_index(["dataset", "model"])
st8 = rd("rev_r8_static.csv")
print("r8 conditions", st8.condition.unique(), st8.groupby(["dataset", "condition"]).n.agg(["min", "max"]).to_dict())
parts = []
for ds in ("UCI HAR", "WISDM"):
    rows = []
    for i, m in enumerate(ORDER):
        r = m2.loc[(ds, m)]
        lead = "\\multirow{12}{*}{%s} & " % ds if i == 0 else " & "
        rows.append(lead + "%s & %s & %s & %s & %s & %s \\\\" % (
            m, f1(r["C-static"]), f1(r["C-gal3"]), f1(r["C-gal6"]), f1(r["V-eer"]), f1(r["V-tar1"])))
    parts.append("\n".join(rows))
body = blocks(parts)
write("t_controls_halves", tab(
    "tab:controls_halves",
    "Controls of Table \\ref{M-tab:controls_rev} with the time-halves split, mean over test subjects (\\%). "
    "Static: 5-way; 3-, 6-way: galleries of unseen identities (the 5-way gallery is F in Table \\ref{tab:shift}); "
    "EER, TAR@1\\%: verification as in Table \\ref{M-tab:controls_rev}. Re-scored from the saved fold models in the "
    "revision run; MDST-Net's test-time adaptation is not bit-reproducible. On WISDM, static postures are scored "
    "for the five test subjects with enough static windows in both halves.",
    "@{}llccccc@{}", "Dataset & Method & Static & 3-way & 6-way & EER$\\downarrow$ & TAR@1\\% \\\\", body))
for ds in ("UCI HAR", "WISDM"):
    x = m2.loc[ds]
    print(ds, "static halves %.1f-%.1f matched %.1f-%.1f" % (x["C-static"].min(), x["C-static"].max(),
                                                          x["C-static-strat"].min(), x["C-static-strat"].max()))
    for a, b in (("C-gal3-strat", "C-gal3"), ("C-gal6-strat", "C-gal6"), ("V-eer", "V-eer-strat"),
                 ("V-tar1-strat", "V-tar1")):
        d = x[a] - x[b]
        print("   %s - %s: median %.1f, range %.1f..%.1f" % (a, b, d.median(), d.min(), d.max()))

# ---------------------------------------------------------------- held-out differences
r1 = rd("rev_r1_differences.csv")
NAMES1 = ["memorisation, random (C-tr - C-ho)", "memorisation, matched (D-tr-strat - D-ho-strat)",
          "familiarity, random (C-ho - E-ho)", "familiarity, matched (D-ho-strat - F-ho-strat)",
          "closed set, random (CS-ho - E-ho)", "closed set (CS-ho-strat - F-ho-strat)",
          "full protocol effect, retrained (C - F-strat)"]
r1i = r1.set_index(["dataset", "model", "name"])
parts = []
for ds in ("UCI HAR", "WISDM"):
    rows = []
    for i, m in enumerate(ORDER):
        cells = []
        for n in NAMES1:
            r = r1i.loc[(ds, m, n)]
            cells.append("%s%s %d/%d" % (sg(r["diff"]), EST if r.established else "", r.ahead, r.folds))
        lead = "\\multirow{12}{*}{%s} & " % ds if i == 0 else " & "
        rows.append(lead + m + " & " + " & ".join(cells) + " \\\\")
    parts.append("\n".join(rows))
head = (" & & \\multicolumn{2}{c}{Memorization} & \\multicolumn{2}{c}{Familiarity} & \\multicolumn{2}{c}{Seen target} & Protocol \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-9}\n"
        "Dataset & Method & C$^\\text{tr}-$C$^\\text{ho}$ & D$_\\text{s}^\\text{tr}-$D$_\\text{s}^\\text{ho}$ & "
        "C$^\\text{ho}-$E$^\\text{ho}$ & D$_\\text{s}^\\text{ho}-$F$_\\text{s}^\\text{ho}$ & "
        "T$^\\text{ho}-$E$^\\text{ho}$ & T$_\\text{s}^\\text{ho}-$F$_\\text{s}^\\text{ho}$ & C $-$ F$_\\text{s}$ \\\\")
write("t_ho_diff", tab(
    "tab:ho_diff",
    "Held-out blocks: differences between the cells of Table \\ref{M-tab:ho}, in points, mean over test subjects, "
    "with the number of folds in which the difference is positive. $^{*}$: established (mixed model with fold as "
    "random intercept, Holm over the twelve methods within each dataset and difference, and practical equivalence "
    "not decided by the Bayesian correlated $t$-test). Memorization: familiar distractors on trained windows against "
    "their withheld block; familiarity: familiar against unseen distractors, both on withheld blocks; seen target: a "
    "training subject as target, against the strict block cell; protocol: conventional against strict scoring over "
    "the full recording, on the retrained models.",
    "@{}ll*{7}{c}@{}", head, blocks(parts), sep="2pt", wide=True))
for n in NAMES1:
    for ds in ("UCI HAR", "WISDM"):
        g = r1[(r1.dataset == ds) & (r1.name == n)]
        print("R1 %-50s %-8s median %+.1f range %+.1f..%+.1f est %d: %s" % (
            n, ds, g["diff"].median(), g["diff"].min(), g["diff"].max(), g.established.sum(),
            ", ".join("%s %+.1f" % (a, b) for a, b in zip(g[g.established].model, g[g.established]["diff"]))))

# ---------------------------------------------------------------- walk per query activity
m3 = rd("rev_r3_means.csv").set_index(["dataset", "model"])
r3 = rd("rev_r3_differences.csv").set_index(["dataset", "model", "name"])
parts = []
for ds in ("UCI HAR", "WISDM"):
    rows = []
    for i, m in enumerate(ORDER):
        x = m3.loc[(ds, m)]
        w = r3.loc[(ds, m, "walking - other (paired)")]
        if ds == "UCI HAR":
            q = ["--", f1(x["C-walk-q1-p"]), f1(x["C-walk-q2-p"])]
            js = "--"
        else:
            q = [f1(x["C-walk-q1-p"]), f1(x["C-walk-q2-p"]), f1(x["C-walk-q3-p"])]
            j = r3.loc[(ds, m, "jogging - stairs (paired, WISDM)")]
            js = "%s%s %d/%d" % (ci(j), EST if j.established else "", j.ahead, j.folds)
        lead = "\\multirow{12}{*}{%s} & " % ds if i == 0 else " & "
        rows.append(lead + "%s & %s & %s & %s & %s%s %d/%d & %s \\\\" % (
            m, f1(x["C-walk-p"]), f1(x["C-walk-other-p"]), " & ".join(q), ci(w), EST if w.established else "",
            w.ahead, w.folds, js))
    parts.append("\n".join(rows))
head = ("Dataset & Method & Walk & Other & Jogging & Upstairs & Downstairs & Walk $-$ other & Jogging $-$ stairs \\\\")
write("t_walk_query", tab(
    "tab:walk_query",
    "Walk$\\to$other by query activity, identification accuracy (\\%), mean over test subjects, 5-way, enrolment "
    "from the first half of each identity's walking windows (the same enrolment for every column). Walk, Other: as in "
    "Table \\ref{M-tab:controls_rev}; Jogging, Upstairs, Downstairs: queries from that activity only, for the "
    "test subjects with enough windows of it. Differences in points [95\\% hierarchical bootstrap interval], with "
    "the folds in which they are positive; $^{*}$: established as in Table \\ref{tab:ho_diff}. Jogging $-$ stairs: "
    "the 25 WISDM test subjects with jogging and both stair activities, stairs being the mean of upstairs and "
    "downstairs. UCI HAR has no jogging.",
    "@{}ll*{5}{c}cc@{}", head, blocks(parts), sep="2pt", wide=True))

# ---------------------------------------------------------------- SGRD-390 fold 1
t4 = pd.read_csv(os.path.join(A, "rev_r4_fold1.csv"), header=[0, 1], index_col=0)
C4 = ["S-5", "S-5-k1", "S-50", "S-20", "S-conv", "S-eer"]
rows = []
for k in ORDER:
    key = [a for a, b in KEY.items() if b == k][0]
    x = t4.loc[key]
    rows.append(k + " & " + " & ".join("%s & %s" % (f1(x[("laptop", c)]), f1(x[("kaggle", c)])) for c in C4) + " \\\\")
head = ("& \\multicolumn{2}{c}{S-5} & \\multicolumn{2}{c}{S-5, $K{=}1$} & \\multicolumn{2}{c}{S-50} & "
        "\\multicolumn{2}{c}{S-20} & \\multicolumn{2}{c}{S-conv} & \\multicolumn{2}{c}{S-eer$\\downarrow$} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}\n"
        "Method" + " & Laptop & Kaggle" * 6 + " \\\\")
write("t_fold1", tab(
    "tab:fold1",
    "SGRD-390 fold 1 (78 test subjects), the laptop run and the Kaggle rerun, mean over test subjects (\\%; EER in "
    "\\%, lower is better). Same test subjects, episodes and training seed; the rerun used the library versions of "
    "folds 2 to 5. Table \\ref{M-tab:sgrd} reports the Kaggle run. S-conv: test subjects with enough windows.",
    "@{}l*{12}{c}@{}", head, "\n".join(rows), sep="2.5pt", wide=True))
ch = t4["change"]
ch.index = [KEY[i] for i in ch.index]
print("fold-1 change (Kaggle - laptop):\n", ch[["S-5", "S-5-k1", "S-50"]].round(1).to_string())

# ---------------------------------------------------------------- all pairs
r6 = rd("rev_r6_all_pairs.csv")
r6 = r6[r6.dataset != "SGRD-390"]
with redirect_stdout(io.StringIO()):
    a, done = RA.load(os.path.join(ROOT, "rev_kaggle_results")); a = RA.add_folds(a, done)
k = a[a.run.str.startswith("rv_sg1_")].copy(); k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
rep = pd.read_csv(os.path.join(R.RES, "sgrd_all.csv")).assign(acc=lambda x: x.acc * 100)
new = pd.concat([rep[rep.fold != 1], k.assign(fold=1)[rep.columns]], ignore_index=True)
out = []
for c in ("S-5", "S-5-k1", "S-50"):
    g = new[new.condition == c]
    w = g.pivot_table(index="subject", columns="model", values="acc")
    f = g.groupby("subject").fold.first()
    for x, y in itertools.combinations(sorted(w.columns), 2):
        p = w[[x, y]].dropna()
        hi, lo = (x, y) if p[x].mean() >= p[y].mean() else (y, x)
        g2 = pd.DataFrame(dict(d=(p[hi] - p[lo]).values, fold=f[p.index].values))
        out.append(dict(dataset="SGRD-390", condition=c, better=KEY[hi], worse=KEY[lo], **RA.test(g2)))
sgp = RA.finish(out, ["dataset", "condition"])
sgp.to_csv(os.path.join(OUT, "rev_r6_sgrd_kagglefold1.csv"), index=False)
allp = pd.concat([r6, sgp], ignore_index=True)
CN = {"B": "B", "F": "F$_\\text{s}$", "H-har-k1": "H", "H-gait-k1": "H$_\\text{s}$", "S-5": "S-5",
      "S-5-k1": "S-5, $K{=}1$", "S-50": "S-50"}
cnt = []
for ds, conds in (("UCI HAR", ["B", "F", "H-har-k1", "H-gait-k1"]), ("WISDM", ["B", "F", "H-har-k1", "H-gait-k1"]),
                  ("SGRD-390", ["S-5", "S-5-k1", "S-50"])):
    for c in conds:
        g = allp[(allp.dataset == ds) & (allp.condition == c)]
        assert len(g) == 66, (ds, c, len(g))
        cnt.append((ds, CN[c], int(g.established.sum()), int(((g.ahead == g.folds) | (g.behind == g.folds)).sum())))
        print("all pairs %-8s %-10s established %d" % (ds, c, g.established.sum()))
rows = ["%s & %s & %d & %d \\\\" % x for x in cnt]
est = allp[allp.established & (allp.dataset != "SGRD-390")].copy()
est["ci"] = est.apply(ci, axis=1)
lst = ["%s & %s & %s & %s & %s & %d/%d & %.3f \\\\" % (r.dataset, CN[r.condition], r.better, r.worse, r.ci, r.ahead,
                                                      r.folds, r.holm) for r in est.sort_values(
    ["dataset", "condition", "diff"], ascending=[True, True, False]).itertuples()]
s = tab("tab:allpairs",
        "All 66 pairs of the twelve methods in each primary condition (post hoc). Top: number of pairs established "
        "(mixed model with fold as random intercept, Holm over the 66 pairs of the condition, practical equivalence "
        "not decided) and number of pairs in which one method is ahead in every fold. Bottom: the established pairs "
        "on UCI HAR and WISDM, difference in points [95\\% hierarchical bootstrap interval], folds in which the first "
        "method is ahead and Holm-adjusted $p$. SGRD-390: all five folds on Kaggle; the pairs are given in Table "
        "\\ref{tab:allpairs_sgrd}. F$_\\text{s}$, H$_\\text{s}$: activity-matched split.",
        "@{}llcc@{}", "Dataset & Condition & Established (of 66) & Same sign in every fold \\\\", "\n".join(rows))
s = s.replace("\\end{tabular}\n", "\\end{tabular}\n\n\\vspace{6pt}\n\\begin{tabular}{@{}lllllcc@{}}\n\\toprule\n"
              "Dataset & Condition & Better & Worse & Difference [95\\% CI] & Folds & Holm $p$ \\\\\n\\midrule\n"
              + "\n".join(lst) + "\n\\bottomrule\n\\end{tabular}\n", 1)
write("t_allpairs", s)
# SGRD matrices: row method minus column method, lower triangle
num = {m: i + 1 for i, m in enumerate(ORDER)}
parts = []
for c in ("S-5", "S-5-k1", "S-50"):
    g = sgp[sgp.condition == c]
    look = {}
    for r in g.itertuples():
        look[(r.better, r.worse)] = (r._asdict()["diff"], r.established)
        look[(r.worse, r.better)] = (-r._asdict()["diff"], r.established)
    rows = []
    for i, m in enumerate(ORDER):
        cells = []
        for j, n in enumerate(ORDER[:-1]):
            if j >= i:
                cells.append("")
            else:
                d, e = look[(m, n)]
                cells.append(sg(d) + (EST if e else ""))
        lead = "\\multirow{12}{*}{%s} & " % CN[c] if i == 0 else " & "
        rows.append(lead + "%d %s & " % (num[m], m) + " & ".join(cells) + " \\\\")
    parts.append("\n".join(rows))
head = "Condition & Method & " + " & ".join(str(i) for i in range(1, 12)) + " \\\\"
write("t_allpairs_sgrd", tab(
    "tab:allpairs_sgrd",
    "All pairs of the twelve methods on SGRD-390, all five folds on Kaggle: mean difference over the 390 test "
    "subjects, row method minus column method (numbered as the rows), in points. $^{*}$: established, Holm over "
    "the 66 pairs of each condition (Table \\ref{tab:allpairs}).",
    "@{}ll*{11}{c}@{}", head, blocks(parts), sep="1.8pt", wide=True))

# ---------------------------------------------------------------- WISDM-2019 variants
m5 = rd("rev_r5_means.csv")
VN = [("ref (10 folds, all)", "WISDM-2019, reference: 10 folds, all training subjects, 6 channels"),
      ("a", "WISDM-2019, 5 folds"), ("b", "WISDM-2019, 23 training subjects per fold"),
      ("c", "WISDM-2019, accelerometer and magnitude"), ("WISDM (5 folds)", "WISDM, as reported")]
parts = []
for v, label in VN:
    g = m5[m5.variant == v].set_index("model")
    rows = ["\\multicolumn{7}{@{}l}{\\textit{%s}} \\\\" % label]
    for m in ("MDST-Net", "MC-CNN-GRU", "AMC-CNN"):
        x = g.loc[m]
        rows.append("\\quad %s & %s & %s & %s & %s & %s & %s \\\\" % (
            m, f1(x["C"]), f1(x["E"]), f1(x["D-strat"]), f1(x["F-strat"]), f1(x["C - F-strat"]), f1(x["C - F"])))
    parts.append("\n".join(rows))
    print("R5 %-22s C-Fs %.1f..%.1f  C-F %.1f..%.1f" % (v, g["C - F-strat"].min(), g["C - F-strat"].max(),
                                                       g["C - F"].min(), g["C - F"].max()))
write("t_w19var", tab(
    "tab:w19var",
    "WISDM-2019 with one factor changed at a time, one training seed (seed 0), accuracy (\\%), mean over test "
    "subjects. C, E, D$_\\text{s}$, F$_\\text{s}$: as in Table \\ref{M-tab:decomp}; C $-$ F$_\\text{s}$: cost of the "
    "strict protocol with the activity-matched split; C $-$ F: with the time-halves split. Reference: the seed-0 "
    "runs of the main WISDM-2019 experiment. Five folds: 10 instead of 5 test subjects per fold, 41 training "
    "subjects. 23 training subjects: a random subset of each fold's training subjects, as on WISDM. Accelerometer: "
    "the accelerometer's three axes and its magnitude, WISDM's four channels. WISDM: the five-fold runs of the main "
    "text, for the same three methods.",
    "@{}lcccccc@{}", "Variant and method & C & E & D$_\\text{s}$ & F$_\\text{s}$ & C $-$ F$_\\text{s}$ & C $-$ F \\\\",
    blocks(parts), size="\\footnotesize", sep="4pt"))

# ---------------------------------------------------------------- channel variants
m9 = rd("rev_r9_means.csv").set_index(["dataset", "model", "variant"])
r9 = rd("rev_r9_differences.csv").set_index(["dataset", "model", "name"])
parts = []
for ds in ("UCI HAR", "MotionSense"):
    rows = []
    for m in ("MDST-Net", "MC-CNN-GRU", "AMC-CNN"):
        for v, vl in (("full", "all channels"), ("nograv", "gravity removed"), ("gframe", "gravity-aligned")):
            x = m9.loc[(ds, m, v)]
            if v == "full":
                dB = dF = "--"
            else:
                b = r9.loc[(ds, m, "%s - full, B" % v)]; f = r9.loc[(ds, m, "%s - full, F-strat" % v)]
                dB = "%s%s %d/%d" % (sg(b["diff"]), EST if b.established else "", b.behind, b.folds)
                dF = "%s%s %d/%d" % (sg(f["diff"]), EST if f.established else "", f.behind, f.folds)
            rows.append("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                ds if (m, v) == ("MDST-Net", "full") else "", m if v == "full" else "", vl,
                f1(x["B"]), f1(x["C"]), f1(x["E"]), f1(x["F-strat"]), dB, dF))
    parts.append("\n".join(rows))
    for v in ("nograv", "gframe"):
        for c in ("B", "F-strat"):
            g = r9.loc[ds].xs("%s - full, %s" % (v, c), level="name")
            print("R9 %-11s %-6s %-7s %s" % (ds, v, c, ", ".join("%s %+.1f (%d/%d behind)%s" % (
                mm, r["diff"], r.behind, r.folds, " EST" if r.established else "") for mm, r in g.iterrows())))
write("t_channels", tab(
    "tab:channels",
    "Gravity channels removed, or kept in a gravity-aligned frame (each window rotated so that its mean total "
    "acceleration lies along one axis), one training run per variant, accuracy (\\%), mean over test subjects. B: "
    "activity recognition; C, E, F$_\\text{s}$: as in Table \\ref{M-tab:decomp}. $\\Delta$: variant minus all "
    "channels, in points, with the folds in which it is negative; $^{*}$: established, Holm over the three methods "
    "within each dataset, variant and condition. UCI HAR: 5 folds; MotionSense: 3 folds, tests descriptive.",
    "@{}lllcccccc@{}", "Dataset & Method & Channels & B & C & E & F$_\\text{s}$ & $\\Delta$B & $\\Delta$F$_\\text{s}$ \\\\",
    blocks(parts), sep="2.5pt"))
print("done")
