"""LaTeX tables of the fusion study, from the outputs of fusion_analysis.py (no new computation of differences):

  sensors\\table_ablation5.tex  five-fold ablation and fusion comparison (label tab:ablation_rev)
  sensors\\table_seeds.tex      three training seeds of DSTIM and of concatenation (label tab:seeds)

    python fusion_tables.py --runs results_audit\\kaggle_fusion_s1\\results_audit
"""
import argparse
import os

import pandas as pd

import fusion_analysis as F
import reply_tables as R

OUT = "paper"
COLS = [("UCI HAR", "B"), ("UCI HAR", "F"), ("WISDM", "B"), ("WISDM", "F")]
FUSION_PARAMS = {"concat": "0.5k", "concatmlp": "231k", "gated": "50k", "film": "99k", "noblend": "182k",
                 "noattn": "165k", "nomult": "215k", "nocons": "231k"}
GROUPS = [
    ("Fusion of the two streams", [
        ("concat", "Concatenation"), ("concatmlp", "Concatenation + MLP, parameter-matched"),
        ("gated", "Gated fusion"), ("film", "FiLM fusion, two-way"),
        ("noblend", r"DSTIM without blending ($\boldsymbol{\omega}$)"),
        ("noattn", r"DSTIM without channel attention ($\mathbf{a}_t{=}\mathbf{a}_f{=}1$)"),
        ("nomult", r"DSTIM without interaction term ($\mathbf{W}_m$)"),
        ("nocons", r"DSTIM without consistency loss ($\rho{=}0$)")]),
    ("Streams", [("temporal", "Temporal stream only"), ("spectral", "Spectral stream only")]),
    ("Identification head and training", [
        ("k1", r"One sub-center ($k{=}1$)"), ("steps0", "No inner loop"), ("sup", "Supervised loss"),
        ("shared", "One encoder, both tasks"), ("nograv", "No total-accel. channels")]),
]


def num(v, sign=True):
    if round(v, 1) == 0:
        return "0.0"
    s = ("%+.1f" if sign else "%.1f") % v
    return s.replace("-", "$-$")


def cell(r):
    if r is None:
        return "--"
    import inference as I
    s = num(r["diff"])
    v = I.verdict(r["mixed_holm"], r["diff"], r["p_equiv"])      # the inferential rule (inference.py)
    s += {"ahead": "$^{*}$", "behind": "$^{*}$", "equivalent": r"$^{\approx}$"}.get(v, "")
    return s


def ablation(r):
    get = {(x.dataset, x.condition, x.tag): x for x in r.itertuples()}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Ablation on all five folds (30 UCI HAR and 34--36 WISDM test subjects), each variant "
             r"retrained and scored on the reported ML-DSTA's subjects and episodes. First row: ML-DSTA accuracy "
             r"(\%, mean $\pm$ 95\% CI); other rows: variant minus ML-DSTA, in points. Fusion parameters: between "
             r"the two stream vectors and $\mathbf{z}$ (whole encoder: 483k on UCI HAR and 399k on WISDM with "
             r"DSTIM, 253k and 168k with concatenation). $^{*}$: established difference (Holm over all variants "
             r"and both conditions), none occurs; $^{\approx}$: practically equivalent ($\pm$1 point). Only the "
             r"DSTIM and FiLM variants have the consistency loss, which acts on DSTIM's modulated vectors "
             r"$\mathbf{z}'_t$ and $\mathbf{z}'_f$.}",
             r"\label{tab:ablation_rev}", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{UCI HAR} & \multicolumn{2}{c}{WISDM} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Variant & Fusion param. & B: HAR & F: ID & B: HAR & F: ID \\", r"\midrule"]
    lines.append("Reported ML-DSTA (DSTIM) & 231k & " + " & ".join(REF[k] for k in COLS) + r" \\")
    for title, rows in GROUPS:
        lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{%s}} \\" % title]
        for tag, name in rows:
            fp = FUSION_PARAMS.get(tag, "--" if tag in ("temporal", "spectral") else "231k")
            cells = []
            for d, c in COLS:
                x = get.get((d, c, tag))
                cells.append(cell(x._asdict()) if x is not None else "--")
            lines.append("%s & %s & %s \\\\" % (name, fp, " & ".join(cells)))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    return "\n".join(lines) + "\n"


REF = {}


def seeds_table(a, sd):
    names = {"DSTIM": [R.US, "mldsta_fullseed1_separate", "mldsta_fullseed2_separate"],
             "concat": ["mldsta_concat2_separate", "mldsta_concatseed1_separate", "mldsta_concatseed2_separate"]}
    label = {"DSTIM": "DSTIM", "concat": "Concatenation"}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{The reported ML-DSTA (DSTIM) and concatenation, each trained with three seeds on the same "
             r"folds and scored on the same episodes; accuracy (\%), mean over test subjects; seed 0 is the "
             r"reported model. Spread: standard deviation over seeds of each fold's mean, averaged over folds. "
             r"Gap: concatenation minus DSTIM (three-seed means), with the number of folds in which concatenation "
             r"is ahead.}",
             r"\label{tab:seeds}", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{UCI HAR} & \multicolumn{2}{c}{WISDM} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Fusion & Seed & B: HAR & F: ID & B: HAR & F: ID \\", r"\midrule"]
    means = {}
    for d, c in COLS:
        w = a[(a.dataset == d) & (a.condition == c)].pivot_table(index="subject", columns="model", values="acc")
        for f, ms in names.items():
            for i, m in enumerate(ms):
                means[(f, i, d, c)] = w[m].mean()
    for f in ("DSTIM", "concat"):
        for i in range(3):
            lines.append("%s & %d & %s \\\\" % (label[f] if i == 0 else "", i,
                                                 " & ".join("%.1f" % means[(f, i, d, c)] for d, c in COLS)))
        lines.append(" & Spread & %s \\\\" % " & ".join(
            "%.1f" % sd[(sd.dataset == d) & (sd.condition == c) & (sd.fusion == f)].sd.mean() for d, c in COLS))
        lines.append(r"\midrule")
    gaps = []
    for d, c in COLS:
        g = sd[(sd.dataset == d) & (sd.condition == c)]
        gap = (g[g.fusion == "concat"].set_index("fold").mean3 - g[g.fusion == "DSTIM"].set_index("fold").mean3)
        gaps.append("%s (%d of 5)" % (num(gap.mean()), int((gap > 0).sum())))
    lines.append("Gap & & %s \\\\" % " & ".join(gaps))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    a = F.load_all(args.runs)
    r = pd.read_csv(os.path.join(R.RES, "fusion_study.csv"))
    r["firm"] = r["firm"].fillna("")
    sd = pd.read_csv(os.path.join(R.RES, "fusion_seeds.csv"))
    for d, c in COLS:
        m, h, n = R.ci(a[(a.dataset == d) & (a.condition == c) & (a.model == R.US)].groupby("subject").acc.mean())
        REF[(d, c)] = "%.1f$\\pm$%.1f" % (m, h)
    with open(os.path.join(OUT, "table_ablation5.tex"), "w", encoding="utf-8") as f:
        f.write(ablation(r))
    with open(os.path.join(OUT, "table_seeds.tex"), "w", encoding="utf-8") as f:
        f.write(seeds_table(a, sd))
    print("wrote table_ablation5.tex and table_seeds.tex")


if __name__ == "__main__":
    main()
