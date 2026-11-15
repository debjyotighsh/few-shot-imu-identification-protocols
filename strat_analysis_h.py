"""Main comparison with the activity-matched split (evaluation_protocol.md, "Matched splits become primary"). Run once,
after run_laptop_hstrat.py.

  0. Checks of the Hs run: 66 _done and 66 score rows per method, no NaN, ten model loads, nothing trained.
  1. The 44 primary comparisons per dataset (UCI HAR, WISDM) with F -> Fs and H-gait-k1 -> Hs (B, H-har-k1
     unchanged): reply_tables.comparisons under the inferential rule, beside the time-halves version.
  2. The leading-method pairs (top3_pairs.pairs), Holm over 12 per dataset.
  3. The rows of Table 5 (means, 95% CI, best in bold, marks of established differences).

    python strat_analysis_h.py

Writes results_audit\\matched_comparisons.csv, matched_top3.csv and matched_main_rows.tex.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
import strat_analysis as SA

H = os.path.join(R.RES, "strat_h")


def check():
    bad = []
    for run in R.MATCHED_RUNS:
        csv, log = os.path.join(H, "st_h_%s.csv" % run), os.path.join(H, "st_h_%s.log" % run)
        d = pd.read_csv(csv)
        text = open(log, errors="replace").read()
        n_done, n_score = (d.condition == "_done").sum(), (d.condition == "H-gait-k1-strat").sum()
        if n_done != 66 or n_score != 66 or d.acc.isna().any() or text.count("  loaded ") != 10 or "trained in" in text:
            bad.append("%s: done %d, scores %d, NaN %d, loads %d, trained %d" % (
                run, n_done, n_score, d.acc.isna().sum(), text.count("  loaded "), text.count("trained in")))
    if bad:
        raise SystemExit("Hs run incomplete:\n  " + "\n  ".join(bad))
    print("Hs run: 12 methods, 66 subjects each, no NaN, 10 model loads each, nothing trained")


def rows(core, comp):
    stats = {}
    for ds in ("UCI HAR", "WISDM"):
        d = core[core.dataset == ds]
        for c in R.PRIMARY:
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            stats[ds, c] = {m: R.ci(w[m]) for m in R.METHODS}
    out = []
    for m in R.METHODS:
        row = [R.NAMES[m]]
        for ds in ("UCI HAR", "WISDM"):
            for c in R.PRIMARY:
                mean, h, _ = stats[ds, c][m]
                best = max(v[0] for v in stats[ds, c].values())
                mk = "" if m == R.US else comp.query("dataset == @ds and cond == @c and base == @m").mark_est.iloc[0]
                row.append(R.cell(mean, h, abs(mean - best) < 1e-9, mk))
        out.append(" & ".join(row) + r" \\")
        if m == R.US:
            out.append(r"\midrule")
    return "\n".join(out), stats


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    check()
    old = R.load_core()
    os.environ["MATCHED_SPLIT"] = "1"
    new = R.load_core()
    print("subjects (matched):", new[new.condition.isin(["F", "H-gait-k1"])].groupby(["dataset", "condition"]).subject.nunique().to_dict())
    c_old = pd.concat([R.comparisons(old, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    c_new = pd.concat([R.comparisons(new, ds) for ds in ("UCI HAR", "WISDM")], ignore_index=True)
    print("\n== 1. primary comparisons, ML-DSTA minus each baseline")
    for lab, c in (("time-halves", c_old), ("matched", c_new)):
        for ds in ("UCI HAR", "WISDM"):
            x = c[c.dataset == ds]
            print("  %-11s %-7s consistent ahead %2d, behind %2d | established ahead %d, behind %d | equivalent %d | "
                  "Bayesian decided %d" % (lab, ds, (x.mark == r"$^{\dagger}$").sum(), (x.mark == r"$^{\ddagger}$").sum(),
                                           (x.verdict == "ahead").sum(), (x.verdict == "behind").sum(),
                                           (x.verdict == "equivalent").sum(),
                                           ((x.p_better > .95) | (x.p_worse > .95) | (x.p_equiv > .95)).sum()))
    cols = ["dataset", "cond", "base", "diff", "ahead", "behind", "holm", "mark", "mixed_holm", "p_better", "p_equiv",
            "p_worse", "verdict"]
    print(c_new[c_new.cond.isin(["F", "H-gait-k1"])][cols].to_string(index=False, float_format=lambda v: "%.3g" % v))
    t_old, tops_old = SA.leading(old)
    t_new, tops_new = SA.leading(new)
    print("\n== 2. leading-method pairs (Holm over 12 per dataset)")
    for lab, t, tops in (("time-halves", t_old, tops_old), ("matched", t_new, tops_new)):
        print("  %s: consistent %d, established (mixed Holm < 0.05 and not equivalent) %d, equivalent %d" % (
            lab, int(t.firm.astype(bool).sum()), int(((t.mixed_holm < 0.05) & (t.p_equiv <= .95)).sum()),
            int((t.p_equiv > .95).sum())))
        for k, v in tops.items():
            print("    %-24s %s" % (k, ", ".join(v)))
    print(t_new[["dataset", "cond", "better", "worse", "diff", "ahead", "holm", "firm", "mixed_holm", "p_better",
                 "p_equiv", "bayes"]].to_string(index=False, float_format=lambda v: "%.3g" % v))
    body, stats = rows(new, c_new)
    print("\n== 3. Table 5 means (matched F and H-gait-k1)")
    for ds in ("UCI HAR", "WISDM"):
        for c in ("F", "H-gait-k1"):
            m = {k: v[0] for k, v in stats[ds, c].items()}
            print("  %-7s %-9s range %.1f-%.1f | ML-DSTA %.1f | best %s %.1f" % (
                ds, c, min(m.values()), max(m.values()), m[R.US], max(m, key=m.get), max(m.values())))
    c_new.to_csv(os.path.join(R.RES, "matched_comparisons.csv"), index=False)
    t_new.to_csv(os.path.join(R.RES, "matched_top3.csv"), index=False)
    with open(os.path.join(R.RES, "matched_main_rows.tex"), "w", encoding="utf-8") as f:
        f.write(body + "\n")
    print("\nwrote results_audit\\matched_comparisons.csv, matched_top3.csv, matched_main_rows.tex")


if __name__ == "__main__":
    main()
