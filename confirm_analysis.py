"""Confirmatory stage of the new method study on WISDM-2019, as fixed in evaluation_protocol.md ("New method study,
confirmatory stage on WISDM-2019" and "Confirmatory comparison made precise"). Run once.

Reads results_audit\\kaggle_confirm_out\\results_audit\\cf_*.csv (25 runs). Exact duplicate rows from the resumed
runs are dropped (checked identical before this script was run).

  Primary (condition F, seed-averaged subject means, 10 folds): C1 (MC-CNN-GRU + activity-aware rule, alpha per
  fold and seed on validation subjects) against plain C0 and plain AMC-CNN. Success against a baseline: firm rule
  (Wilcoxon-Pratt, Holm over the two, at least 8 of 10 folds ahead), mixed-model Holm p < 0.05 and Bayesian
  P(better) > 0.95 (ROPE +-1 point). The hypothesis holds only if both pass.
  Secondary: C1 against AMC-CNN with the rule (same tests); D, H-gait-k1, H-gait-k5 (descriptive); every variant's
  means; macro F1, precision and recall; the protocol effect (C, D, F; overlap C - D, distractors D - F) for every
  method from the standard runs.

    python confirm_analysis.py

Writes results_audit\\confirm_*.csv.
"""
import os

import numpy as np
import pandas as pd

import reply_tables as R
from newmodel_analysis import compare, finish
from strict_eval import subject_folds

D = os.path.join(R.RES, "kaggle_confirm_out", "results_audit")
SEEDS = (0, 1, 2)
ALPHAS = (0, 25, 50, 75, 100)
METHODS = {"c0": "C0", "c2": "C2", "c3": "C3", "amc": "AMC-CNN"}
AA_CONDS = ["D", "F", "H-gait-k1", "H-gait-k5"]
STD_CONDS = ["A", "B", "H-har-k1", "C", "D", "F", "H-gait-k1"]
METRICS = ["f1", "precision", "recall"]
KEY = ["dataset", "subject", "model", "condition"]
N_FOLDS = 10


def rd(name):
    d = pd.read_csv(os.path.join(D, name))
    n = int(d.duplicated(KEY).sum())
    d = d.drop_duplicates(KEY, keep="last")
    d = d[d.condition != "_done"].copy()
    for c in ["acc"] + METRICS:
        if c in d:
            d[c] = d[c] * 100
    return d, n


def load():
    test, prf, val, std, stdp, dropped = [], [], [], [], [], {}
    for m in METHODS:
        for s in SEEDS:
            for stem, store in (("cf_aa_%s_s%d" % (m, s), (test, prf, val)), ("cf_std_%s_s%d" % (m, s), (std, stdp))):
                files = [stem + ".csv", stem + "_prf.csv"] + ([stem + "_val.csv"] if stem.startswith("cf_aa") else [])
                for f, lst in zip(files, store):
                    x, n = rd(f)
                    dropped[f] = n
                    lst.append(x.assign(meth=m, seed=s))
    x, _ = rd("cf_mldsta_s0.csv"); std.append(x.assign(meth="mldsta", seed=0))
    x, _ = rd("cf_mldsta_s0_prf.csv"); stdp.append(x.assign(meth="mldsta", seed=0))
    test, prf, val, std, stdp = [pd.concat(v, ignore_index=True) for v in (test, prf, val, std, stdp)]
    for t in (test, prf):
        t["alpha"] = t.model.str.extract(r"_aa(\d{3})$")[0].astype(int)
    ex = val.model.str.extract(r"_aa(\d{3})@(\d+)$").astype(int)
    val["alpha"], val["key"] = ex[0], ex[1]
    return test, prf, val, std, stdp, {k: v for k, v in dropped.items() if v}


def folds(subjects):
    fl = subject_folds(sorted(subjects), N_FOLDS)
    return {s: i + 1 for i, f in enumerate(fl) for s in f}, [min(f) for f in fl]


def ruled(src, vf, fold_of, keys):
    """Per method, seed and fold: alpha with the best validation F (ties to the smaller); rows of that alpha."""
    out, picks = [], []
    for (m, s), g in src.groupby(["meth", "seed"]):
        for f, key in enumerate(keys, start=1):
            sc = {a: vf.get((m, s, key, a), np.nan) for a in ALPHAS}
            if all(np.isnan(list(sc.values()))):
                raise SystemExit("no validation rows for %s seed %d fold %d" % (m, s, f))
            best = np.nanmax(list(sc.values()))
            a = min(x for x in ALPHAS if np.isclose(sc[x], best))
            picks.append(dict(meth=m, seed=s, fold=f, alpha=a / 100))
            subs = [x for x, k in fold_of.items() if k == f]
            out.append(g[g.subject.isin(subs) & (g.alpha == a)])
    return pd.concat(out, ignore_index=True).assign(meth=lambda x: x.meth + "r"), pd.DataFrame(picks)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    fmt = lambda v: "%.3g" % v
    test, prf, val, std, stdp, dropped = load()
    print("exact duplicates dropped:", dropped)
    fold_of, keys = folds(test.subject.unique())
    vkeys = sorted(val.key.unique())
    if vkeys != sorted(keys):
        raise SystemExit("validation keys %s do not match the folds %s" % (vkeys, sorted(keys)))
    v = val[val.condition == "VAL-F"]
    vf = v.groupby(["meth", "seed", "key", "alpha", "subject"]).acc.last().groupby(["meth", "seed", "key", "alpha"]).mean()

    plain = test[test.alpha == 0]
    rule, picks = ruled(test, vf, fold_of, keys)
    allv = pd.concat([plain, rule], ignore_index=True)
    prule, _ = ruled(prf, vf, fold_of, keys)
    allp = pd.concat([prf[prf.alpha == 0], prule], ignore_index=True)
    names = {**METHODS, **{k + "r": v + "+rule" for k, v in METHODS.items()}}
    names["c0r"] = "C1"

    print("\nalpha chosen per fold (method, seed):")
    print(picks.pivot_table(index=["meth", "seed"], columns="fold", values="alpha").to_string())

    # ---- every variant, seed-averaged
    means, prfm = [], []
    for c in AA_CONDS:
        d = allv[allv.condition == c]
        per_seed = d.groupby(["meth", "seed"]).acc.mean().unstack()
        w = d.groupby(["subject", "meth"]).acc.mean().unstack()
        for k, nm in names.items():
            m, h, n = R.ci(w[k])
            means.append(dict(cond=c, variant=nm, n=n, mean=m, ci95=h, seed0=per_seed.loc[k, 0],
                              seed1=per_seed.loc[k, 1], seed2=per_seed.loc[k, 2], seed_sd=per_seed.loc[k].std(ddof=1)))
            x = allp[(allp.condition == c) & (allp.meth == k)].groupby("subject")[METRICS].mean().mean()
            prfm.append(dict(cond=c, variant=nm, **x.to_dict()))
    means, prfm = pd.DataFrame(means), pd.DataFrame(prfm)

    # ---- primary and secondary
    wF = allv[allv.condition == "F"].groupby(["subject", "meth"]).acc.mean().unstack()
    prim = pd.DataFrame([compare(wF, b, "c0r", fold_of, dict(cond="F", base=names[b])) for b in ("c0", "amc")])
    prim = finish(prim.assign(family=1), "family", N_FOLDS).drop(columns="family")
    prim["passes"] = (prim.firm == "ahead") & (prim.mixed_holm < 0.05) & (prim["diff"] > 0) & (prim.p_better > 0.95)
    sec = pd.DataFrame([compare(wF, "amcr", "c0r", fold_of, dict(cond="F", base="AMC-CNN+rule"))])
    sec = finish(sec.assign(family=1), "family", N_FOLDS).drop(columns="family")
    desc = []
    for c in ("D", "H-gait-k1", "H-gait-k5"):
        w = allv[allv.condition == c].groupby(["subject", "meth"]).acc.mean().unstack()
        for b in ("c0", "amc", "amcr"):
            desc.append(compare(w, b, "c0r", fold_of, dict(cond=c, base=names[b])))
    desc = pd.DataFrame(desc)

    # ---- protocol effect, standard runs
    sd = std.groupby(["meth", "condition", "subject"]).acc.mean().reset_index()          # seed-averaged
    eff = []
    for m in ["mldsta"] + list(METHODS):
        w = sd[sd.meth == m].pivot_table(index="subject", columns="condition", values="acc")
        fm = w.groupby([fold_of[s] for s in w.index]).mean()
        C, Dd, F = w.C.mean(), w.D.mean(), w.F.mean()
        eff.append(dict(method="ML-DSTA (seed 0)" if m == "mldsta" else METHODS[m],
                        **{k: w[k].mean() for k in STD_CONDS}, overlap_CmD=C - Dd, distract_DmF=Dd - F, total_CmF=C - F,
                        share_distract=(Dd - F) / (C - F), folds_C_gt_D=int((fm.C > fm.D).sum()),
                        folds_D_gt_F=int((fm.D > fm.F).sum()), act_overlap_AmB=w.A.mean() - w.B.mean()))
    eff = pd.DataFrame(eff)
    sdp = stdp.groupby(["meth", "condition", "subject"])[METRICS].mean().groupby(["meth", "condition"]).mean()
    chk = []
    for m in METHODS:
        for s in SEEDS:
            a = std[(std.meth == m) & (std.seed == s) & (std.condition == "F")].set_index("subject").acc
            b = plain[(plain.meth == m) & (plain.seed == s) & (plain.condition == "F")].set_index("subject").acc
            j = pd.concat([a, b], axis=1, keys=["std", "aa0"]).dropna()
            chk.append(dict(meth=m, seed=s, n=len(j), mean_diff=(j.aa0 - j["std"]).mean(),
                            identical=int(np.isclose(j.aa0, j["std"]).sum())))

    print("\ncheck: plain F from the activity-aware runs minus the standard runs (same saved models)")
    print(pd.DataFrame(chk).to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("\n== every variant, test subjects, seed-averaged (accuracy %)")
    print(means.to_string(index=False, float_format=lambda v: "%.2f" % v))
    cols = ["cond", "base", "n", "base_mean", "mean", "diff", "ahead", "behind", "fold_diffs", "p", "holm", "firm",
            "mixed_p", "mixed_holm", "p_better", "p_equiv", "p_worse", "bayes", "boot_lo", "boot_hi"]
    print("\n== PRIMARY: C1 minus each baseline, condition F (Holm over 2; firm needs 8 of 10 folds)")
    print(prim[cols + ["passes"]].to_string(index=False, float_format=fmt))
    print("HYPOTHESIS %s" % ("SUPPORTED (both baselines pass all three tests)" if prim.passes.all() else "NOT ESTABLISHED"))
    print("\n== secondary: C1 minus AMC-CNN with the rule, condition F")
    print(sec[cols].to_string(index=False, float_format=fmt))
    print("\n== descriptive: C1 minus each baseline on D, H-gait-k1, H-gait-k5 (uncorrected)")
    print(desc[[c for c in cols if c not in ("holm", "firm", "mixed_holm", "bayes")]]
          .to_string(index=False, float_format=fmt))
    print("\n== macro F1, precision, recall (%), seed-averaged")
    print(prfm.to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\n== protocol effect on WISDM-2019 (standard runs; seed-averaged except ML-DSTA)")
    print(eff.to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\nstandard-run macro F1, precision, recall (%)")
    print(sdp.unstack("meth").round(2).to_string())

    out = lambda n: os.path.join(R.RES, n)
    means.to_csv(out("confirm_means.csv"), index=False)
    pd.concat([prim.assign(role="primary"), sec.assign(role="secondary"), desc.assign(role="descriptive")],
              ignore_index=True).to_csv(out("confirm_comparisons.csv"), index=False)
    prfm.to_csv(out("confirm_prf.csv"), index=False)
    picks.to_csv(out("confirm_alpha.csv"), index=False)
    eff.to_csv(out("confirm_protocol_effect.csv"), index=False)
    print("\nwrote results_audit\\confirm_*.csv")


if __name__ == "__main__":
    main()
