"""Regenerates the tables whose marks follow the inferential rule (inference.py; evaluation_protocol.md, "Change of
inferential basis"): table_sgrd.tex (marks from the mixed model and the Bayesian test of sensitivity_stats.csv) and
the three sensitivity tables (sensitivity_stats.py, captions only). No score is recomputed except by
sensitivity_stats.py itself, which is deterministic.

    python inference_tables.py --out "paper"
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

import inference as I
import reply_tables as R
import sgrd_analysis as SG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, "sensitivity_stats.py", "--tex", a.out], check=True, stdout=subprocess.DEVNULL)
    s = pd.read_csv(os.path.join(R.RES, "sensitivity_stats.csv"))
    s = s[s.dataset == "SGRD-390"]
    v = {(x.condition, x.baseline): I.verdict(x.mixed_holm, x.mixed_mu, x.p_equiv) for _, x in s.iterrows()}
    mn = pd.read_csv(os.path.join(R.RES, "sgrd_means.csv"))
    cp = pd.read_csv(os.path.join(R.RES, "sgrd_comparisons.csv"))
    cp["verdict"] = [v.get((c, b), "") if f == "primary" else "" for c, b, f in zip(cp.condition, cp.baseline, cp.family)]
    print("SGRD-390 verdicts:", cp[cp.family == "primary"].verdict.value_counts().to_dict())
    SG.tex(mn, cp, os.path.join(a.out, "table_sgrd.tex"))


if __name__ == "__main__":
    main()
