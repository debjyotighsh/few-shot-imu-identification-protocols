"""Scores H-gait-k1-strat (unseen distractors, K = 1, activity-matched non-overlapping halves) for the twelve methods
on UCI HAR and WISDM from the saved fold models of the condition-E run; nothing is trained
(evaluation_protocol.md, "Matched splits become primary"). One GPU, runs in sequence, ML-DSTA first.

    python run_laptop_hstrat.py

Writes results_audit\\strat_h\\st_h_<method>.csv and .log; prints row counts and model-load checks only, never scores.
"""
import os
import subprocess
import sys
import time

OUT = os.path.join("results_audit", "strat_h")
COMMON = ["--conditions", "H-gait-k1-strat", "--episodes", "100", "--resume-partial", "--datasets", "uci,wisdm",
          "--subject-folds", "5", "--max-folds", "5"]
BASE = "kaggle_e2x2"
RUNS = [("mldsta", ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128", "--tag", "strat",
                    "--fixed-score-seed", "--load-from", "mldsta", "--save-dir", os.path.join(BASE, "models_uw_mldsta")])]
for b in ("mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
          "smodnn_full", "protonet", "matching_full"):
    RUNS.append((b, ["--methods", b, "--load-baselines", os.path.join(BASE, "models_uw")]))


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for name, extra in RUNS:
        csv, log = os.path.join(OUT, "st_h_%s.csv" % name), os.path.join(OUT, "st_h_%s.log" % name)
        with open(log, "a") as fh:
            p = subprocess.run([sys.executable, "strict_eval.py"] + COMMON + extra + ["--out", csv], stdout=fh,
                               stderr=subprocess.STDOUT)
        text = open(log, errors="replace").read()
        rows = open(csv).read().splitlines()[1:] if os.path.exists(csv) else []
        done = sum(",_done," in r for r in rows)
        nan = sum(",nan," in r for r in rows)
        print("%.2f h: %-14s exit %d, %d rows, %d _done, %d NaN, %d loads, trained %d" % (
            (time.time() - t0) / 3600, name, p.returncode, len(rows), done, nan, text.count("  loaded "),
            text.count("trained in")), flush=True)


if __name__ == "__main__":
    main()
