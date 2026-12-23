"""Training and inference budget of the identification network, per method (review item 15, 2026-12-17).
Descriptive only. Nothing is retrained: counts follow from the code (kaggle_strat/strict_eval.py, run_baselines.py,
mldsta_paper.py CONFIG) and the fold-1 training pools; times come from the SGRD-390 fold-1 Kaggle logs.

Counts are for the identification network of fold 1 (the activity networks are not counted).
  supervised  steps per epoch = ceil(fit windows / batch); early stopping after at least half the 50 epochs with
              patience 3, so 26 to 50 epochs; windows processed = epochs x fit windows (AMC-CNN: pool doubled by its
              data addition; Hybrid DL: pool plus 25% GAN windows, and its PSO probes, 18 x 3 epochs).
  MDST-Net    SupCon: 5 epochs x ceil(training windows / batch) steps, two views per window; meta-training:
              16 to 30 meta-epochs of 50 episodes, each one outer Adam step after 5 inner SGD steps on 75 support
              windows (5-way, 15 shot) with 50 queries; window passes per episode = 75 x 6 + 50.
  ProtoNet,   16 to 30 meta-epochs of 50 episodes (5-way, 15 shot, 10 queries), one step per episode.
  Matching
Inference: scoring minutes per condition, from the cumulative times in the log, divided by 78 x 100 episodes.

Writes results_audit/rev_budget_steps.csv and rev_budget_infer.csv.
"""
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "kaggle_strat"))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

import data as D
from strict_eval import subject_folds, episode_seed

LOGS = os.path.join(ROOT, "rev_kaggle_results", "part1", "rev_out", "results_audit")
BATCH = {"mccnngru": 96, "wisnet": 1024, "hdl_full": 256, "blstm": 256, "amccnn_full": 128, "cnnlstm": 64,
         "deepconvlstm": 100, "idnet_full": 256, "smodnn_full": 128}
NAME = {"mldsta": "MDST-Net", "mccnngru": "MC-CNN-GRU", "wisnet": "WISNet", "hdl_full": "Hybrid DL",
        "blstm": "Bi-LSTM", "amccnn_full": "AMC-CNN", "cnnlstm": "CNN-LSTM", "deepconvlstm": "DeepConvLSTM",
        "idnet_full": "IDNet", "smodnn_full": "SMO-DNN", "protonet": "ProtoNet", "matching_full": "Matching Net."}
SOURCES = {"uci": "UCI HAR Dataset", "wisdm": os.path.join("Wisdm", "WISDM_ar_v1.1_raw.txt"), "sgrd": None}
VAL = 0.2


def pools(key):
    ds = D.load(key, SOURCES[key])
    subjects = np.unique(ds.s)
    test = subject_folds(subjects, 5)[0]
    order = np.random.default_rng(episode_seed(test[0])).permutation([int(t) for t in subjects if t not in test]).tolist()
    n_val = max(2, int(len(order) * VAL))
    T = order[n_val:]
    inT = np.isin(ds.s, T)
    dyn = np.isin(ds.y, ds.dynamic)
    n_id = int((inT & dyn).sum())
    return dict(dataset=ds.name, T=len(T), all_T=int(inT.sum()), id_T=n_id, fit=n_id - int(round(VAL * n_id)))


def budget(p, pre_batch):
    rows = []
    fit = p["fit"]
    for m, bs in BATCH.items():
        pool = fit * (2 if m == "amccnn_full" else 1)
        pool = int(pool * 1.25) if m == "hdl_full" else pool
        spe = math.ceil(pool / bs)
        extra = 18 * 3 * math.ceil(fit / bs) if m == "hdl_full" else 0
        rows.append(dict(method=NAME[m], steps_lo=26 * spe + extra, steps_hi=50 * spe + extra,
                         windows_lo=26 * pool + extra * bs, windows_hi=50 * pool + extra * bs, tta_steps=0))
    sup = 5 * math.ceil(p["all_T"] / pre_batch)
    rows.append(dict(method="MDST-Net", steps_lo=sup + 16 * 50, steps_hi=sup + 30 * 50,
                     windows_lo=5 * 2 * p["all_T"] + 16 * 50 * (75 * 6 + 50),
                     windows_hi=5 * 2 * p["all_T"] + 30 * 50 * (75 * 6 + 50), tta_steps=5, inner_steps_train="5 per episode"))
    for m in ("protonet", "matching_full"):
        rows.append(dict(method=NAME[m], steps_lo=16 * 50, steps_hi=30 * 50, windows_lo=16 * 50 * 125,
                         windows_hi=30 * 50 * 125, tta_steps=0))
    return [dict(dataset=p["dataset"], **r) for r in rows]


def infer():
    rows = []
    for m in NAME:
        lines = open(os.path.join(LOGS, "rv_sg1_%s.log" % m), encoding="utf-8", errors="replace").read().splitlines()
        t_prev, per = None, {}
        tr = [float(x) for x in re.findall(r"trained in ([\d.]+) min", "\n".join(lines))]
        for ln in lines:
            g = re.match(r"\s+s\d+\s+\S+\s+(\S+)\s+[\d.]+\s+([\d.]+) min", ln)
            if not g:
                continue
            c, t = g.group(1), float(g.group(2))
            if t_prev is None:
                t_prev = tr[0] if tr else None
            if t_prev is not None and c != "_done":
                per[c] = per.get(c, 0.0) + (t - t_prev)
            t_prev = t
        for c in ("S-5", "S-5-k1", "S-50"):
            rows.append(dict(method=NAME[m], condition=c, minutes=per.get(c, np.nan),
                             ms_per_episode=per.get(c, np.nan) * 60000 / (78 * 100)))
    return rows


def main():
    rows = []
    for key, pre in (("uci", 128), ("wisdm", 128), ("sgrd", 128)):      # --pretrain-batch 128 in every reported run
        p = pools(key)
        print(p)
        rows += budget(p, pre)
    b = pd.DataFrame(rows)
    b.to_csv(os.path.join(ROOT, "results_audit", "rev_budget_steps.csv"), index=False)
    print(b.to_string(index=False))
    i = pd.DataFrame(infer())
    i.to_csv(os.path.join(ROOT, "results_audit", "rev_budget_infer.csv"), index=False)
    print(i.pivot(index="method", columns="condition", values="ms_per_episode").round(1).to_string())


if __name__ == "__main__":
    main()
