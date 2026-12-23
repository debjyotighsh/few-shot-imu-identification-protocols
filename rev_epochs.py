"""Epochs actually trained (review points 23-27 of 2026-12-23). Descriptive, nothing is trained.

Baselines with BatchNorm: num_batches_tracked in a saved fold model counts the training batches up to the restored
(best) epoch b. Steps per epoch follow from the fold's pool and the batch size (run_baselines.train_supervised skips a
trailing batch of one window). The stopping rule (patience 3, at least 26 of 50 epochs; few-shot 16 of 30) then fixes
the epoch at which training stopped: min(cap, max(b + 3, floor)).
MDST-Net: the reported seed was not logged; the two repeat seeds of the fusion study were (per-epoch validation
scores), so each encoder's stopping epoch follows from its own rule. SWA epochs = stop - 15.
Writes results_audit/rev_epochs_baselines.csv and rev_epochs_mdst.csv.
"""
import glob, math, os, re, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, "bundle_rev")
import data as D
from strict_eval import subject_folds, episode_seed
BATCH = {"mccnngru": 96, "wisnet": 1024, "amccnn_full": 128}
SRC = {"uci": ("UCIHAR", "UCI HAR Dataset"), "wisdm": ("WISDM", os.path.join("Wisdm", "WISDM_ar_v1.1_raw.txt"))}
rows = []
def pools(ds, k):
    subj = np.unique(ds.s)
    for i, test in enumerate(subject_folds(subj, k)):
        order = np.random.default_rng(episode_seed(test[0])).permutation([int(t) for t in subj if t not in test]).tolist()
        T = order[max(2, int(len(order) * .2)):]; t = np.isin(ds.s, T)
        yield i, int(t.sum()), int((t & np.isin(ds.y, ds.dynamic)).sum())
def spe(n, m):
    fit = n - int(round(.2 * n)); fit *= 2 if m == "amccnn_full" else 1
    return fit // BATCH[m] + (fit % BATCH[m] >= 2)
def add(ds, name, task, fold, m, n, path):
    x = torch.load(path, map_location="cpu", weights_only=False)[task]
    c = {int(v) for k, v in x.items() if k.endswith("num_batches_tracked")}; assert len(c) == 1, c
    s = 50 if m == "protonet" else spe(n, m); b = c.pop() / s
    lo, hi = (16, 30) if m == "protonet" else (26, 50)
    rows.append(dict(dataset=name, method=m, task=task, fold=fold + 1, steps_per_epoch=s, best=b, stop=min(hi, max(b + 3, lo))))
for k, (tag, src) in SRC.items():
    ds = D.load(k, src)
    for i, na, ng in pools(ds, 5):
        for m in list(BATCH) + ["protonet"]:
            for t, n in (("act", na), ("gait", ng)):
                add(ds, tag, t, i, m, n, "bundle_rev/models_uw/%s_%s_%d.pt" % (m, tag, i))
z = np.load("results_audit/cache_sgrd.npz", allow_pickle=True)
class S: s, y, dynamic = z["s"], z["y"], z["dynamic"]
for i, na, ng in pools(S, 5):
    for m in BATCH:
        for d in ([sys.argv[1]] if i == 0 and len(sys.argv) > 1 else ["kaggle_head/models_sg"]):
            add(S, "SGRD-390", "gait", i, m, ng, "%s/%s_SGRD-390_%d.pt" % (d, m, i))
r = pd.DataFrame(rows); r.to_csv("results_audit/rev_epochs_baselines.csv", index=False)
print("non-integer best epochs:", int((abs(r.best - r.best.round()) > 1e-9).sum()), "of", len(r)); print(r[abs(r.best - r.best.round()) > 1e-9])
print(r.groupby(["dataset", "task", "method"]).agg(best=("best", lambda v: "/".join("%g" % x for x in v)), stop=("stop", lambda v: "/".join("%g" % x for x in v)), mean=("stop", "mean")).to_string())
print(r.groupby("method").stop.agg(["min", "median", "mean", "max"]), "share at floor", (r[r.method != "protonet"].stop == 26).mean())
pat = re.compile(r"epoch (\d+): .*\| val (\S+) (\S+)"); out = []
for f in sorted(glob.glob("results_audit/kaggle_fusion_s1/results_audit/fusion_fullseed?.log")):
    runs, ds = [], None
    for l in open(f, encoding="utf-8", errors="replace"):
        q = re.match(r"Dataset\((.*?):", l); ds = q.group(1) if q else ds; e = pat.search(l)
        if e:
            if int(e.group(1)) == 1: runs.append((ds, []))
            runs[-1][1].append((float(e.group(2)), float(e.group(3))))
    n = {}
    for ds_, v in runs:
        n[ds_] = n.get(ds_, 0) + 1
        for j, t in enumerate(("act", "gait")):
            best, bad, b, stop = -1, 0, 0, None
            for ep, x in enumerate(v):
                if x[j] > best: best, bad, b = x[j], 0, ep + 1
                else: bad += 1
                if bad >= 3 and ep >= 15: stop = ep + 1; break
            out.append(dict(dataset=ds_, seed=f[-5], fold=n[ds_], task=t, best=b, stop=stop or len(v), run=len(v)))
o = pd.DataFrame(out); o["swa"] = o.stop - 15; o.to_csv("results_audit/rev_epochs_mdst.csv", index=False)
print(o.groupby(["dataset", "task"])[["best", "stop", "swa", "run"]].agg(["min", "median", "mean", "max", "count"]).round(1).to_string()); print(o.groupby(["task", "swa"]).size())
