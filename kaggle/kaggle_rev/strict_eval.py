"""Scores every method under the conditions fixed in evaluation_protocol.md.

Each fold keeps eight subjects out of all training (unseen distractors) and uses one subject split
for every method. Episodes are drawn from the same seed per condition.

  A / B       HAR, current / no-overlap episodes
  C / D       gait, seen distractors, current / no-overlap episodes
  E / F       gait, unseen distractors, current / no-overlap episodes
  G0 / G1     HAR on three activities held out of training, 3-way, no overlap (two splits)
  H-har-k1/3  HAR, K = 1 / 3, no overlap
  H-gait-k1/5 gait, unseen distractors, K = 1 / 5, no overlap

--conditions keeps a subset ("G" for G0 and G1). --train-subjects n limits training to n subjects
(limit_subjects), for the limited-data test in evaluation_protocol.md. --subject-folds n replaces
leave-one-out with n folds of test subjects: one training run per fold, every test subject scored, and
each one's unseen distractors are the others in its fold.

Controls (run_controls), scored under ML-DSTA's separate rule and for every baseline:
  C-static       identification on static windows, no overlap
  C-walk         enrol and query on walking, no overlap
  C-walk-other   enrol on walking, query on the other dynamic activities
  C-gal3/6       F with a gallery of 3 / 6 identities
  V-eer, V-tar1  verification against unseen impostors, no adaptation
  B/F-noise      query windows with Gaussian noise
  B/F-drop       query windows with a third of channels removed
  F-steps0/1/10  ML-DSTA only, F with 0, 1, 10 test-time inner steps
  XG-within      HHAR, RealWorld, MotionSense: walking, enrol and query in one group, no overlap
  XG-cross       the same, enrol in one group and query in another

SGRD-390 (--datasets sgrd) has walking alone: only identification models are trained, and run_sgrd scores
S-5, S-5-k1, S-20, S-50, S-conv and S-eer (evaluation_protocol.md, "SGRD-390"). Use --rules separate.

ML-DSTA variants take --tag with --variant, --inner-steps, --k-sub, --shared-encoder or --no-gravity.
Method mldsta_sup is ML-DSTA's encoder under a standard supervised loss, scored by nearest prototype.

Methods: mccnngru (or any other supervised model), protonet, matching, maml, mada, mldsta, mldsta_sup.
amccnn_full, smodnn_full, hdl_full, idnet_full and matching_full are those baselines with the components the
main run omitted (evaluation_protocol.md, "Fair baselines", Part A). --save-baselines keeps their models, and
--load-baselines reuses them. With --act-aware, a baseline is scored with ML-DSTA's activity-aware rule in its own
spaces and with its own head (act_aware_baseline, Part B), on identification only.
One mldsta training run gives two result sets, mldsta_shared and mldsta_separate (see train_mldsta).

Every method sees the same windows. On UCI, ML-DSTA's loader matches data.py's windows except for
channel order; on WISDM it does not, so ML-DSTA uses data.py's.

Rows go to --out after every condition, and a fold finished by a method is skipped on restart. With
--resume-partial (SGRD-390), an unfinished fold keeps its rows too: the saved ML-DSTA model is loaded and only
the missing (subject, condition) pairs are scored.

    python strict_eval.py --methods mccnngru,protonet,matching,mldsta
    python strict_eval.py --methods maml
    python strict_eval.py --methods mada --max-folds 3
"""
import argparse
import copy
import csv
import dataclasses
import gc
import io
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import SWALR, AveragedModel

import augment as A
import data as D
import fewshot as FS
import mada as MD
import mldsta_paper as MP
import models as M
import protocol as P
import run_baselines as RB

N_UNSEEN = 8
G_SPLITS = {"UCI HAR": (("Walking", "Walking_Downstairs", "Standing"),
                        ("Walking_Upstairs", "Sitting", "Laying")),
            "WISDM": (("Walking", "Upstairs", "Sitting"),
                      ("Jogging", "Downstairs", "Standing"))}
FIELDS = ["dataset", "subject", "model", "condition", "acc", "episodes"]
PRF_FIELDS = ["dataset", "subject", "model", "condition", "f1", "precision", "recall", "episodes"]
DATA = os.environ.get("MLDSTIM_DATA", "data")   # folder holding the five downloaded datasets (README.md)
SOURCES = {"uci": "UCI HAR Dataset", "wisdm": os.path.join("Wisdm", "WISDM_ar_v1.1_raw.txt"),
           "hhar": os.path.join(DATA, "Activity recognition exp.zip"),
           "realworld": os.path.join(DATA, "realworld2016_dataset"),
           "motionsense": os.path.join(DATA, "archive.zip"),
           "sgrd": os.path.join(DATA, "SGRD-390", "Dataset.zip"),
           "wisdm19": os.path.join(DATA, "WISDM2019", "wisdm2019.zip")}
SELECT = {"shared": lambda v: float(np.nanmean(v)), "act": lambda v: v[0], "gait": lambda v: v[1]}
KEEP = None      # conditions to score, None for all
PRF = False      # --prf: scorers also return macro F1, precision and recall, written to <out>_prf.csv


def prf(y_true, y_pred):
    """Macro F1, precision and recall over the classes of one episode (as mldsta_paper.macro_scores)."""
    from sklearn.metrics import f1_score, precision_score, recall_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return (f1_score(y_true, y_pred, average="macro", zero_division=0),
            precision_score(y_true, y_pred, average="macro", zero_division=0),
            recall_score(y_true, y_pred, average="macro", zero_division=0))


def split_metrics(accs):
    """A list of per-episode results: floats (accuracy) or, with --prf, rows (accuracy, F1, precision, recall).
    Returns the mean accuracy and, with --prf, the mean (F1, precision, recall)."""
    v = np.asarray(accs, dtype=float)
    if v.ndim == 2:
        return float(v[:, 0].mean()), v[:, 1:4].mean(0)
    return (float(v.mean()) if v.size else float("nan")), None
SCORED = set()   # (subject, condition) pairs the current method already has, under --resume-partial
NOISE_SD = 0.2   # in channel standard deviations
HOLD = None      # R1 (--holdout-frac): the current fold's window masks, see holdout_masks


# -------------------------------------------------------------------------- episodes
def split_pool(pool, rng, k, q, chrono):
    if not chrono:
        pick = rng.choice(pool, k + q, replace=False)
        return pick[:k], pick[k:]
    half = len(pool) // 2
    return rng.choice(pool[:half], k, replace=False), rng.choice(pool[half + 1:], q, replace=False)


def collect(pools, rng, k, q, chrono):
    si, qi, sl, ql = [], [], [], []
    for lab, pool in enumerate(pools):
        a, b = split_pool(pool, rng, k, q, chrono)
        si.append(a); qi.append(b)
        sl += [lab] * k; ql += [lab] * q
    return np.concatenate(si), np.asarray(sl), np.concatenate(qi), np.asarray(ql)


def act_pools(s, y, subj, classes=None, k=5, q=15):
    """Eligibility is fixed at K = 5, Q = 15, so low-K conditions score the same classes."""
    idx = np.where(s == subj)[0]
    present = np.unique(y[idx]) if classes is None else classes
    return [idx[y[idx] == c] for c in present if (y[idx] == c).sum() >= 2 * (k + q) + 2]


def act_episode(pools, rng, chrono, k=5, q=15, n=6):
    keep = rng.choice(len(pools), min(n, len(pools)), replace=False)
    return collect([pools[i] for i in keep], rng, k, q, chrono)


def strat_halves(pool, strata):
    """Activity-stratified halves (evaluation_protocol.md, "Activity-stratified non-overlapping sampling"): within
    each stratum, in storage order, the first floor(n/2) windows are enrolment candidates and those from
    floor(n/2) + 1 on are query candidates; strata with fewer than 3 windows are dropped."""
    first, second = [], []
    for c in np.unique(strata[pool]):
        w = pool[strata[pool] == c]
        if len(w) >= 3:
            first.append(w[:len(w) // 2])
            second.append(w[len(w) // 2 + 1:])
    return np.concatenate(first), np.concatenate(second)


def gait_episode(s, dyn, subj, distractors, rng, chrono, k=15, q=10, n=5, strata=None):
    """strata (one label per window, e.g. the activity): stratified non-overlapping sampling instead of halves of
    the whole pool. Used only by the opt-in -strat conditions."""
    ok = [d for d in distractors if ((s == d) & dyn).sum() >= 2 * 25 + 2]
    ids = [subj] + list(rng.choice(ok, min(n - 1, len(ok)), replace=False))
    if strata is None:
        return collect([np.where((s == i) & dyn)[0] for i in ids], rng, k, q, chrono)
    si, qi, sl, ql = [], [], [], []
    for lab, i in enumerate(ids):
        a, b = strat_halves(np.where((s == i) & dyn)[0], strata)
        si.append(rng.choice(a, k, replace=False)); qi.append(rng.choice(b, q, replace=False))
        sl += [lab] * k; ql += [lab] * q
    return np.concatenate(si), np.asarray(sl), np.concatenate(qi), np.asarray(ql)


def cross_episode(s, m_sup, m_qry, subj, distractors, rng, k=15, q=10, n=5):
    """Support from one set of windows and query from another, which are disjoint by construction."""
    ok = [d for d in distractors if ((s == d) & m_sup).sum() >= k and ((s == d) & m_qry).sum() >= q]
    ids = [subj] + list(rng.choice(ok, min(n - 1, len(ok)), replace=False))
    si, qi, sl, ql = [], [], [], []
    for lab, i in enumerate(ids):
        si.append(rng.choice(np.where((s == i) & m_sup)[0], k, replace=False))
        qi.append(rng.choice(np.where((s == i) & m_qry)[0], q, replace=False))
        sl += [lab] * k; ql += [lab] * q
    return np.concatenate(si), np.asarray(sl), np.concatenate(qi), np.asarray(ql)


def corrupted(X, seed=7):
    """Query-side corruption for the robustness test: Gaussian noise, and a third of channels removed."""
    rng = np.random.default_rng(seed)
    mu = X.mean(axis=(0, 2), keepdims=True)
    sd = X.std(axis=(0, 2), keepdims=True)
    noise = (X + NOISE_SD * sd * rng.standard_normal(X.shape, dtype=np.float32)).astype(np.float32)
    drop = X.copy()
    n_off = int(np.ceil(X.shape[1] / 3))
    off = rng.random((len(X), X.shape[1])).argsort(axis=1)[:, :n_off]
    for c in range(X.shape[1]):
        hit = (off == c).any(axis=1)
        drop[hit, c] = mu[0, c, 0]
    return {"noise": noise, "drop": drop}


def verification(s, dyn, tests, embed, emit, draws=20, verify=None):
    """EER and true accept rate at 1% false accepts, from cosine similarity to the enrolment mean.

    verify(z_enrol, z_test) -> scores replaces the cosine score (IDNet's one-class SVM).
    """
    for subj, U in tests.items():
        own = np.where((s == subj) & dyn)[0]
        if len(own) < 2 * 25 + 2:
            continue
        half = len(own) // 2
        rng = np.random.default_rng(episode_seed(subj))
        z = embed(np.concatenate([own, np.where(np.isin(s, U) & dyn)[0]]))
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        eers, tars = [], []
        for _ in range(draws):
            enrol = z[rng.choice(half, 15, replace=False)]
            if verify is None:
                proto = enrol.mean(0)
                gen, imp = np.sort(z[half + 1:len(own)] @ proto), np.sort(z[len(own):] @ proto)
            else:
                gen, imp = np.sort(verify(enrol, z[half + 1:len(own)])), np.sort(verify(enrol, z[len(own):]))
            thr = np.concatenate([gen, imp])
            far, frr = 1 - np.searchsorted(imp, thr) / len(imp), np.searchsorted(gen, thr) / len(gen)
            best = np.abs(far - frr).argmin()
            eers.append((far[best] + frr[best]) / 2)
            tars.append((gen >= np.quantile(imp, 0.99)).mean())
        emit(subj, "V-eer", eers)
        emit(subj, "V-tar1", tars)


def wanted(cond):
    return KEEP is None or cond in KEEP


def named(cond):
    """Opt-in conditions, scored only when --conditions names them, so that no earlier run changes."""
    return KEEP is not None and cond in KEEP


def own_queries(si, sl, qi, ql):
    """The same episode with only the test subject's own queries (label 0): own-query identification accuracy."""
    keep = ql == 0
    return si, sl, qi[keep], ql[keep]


# ------------------------------------------------- revision experiments R1-R9 (evaluation_protocol.md), all opt-in
def holdout_masks(s, y, dyn_ids, T, frac):
    """R1. Per (subject, dynamic activity), in storage order: ho = the last round(frac n) windows, then one gap window
    before them, and tr = the round(frac n) windows before the gap. excl (ho and the gap) is left out of training, for
    the training subjects T only; ho and tr are defined for every subject."""
    T = {int(t) for t in T}
    ho, tr, excl = (np.zeros(len(s), bool) for _ in range(3))
    for i in np.unique(s):
        for c in dyn_ids:
            w = np.where((s == i) & (y == c))[0]
            m = int(round(frac * len(w)))
            if m == 0:
                continue
            ho[w[len(w) - m:]] = True
            tr[w[max(0, len(w) - 2 * m - 1):len(w) - m - 1]] = True
            if int(i) in T:
                excl[w[max(0, len(w) - m - 1):]] = True
    return dict(ho=ho, tr=tr, excl=excl)


def pool_ok(pool, strata, k=15, q=10):
    """Whether a pool gives K enrolment and Q query windows: any K + Q for a random split, or K from the first and Q
    from the second activity-matched halves (strat_halves)."""
    if strata is None:
        return len(pool) >= k + q
    if len(pool) == 0 or max(np.bincount(np.unique(strata[pool], return_inverse=True)[1])) < 3:
        return False
    a, b = strat_halves(pool, strata)
    return len(a) >= k and len(b) >= q


def score_blocks(cond, pools, target, distractors, seed, episodes, score, emit, row_subj, strata=None, n=5, k=15, q=10):
    """One condition on given pools (identity -> window indices): the target is label 0; the n - 1 distractors are
    drawn from those whose pools qualify (pool_ok); a random split, or activity-matched halves with strata."""
    distractors = [int(d) for d in distractors]
    ok = [d for d in distractors if pool_ok(pools[d], strata, k, q)]
    if not pool_ok(pools[int(target)], strata, k, q) or len(ok) < min(4, len(distractors)):
        print("  %s skipped for subject %d: %d of %d distractors qualify" % (cond, row_subj, len(ok), len(distractors)),
              flush=True)
        return
    halves = {i: strat_halves(pools[i], strata) for i in [int(target)] + ok} if strata is not None else {}
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(episodes):
        ids = [int(target)] + [int(d) for d in rng.choice(ok, min(n - 1, len(ok)), replace=False)]
        si, qi, sl, ql = [], [], [], []
        for lab, i in enumerate(ids):
            if strata is None:
                pick = rng.choice(pools[i], k + q, replace=False)
                a, b = pick[:k], pick[k:]
            else:
                a, b = rng.choice(halves[i][0], k, replace=False), rng.choice(halves[i][1], q, replace=False)
            si.append(a); qi.append(b)
            sl += [lab] * k; ql += [lab] * q
        accs.append(score(np.concatenate(si), np.asarray(sl), np.concatenate(qi), np.asarray(ql)))
    emit(row_subj, cond, accs)


HOLD_CONDS = ("C-tr", "D-tr-strat", "C-ho", "D-ho-strat", "E-ho", "F-ho-strat", "CS-ho", "CS-ho-strat")


def run_holdout(s, y, dyn, tests, T, episodes, score_gait, emit):
    """R1. Familiar distractors from blocks they were trained on (tr) or not (ho), unseen distractors from the same
    block definition (ho), and a closed set in which the target is a training subject scored on its ho block. Fold
    targets for the closed set: the first len(tests) training subjects, paired in order with the sorted test subjects;
    their rows carry the paired test subject's id and episode seed."""
    ho, tr = HOLD["ho"] & dyn, HOLD["tr"] & dyn
    T = [int(t) for t in T]
    fam = {"tr": {t: np.where((s == t) & tr)[0] for t in T}, "ho": {t: np.where((s == t) & ho)[0] for t in T}}
    targets = dict(zip(sorted(tests), T))
    if named("CS-ho") or named("CS-ho-strat"):
        print("  closed-set targets (test subject: training subject) %s" % targets, flush=True)
    for subj, U in tests.items():
        seed = episode_seed(subj)
        unseen = {int(i): np.where((s == i) & ho)[0] for i in [subj] + list(U)}
        for cond, strata, block, familiar in (("C-tr", None, "tr", True), ("D-tr-strat", y, "tr", True),
                                              ("C-ho", None, "ho", True), ("D-ho-strat", y, "ho", True),
                                              ("E-ho", None, "ho", False), ("F-ho-strat", y, "ho", False)):
            if named(cond):
                pools = dict(fam[block]) if familiar else dict(unseen)
                pools[int(subj)] = unseen[int(subj)]
                score_blocks(cond, pools, subj, T if familiar else U, seed, episodes, score_gait, emit, subj, strata)
        t = targets.get(subj)
        for cond, strata in (("CS-ho", None), ("CS-ho-strat", y)):
            if named(cond) and t is not None:
                score_blocks(cond, fam["ho"], t, [d for d in T if d != t], seed, episodes, score_gait, emit, subj, strata)


def walk_pairs(s, y, dyn, subj, U, seed, episodes, score, emit, k=15, q=10, n=5):
    """R3. Identical enrolment, only the query activity changes: each episode draws the identities and K enrolment
    windows from the first half of each identity's walking windows (as C-walk), then queries for every condition from
    a second generator seeded by (episode seed, episode, condition): the second half of walking (C-walk-p), the other
    dynamic activities (C-walk-other-p), or one other dynamic activity a (C-walk-q<a>-p). Identities need 52 walking
    windows and Q windows of every query set, so all conditions share one draw of identities; a one-activity set is
    left out when the target lacks it, or, the fewest-served first, when keeping it leaves too few distractors."""
    walk = y == 0
    allsets = {"C-walk-p": None, "C-walk-other-p": dyn & ~walk}
    for a in sorted(int(c) for c in np.unique(y[dyn]) if c != 0):
        allsets["C-walk-q%d-p" % a] = y == a
    names = list(allsets)
    conds = [c for c in names if named(c)]
    if not conds:
        return
    has = lambda i, m: ((s == i) & m).sum() >= q
    walks = lambda i: ((s == i) & walk).sum() >= 2 * 25 + 2
    keep = [c for c in conds if allsets[c] is None or has(subj, allsets[c])]
    qualify = lambda i: walks(i) and has(i, allsets["C-walk-other-p"]) and \
        all(allsets[c] is None or has(i, allsets[c]) for c in keep)
    ok = [int(d) for d in U if qualify(d)]
    while len(ok) < min(4, len(U)) and any(c.startswith("C-walk-q") for c in keep):
        single = [c for c in keep if c.startswith("C-walk-q")]      # the one fewest distractors can serve goes first
        keep.remove(min(single, key=lambda c: sum(has(int(d), allsets[c]) for d in U)))
        ok = [int(d) for d in U if qualify(d)]
    if not walks(subj) or not has(subj, allsets["C-walk-other-p"]) or len(ok) < min(4, len(U)):
        print("  walk pairs skipped for subject %d" % subj, flush=True)
        return
    if len(keep) < len(conds):
        print("  walk pairs, subject %d: %s left out (too few windows)"
              % (subj, ",".join(c for c in conds if c not in keep)), flush=True)
    halves = {}
    for i in [subj] + ok:
        w = np.where((s == i) & walk)[0]
        halves[i] = (w[:len(w) // 2], w[len(w) // 2 + 1:])
    rng = np.random.default_rng(seed)
    accs = {c: [] for c in keep}
    for e in range(episodes):
        ids = [int(subj)] + [int(d) for d in rng.choice(ok, min(n - 1, len(ok)), replace=False)]
        si = np.concatenate([rng.choice(halves[i][0], k, replace=False) for i in ids])
        sl = np.repeat(np.arange(len(ids)), k)
        for c in keep:
            qr = np.random.default_rng([seed, e, names.index(c)])
            qi = np.concatenate([qr.choice(halves[i][1] if allsets[c] is None else np.where((s == i) & allsets[c])[0], q,
                                           replace=False) for i in ids])
            accs[c].append(score(si, sl, qi, np.repeat(np.arange(len(ids)), q)))
    for c in keep:
        emit(subj, c, accs[c])


def verification_strat(s, y, dyn, tests, embed, emit, draws=20, verify=None):
    """R2. verification() with enrolment from the first and genuine windows from the second activity-matched halves."""
    for subj, U in tests.items():
        own = np.where((s == subj) & dyn)[0]
        if len(own) < 2 * 25 + 2:
            continue
        a, b = strat_halves(own, y)
        if len(a) < 15 or len(b) < 1:
            continue
        rng = np.random.default_rng(episode_seed(subj))
        imp = np.where(np.isin(s, U) & dyn)[0]
        z = embed(np.concatenate([a, b, imp]))
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        za, zb, zi = z[:len(a)], z[len(a):len(a) + len(b)], z[len(a) + len(b):]
        eers, tars = [], []
        for _ in range(draws):
            enrol = za[rng.choice(len(a), 15, replace=False)]
            if verify is None:
                proto = enrol.mean(0)
                gen, im = np.sort(zb @ proto), np.sort(zi @ proto)
            else:
                gen, im = np.sort(verify(enrol, zb)), np.sort(verify(enrol, zi))
            thr = np.concatenate([gen, im])
            far, frr = 1 - np.searchsorted(im, thr) / len(im), np.searchsorted(gen, thr) / len(gen)
            best = np.abs(far - frr).argmin()
            eers.append((far[best] + frr[best]) / 2)
            tars.append((gen >= np.quantile(im, 0.99)).mean())
        if named("V-eer-strat"):
            emit(subj, "V-eer-strat", eers)
        if named("V-tar1-strat"):
            emit(subj, "V-tar1-strat", tars)


def want_noise():
    return wanted("F-noise") or wanted("F-drop") or named("F-noise-strat") or named("F-drop-strat")


# (body acceleration, gyroscope, total acceleration) channel triples, None where absent
LAYOUT = {"uci": ((0, 1, 2), (3, 4, 5), (6, 7, 8)), "motionsense": ((0, 1, 2), (3, 4, 5), (6, 7, 8)),
          "wisdm19": (None, (3, 4, 5), (0, 1, 2)), "mp_uci": ((3, 4, 5), (6, 7, 8), (0, 1, 2))}


def channel_variant(X, how, layout):
    """R5, R9. nograv: total acceleration removed. gframe: each window turned by the minimal rotation taking its mean
    total acceleration to +z, every triple alike (device orientation removed except heading). acc4: total
    acceleration x, y, z and its magnitude (WISDM's channels)."""
    body, gyro, total = layout
    if how == "nograv":
        return np.ascontiguousarray(np.delete(X, list(total), axis=1))
    if how == "acc4":
        a = X[:, list(total)]
        return np.ascontiguousarray(np.concatenate([a, np.linalg.norm(a, axis=1, keepdims=True)], axis=1), np.float32)
    if how != "gframe":
        raise ValueError(how)
    g = X[:, list(total)].mean(2).astype(np.float64)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    v = np.cross(g, [0.0, 0.0, 1.0])
    c = g[:, 2]
    K = np.zeros((len(X), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    R = np.eye(3)[None] + K + K @ K / np.maximum(1 + c, 1e-9)[:, None, None]
    R[c < -0.999999] = np.diag([1.0, -1.0, -1.0])      # g along -z: half a turn about x
    out = X.copy()
    for tri in (body, gyro, total):
        if tri is not None:
            out[:, list(tri)] = np.einsum("nij,njt->nit", R, X[:, list(tri)].astype(np.float64)).astype(np.float32)
    return out


def run_controls(s, y, dyn, tests, episodes, score_act, score_gait, emit, noisy=None, embed=None, groups=None, pairs=None,
                 max_way=None, verify=None):
    """The tests of what the identity signal depends on. Walking is label 0 in every dataset.

    max_way is the largest gallery a method's head can take: MAML's is fixed at the 5-way it trained on.
    """
    walk = y == 0
    for subj, U in tests.items():
        seed = episode_seed(subj)
        need = min(4, len(U))      # the full gallery or none, so scores in one condition stay comparable

        def score(cond, f):
            rng = np.random.default_rng(seed)
            emit(subj, cond, [f(*make(rng)) for _ in range(episodes)])

        def enough(m_sup, n_sup, m_qry=None, n_qry=0):
            m_qry = m_sup if m_qry is None else m_qry
            has = lambda i: ((s == i) & m_sup).sum() >= n_sup and ((s == i) & m_qry).sum() >= n_qry
            return has(subj) and sum(has(d) for d in U) >= need

        if wanted("C-static") and enough(~dyn, 52):
            make = lambda rng: gait_episode(s, ~dyn, subj, U, rng, True)
            score("C-static", score_gait)
        other = dyn & ~walk
        if wanted("C-walk") and enough(walk, 52):
            make = lambda rng: gait_episode(s, walk, subj, U, rng, True)
            score("C-walk", score_gait)
        if wanted("C-walk-other") and enough(walk, 15, other, 10):
            make = lambda rng: cross_episode(s, walk, other, subj, U, rng)
            score("C-walk-other", score_gait)
        if ((s == subj) & dyn).sum() >= 52:
            for cond, n in (("C-gal3", 3), ("C-gal6", 6)):
                if wanted(cond) and (max_way is None or n <= max_way):
                    make = lambda rng: gait_episode(s, dyn, subj, U, rng, True, n=n)
                    score(cond, score_gait)
            if noisy:
                for kind, (_, gait_q) in noisy.items():
                    if wanted("F-" + kind):
                        make = lambda rng: gait_episode(s, dyn, subj, U, rng, True)
                        score("F-" + kind, gait_q)
        pools = act_pools(s, y, subj)
        if noisy and len(pools) >= 2:
            for kind, (act_q, _) in noisy.items():
                if wanted("B-" + kind):
                    make = lambda rng: act_episode(pools, rng, True)
                    score("B-" + kind, act_q)
        if groups is not None:
            usable = [(a, b) for a, b in pairs if enough(walk & (groups == a), 15, walk & (groups == b), 10)]
            own = [a for a in sorted({p[0] for p in usable}) if enough(walk & (groups == a), 52)]
            if own and wanted("XG-within"):
                def make(rng):
                    return gait_episode(s, walk & (groups == own[rng.integers(len(own))]), subj, U, rng, True)
                score("XG-within", score_gait)
            if usable and wanted("XG-cross"):
                def make(rng):
                    a, b = usable[rng.integers(len(usable))]
                    return cross_episode(s, walk & (groups == a), walk & (groups == b), subj, U, rng)
                score("XG-cross", score_gait)
        for cond, mask, n in (("C-static-strat", ~dyn, 5), ("C-gal3-strat", dyn, 3), ("C-gal6-strat", dyn, 6)):
            if named(cond) and (max_way is None or n <= max_way):      # R2, R8
                pools = {int(i): np.where((s == i) & mask)[0] for i in [subj] + list(U)}
                score_blocks(cond, pools, subj, U, seed, episodes, score_gait, emit, subj, y, n=n)
        for kind, (_, gait_q) in (noisy or {}).items():
            if named("F-%s-strat" % kind):      # R2
                pools = {int(i): np.where((s == i) & dyn)[0] for i in [subj] + list(U)}
                score_blocks("F-%s-strat" % kind, pools, subj, U, seed, episodes, gait_q, emit, subj, y)
        walk_pairs(s, y, dyn, subj, U, seed, episodes, score_gait, emit)      # R3
    if embed is not None and (wanted("V-eer") or wanted("V-tar1")):
        verification(s, dyn, tests, embed, emit, verify=verify)
    if embed is not None and (named("V-eer-strat") or named("V-tar1-strat")):
        verification_strat(s, y, dyn, tests, embed, emit, verify=verify)


def limit_subjects(s, dyn, T, n):
    """The first n training subjects with enough dynamic windows. T is shuffled per fold, so levels nest."""
    return [t for t in T if ((s == t) & dyn).sum() >= 2 * 25 + 2][:n]


def new_activity_splits(ds_name):
    return G_SPLITS.get(ds_name, ()) if KEEP is None or "G" in KEEP else ()


def gait_only(ds_name):
    """Datasets with one activity: only the identification model is trained, and run_sgrd scores it."""
    return ds_name == "SGRD-390"


def run_sgrd(s, group, tests, T, episodes, score_gait, emit, embed=None, verify=None):
    """The SGRD-390 conditions of evaluation_protocol.md. Enrolment from walks ranked 1-5 (group 0) and queries
    from walks 6-10 (group 1), so no query shares samples with an enrolment window:
      S-5, S-5-k1   5-way, K = 15 / 1
      S-20, S-50    20- and 50-way, K = 15; a gallery is scored in full or not at all
      S-conv        the conventional protocol: random split over all walks, distractors seen in training
      S-eer         verification against the fold's other test subjects, from the enrolment mean
    """
    enrol, query, every = group == 0, group == 1, np.ones(len(s), bool)
    for subj, U in tests.items():
        if ((s == subj) & enrol).sum() < 15 or ((s == subj) & query).sum() < 10:
            continue
        ok = [d for d in U if ((s == d) & enrol).sum() >= 15 and ((s == d) & query).sum() >= 10]

        def score(cond, make):
            if (subj, cond) in SCORED:
                return
            rng = np.random.default_rng(episode_seed(subj))
            emit(subj, cond, [score_gait(*make(rng)) for _ in range(episodes)])
        for cond, n, k in (("S-5", 5, 15), ("S-5-k1", 5, 1), ("S-20", 20, 15), ("S-50", 50, 15)):
            if wanted(cond) and len(ok) >= n - 1:
                score(cond, lambda rng: cross_episode(s, enrol, query, subj, ok, rng, k=k, q=10, n=n))
            if named(cond + "-own") and len(ok) >= n - 1:      # opt-in: the same episodes, own queries only
                score(cond + "-own", lambda rng: own_queries(*cross_episode(s, enrol, query, subj, ok, rng, k=k, q=10, n=n)))
        if wanted("S-conv") and (s == subj).sum() >= 2 * 25 + 2:
            score("S-conv", lambda rng: gait_episode(s, every, subj, T, rng, False))
    if embed is None or not wanted("S-eer"):
        return
    for subj, U in tests.items():
        own, later = np.where((s == subj) & enrol)[0], np.where((s == subj) & query)[0]
        imps = np.where(np.isin(s, U) & query)[0]
        if len(own) < 15 or not len(later) or not len(imps) or (subj, "S-eer") in SCORED:
            continue
        z = embed(np.concatenate([own, later, imps]))
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        z_gen, z_imp = z[len(own):len(own) + len(later)], z[len(own) + len(later):]
        rng = np.random.default_rng(episode_seed(subj))
        eers = []
        for _ in range(20):
            e = z[rng.choice(len(own), 15, replace=False)]
            if verify is None:
                gen, imp = np.sort(z_gen @ e.mean(0)), np.sort(z_imp @ e.mean(0))
            else:
                gen, imp = np.sort(verify(e, z_gen)), np.sort(verify(e, z_imp))
            thr = np.concatenate([gen, imp])
            far, frr = 1 - np.searchsorted(imp, thr) / len(imp), np.searchsorted(gen, thr) / len(gen)
            best = np.abs(far - frr).argmin()
            eers.append((far[best] + frr[best]) / 2)
        emit(subj, "S-eer", eers)


def subject_folds(subjects, n):
    """n folds of test subjects, in random order. The partition depends on the subject ids alone."""
    order = np.random.default_rng(42).permutation([int(t) for t in subjects])
    return [[int(t) for t in g] for g in np.array_split(order, n)]


def episode_seed(subj):
    return 42 + 1000 * subj


def run_standard(s, y, dyn, tests, T, episodes, score_act, score_gait, emit, low_k=True, groups=None):
    """Scores each test subject in tests, a dict from test subject to its unseen distractors."""
    for subj, U in tests.items():
        seed = episode_seed(subj)
        pools = act_pools(s, y, subj)
        conds = [("A", False, 5), ("B", True, 5)] + ([("H-har-k1", True, 1), ("H-har-k3", True, 3)] if low_k else [])
        for cond, chrono, k in conds:
            if KEEP is not None and cond not in KEEP:
                continue
            rng = np.random.default_rng(seed)
            if len(pools) >= 2:
                emit(subj, cond, [score_act(*act_episode(pools, rng, chrono, k)) for _ in range(episodes)])
        if ((s == subj) & dyn).sum() < 2 * 25 + 2:
            continue
        conds = [("C", False, T, 15), ("D", True, T, 15), ("E", False, U, 15), ("F", True, U, 15)]
        if low_k:
            conds += [("H-gait-k1", True, U, 1), ("H-gait-k5", True, U, 5)]
        for cond, chrono, dist, k in conds:
            if KEEP is not None and cond not in KEEP:
                continue
            rng = np.random.default_rng(seed)
            emit(subj, cond, [score_gait(*gait_episode(s, dyn, subj, dist, rng, chrono, k)) for _ in range(episodes)])
        for cond, k in (("F-own", 15), ("H-gait-k1-own", 1)):      # opt-in: own queries of F and H-gait-k1
            if named(cond):
                rng = np.random.default_rng(seed)
                emit(subj, cond, [score_gait(*own_queries(*gait_episode(s, dyn, subj, U, rng, True, k)))
                                  for _ in range(episodes)])
        for cond, dist, k in (("D-strat", T, 15), ("F-strat", U, 15), ("H-gait-k1-strat", U, 1)):
            if named(cond):      # opt-in: activity-stratified non-overlapping sampling, strata = activity labels y
                rng = np.random.default_rng(seed)
                emit(subj, cond, [score_gait(*gait_episode(s, dyn, subj, dist, rng, True, k, strata=y))
                                  for _ in range(episodes)])
        if groups is not None and named("F-gstrat"):      # R7: halves within each activity x group
            pools = {int(i): np.where((s == i) & dyn)[0] for i in [subj] + list(U)}
            score_blocks("F-gstrat", pools, subj, U, seed, episodes, score_gait, emit, subj,
                         y.astype(np.int64) * 1000 + (groups.astype(np.int64) + 1))
    if HOLD is not None and any(named(c) for c in HOLD_CONDS):      # R1
        run_holdout(s, y, dyn, tests, T, episodes, score_gait, emit)


def run_new_activities(s, y, tests, classes, episodes, score, emit, cond):
    for subj in tests:
        pools = act_pools(s, y, subj, classes)
        if len(pools) >= 2:
            rng = np.random.default_rng(episode_seed(subj))
            emit(subj, cond, [score(*act_episode(pools, rng, True)) for _ in range(episodes)])


# ------------------------------------------------------------- baselines on data.py
RESTORED = ("amccnn", "smodnn", "hdl", "idnet", "matching")     # "<name>_full": with the omitted components


def base_name(name):
    return name[:-5] if name.endswith("_full") else name


def save_models(args, ds_name, fold_key, name, states):
    """Keeps a fold's trained baseline models for later rescoring (activity-aware scoring, Part B)."""
    if args.save_baselines:
        os.makedirs(args.save_baselines, exist_ok=True)
        torch.save(states, os.path.join(args.save_baselines, "%s_%s_%d.pt" % (name, ds_name.replace(" ", ""), fold_key)))


def ocsvm_scorer(z, zq=None):
    """IDNet's one-class SVMs: one per identity on its enrolment embeddings, query to the highest decision value.

    NOTE: the IDNet paper's nu and gamma are not used here because they are not stated for this embedding;
    sklearn's defaults (RBF, nu = 0.5, gamma = "scale") are.
    """
    from sklearn.svm import OneClassSVM
    zq = z if zq is None else zq

    def f(si, sl, qi, ql):
        dec = np.stack([OneClassSVM().fit(z[si[sl == c]]).decision_function(zq[qi]) for c in range(int(sl.max()) + 1)],
                       axis=1)
        return float((dec.argmax(1) == ql).mean())
    return f


def ocsvm_verify(z_enrol, z_test):
    from sklearn.svm import OneClassSVM
    return OneClassSVM().fit(z_enrol).decision_function(z_test)


def load_models(args, ds_name, fold_key, name):
    """A fold's models saved by save_models, or None."""
    path = os.path.join(args.load_baselines, "%s_%s_%d.pt" % (name, ds_name.replace(" ", ""), fold_key)) \
        if args.load_baselines else ""
    if path and os.path.exists(path):
        print("  loaded %s" % os.path.basename(path), flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)      # our own files; mu and sd are numpy
    return None


def ridge_scores(z_s, y_s, z_q, lam=0.5):
    """protocol.score_episode's ridge head, returning the scores instead of their argmax."""
    Y = P._onehot(y_s, int(y_s.max()) + 1)
    Zs = z_s.astype(np.float64)
    d = Zs.shape[1]
    if Zs.shape[0] >= d:
        W = np.linalg.solve(Zs.T @ Zs + lam * np.eye(d), Zs.T @ Y)
    else:
        W = Zs.T @ np.linalg.solve(Zs @ Zs.T + lam * np.eye(Zs.shape[0]), Y)
    return z_q.astype(np.float64) @ W


def ocsvm_scores(z_s, y_s, z_q):
    """ocsvm_scorer's decision values: one one-class SVM per identity."""
    from sklearn.svm import OneClassSVM
    return np.stack([OneClassSVM().fit(z_s[y_s == c]).decision_function(z_q) for c in range(int(y_s.max()) + 1)],
                    axis=1)


def inferred_activity(z_act, y, s, dyn_ids, T, seed, per_class=300):
    """Each window's nearest training-subject activity mean in a method's activity embedding (cosine), as
    activity_reference does for ML-DSTA: dynamic activities only, at most per_class windows each."""
    rng = np.random.default_rng(seed)
    z = z_act / (np.linalg.norm(z_act, axis=1, keepdims=True) + 1e-8)
    ref = []
    for c in dyn_ids:
        idx = np.where((y == c) & np.isin(s, T))[0]
        m = z[rng.choice(idx, min(per_class, len(idx)), replace=False)].mean(0)
        ref.append(m / (np.linalg.norm(m) + 1e-8))
    return (z @ np.stack(ref).T).argmax(1)


def act_aware_baseline(embed_pair, scores, act_of, alphas):
    """ML-DSTA's activity-aware rule (act_aware_scorer) for a baseline, in its own spaces and with its own head.

    embed_pair(si, qi) gives the support and query identification embeddings; scores(z_s, y_s, z_q) is the
    method's head, one column per label in y_s. A query's same-activity scores come from the same head applied
    to the support windows of its inferred activity only, with the labels present there; an identity without
    such windows keeps its usual score. The score is (1 - alpha) * usual + alpha * same-activity, so alpha = 0
    is the method's own score. Returns one accuracy per alpha.
    """
    def take(z, m):
        return z[torch.as_tensor(m, device=z.device)] if torch.is_tensor(z) else z[m]

    def f(si, sl, qi, ql):
        zs, zq = embed_pair(si, qi)
        usual = scores(zs, sl, zq)
        same = usual.copy()
        sa, qa = act_of[si], act_of[qi]
        for a in np.unique(qa):
            rows, pick = qa == a, sa == a
            have = np.unique(sl[pick])
            if len(have):
                same[np.ix_(rows, have)] = scores(take(zs, pick), np.searchsorted(have, sl[pick]), take(zq, rows))
        if PRF:      # one row (accuracy, F1, precision, recall) per alpha
            preds = [((1 - al) * usual + al * same).argmax(1) for al in alphas]
            return np.array([[float((p == ql).mean()), *prf(ql, p)] for p in preds])
        return np.array([float((((1 - al) * usual + al * same).argmax(1) == ql).mean()) for al in alphas])
    return f


def run_act_aware(s, y, dyn, tests, T, V, args, emit, ds_name, score, name):
    """Scores identification with score (one accuracy per alpha) on the test subjects and, for choosing alpha, on
    the fold's validation subjects, one row per alpha, as mldsta_fold does with --act-aware."""
    alphas = [float(a) for a in args.act_aware.split(",")]
    rows = ["%s_aa%03d" % (name, round(100 * a)) for a in alphas]
    val = val_emitter(args.out[:-4] + "_val.csv", ds_name, tests)

    def no_activity(*_):
        raise ValueError("--act-aware scores identification only; pass gait --conditions")

    def split(write):
        return lambda subj, cond, accs: [write(subj, cond, [a[i] for a in accs], (n,)) for i, n in enumerate(rows)]
    run_standard(s, y, dyn, tests, T, args.episodes, no_activity, score, split(emit))
    run_standard(s, y, dyn, {v: [u for u in V if u != v] for v in V}, T, args.episodes, no_activity, score,
                 split(val), low_k=False)


def supervised_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key=0):
    """Supervised baselines. For amccnn_full cuDNN is switched off for the fold: on the GTX 1650, cuDNN picks a
    convolution with about 6.3 GB of workspace for the 384-sample reconstructed input, more than the card has,
    and Windows then pages it through system memory (2.6 s a step against 0.08 s with PyTorch's own kernels)."""
    if name != "amccnn_full":
        return _supervised_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key)
    prev = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False
    try:
        return _supervised_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key)
    finally:
        torch.backends.cudnn.enabled = prev


def _supervised_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key=0):
    off = args.train_seed_offset
    RB.set_seed(seed + off)
    rng = np.random.default_rng(seed)
    full, name = name.endswith("_full"), base_name(name)
    tr = np.where(np.isin(ds.s, T))[0]
    if HOLD is not None:      # R1: the training subjects' held-out blocks and gaps stay out of training
        tr = tr[~HOLD["excl"][tr]]
    mu = ds.X[tr].mean(axis=(0, 2), keepdims=True)
    sd = ds.X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    Z = ((ds.X - mu) / sd).astype(np.float32)
    fit, val = P.split_validation(tr, rng)
    if off:      # seed repeats: the same split, other training randomness (augmentation, GAN, PSO, SMO)
        rng = np.random.default_rng(seed + 7919 * off)
    sup_encoder = name == "mldsta_sup"      # ML-DSTA's encoder under a standard supervised loss
    cfg = dict(lr=1e-3, weight_decay=1e-4, batch_size=256, dropout=0.0) if sup_encoder else dict(M.TRAIN_DEFAULTS[name])
    in_ch = ds.X.shape[1]
    head = "proto" if sup_encoder else "ridge"
    amc = full and name == "amccnn"

    def prep(X):
        """Test-side input: AMC-CNN's reconstructed samples, deterministic, or the windows as they are."""
        return A.amc_reconstruct(X, rng, 2, deterministic=True) if amc else X

    Zp = prep(Z)

    def build(n, dropout):
        if sup_encoder:
            return M.Classifier(MP.DualStreamEncoder(in_ch, 130 * in_ch), 128, n)
        return M.build(name, in_ch, n, 128, dropout=dropout)

    def train(labels, n, a, b):
        Xa, ya = Z[a], labels[a]
        c = dict(cfg)
        if amc:      # data transformation and addition, then horizontal connection (Shi et al.)
            Xa, ya = A.amc_augment_pool(Xa, ya, rng, 1)
            Xa = A.amc_reconstruct(Xa, rng, 2)
        if full and name == "hdl":
            # PSO over lr, batch size and dropout on this model's validation accuracy, then GAN windows added
            # to the training pool; both inside the training subjects only (Subna & Kamalraj)
            def objective(lr, batch_size, dropout):
                probe = build(n, dropout)
                RB.train_supervised(probe, Xa, ya, dev, 3, bs=batch_size, lr=lr, wd=c["weight_decay"], patience=99)
                return RB.evaluate_plain(probe, Z[b], labels[b], dev)
            best, _ = RB.pso_search(objective, particles=6, iters=3, seed=seed, verbose=False)
            c.update(lr=best["lr"], batch_size=best["batch_size"], dropout=best["dropout"])
            print("    hdl_full pso (%d classes): lr %.2e, batch %d, dropout %.2f, val %.4f"
                  % (n, c["lr"], c["batch_size"], c["dropout"], best["val_acc"]), flush=True)
            classes, yi = np.unique(ya, return_inverse=True)
            gan = A.ConditionalGAN(in_ch, Xa.shape[-1], len(classes), device=str(dev)).fit(Xa, yi.astype(np.int64),
                                                                                          epochs=20)
            Xs, ys = gan.sample(max(1, int(0.25 * len(Xa) / len(classes))))
            Xa, ya = np.concatenate([Xa, Xs]), np.concatenate([ya, classes[ys]])
            del gan
        model = build(n, c["dropout"])
        RB.train_supervised(model, Xa, ya, dev, args.epochs, Xv=Zp[b], yv=labels[b], bs=c["batch_size"], lr=c["lr"],
                            wd=c["weight_decay"], min_epochs=args.epochs // 2)      # the same early-stop rule as ML-DSTA
        if full and name == "smodnn":      # Spider Monkey Optimization of the hidden layer, on validation loss
            RB.refine_with_smo(model, Zp[b], labels[b], dev, argparse.Namespace(smo_population=20, smo_iters=15,
                                                                                seed=seed, verbose=False))
        return model

    def scorer(z, zq=None):
        zq = z if zq is None else zq

        def f(si, sl, qi, ql):
            pred = P.score_episode(z[si], sl, zq[qi], head)
            acc = float((pred == ql).mean())
            return np.array([acc, *prf(ql, pred)]) if PRF else acc
        return f

    gait_scorer = ocsvm_scorer if full and name == "idnet" else scorer
    row = name + ("_full" if full else "") + ("_s%d" % off if off else "")
    dyn = np.isin(ds.y, ds.dynamic)
    stored = load_models(args, ds.name, fold_key, row)
    only = gait_only(ds.name)
    if stored is None:
        m_act = None if only or args.id_only else train(ds.y, len(ds.activities), fit, val)
        remap = {int(t): i for i, t in enumerate(T)}
        y_sub = np.asarray([remap.get(int(t), -1) for t in ds.s], dtype=np.int64)
        m_gait = train(y_sub, len(T), fit[dyn[fit]], val[dyn[val]])
        save_models(args, ds.name, fold_key, row, {"act": None if m_act is None else m_act.state_dict(),
                                                   "gait": m_gait.state_dict(), "mu": mu, "sd": sd})
    else:      # dropout is inactive in eval mode, so the PSO's choice need not be rebuilt
        m_act, m_gait = None if only else build(len(ds.activities), 0.0).to(dev), build(len(T), 0.0).to(dev)
        if stored["act"] is None:
            m_act = None
        elif not only:
            m_act.load_state_dict(stored["act"])
        m_gait.load_state_dict(stored["gait"])
    z_gait = RB.embed(m_gait, Zp, dev)
    if only:
        idnet = full and name == "idnet"
        run_sgrd(ds.s, ds.group, tests, T, args.episodes, gait_scorer(z_gait), emit, lambda idx: z_gait[idx],
                 ocsvm_verify if idnet else None)
        return
    z_act = None if m_act is None else RB.embed(m_act, Zp, dev)
    if args.act_aware:      # Part B: identification only, one row per alpha, and nothing else from this fold
        act_of = inferred_activity(z_act, ds.y, ds.s, ds.dynamic, T, seed)
        score = act_aware_baseline(lambda si, qi: (z_gait[si], z_gait[qi]),
                                   ocsvm_scores if full and name == "idnet" else ridge_scores, act_of,
                                   [float(a) for a in args.act_aware.split(",")])
        run_act_aware(ds.s, ds.y, dyn, tests, T, V, args, emit, ds.name, score, row)
        return
    run_standard(ds.s, ds.y, dyn, tests, T, args.episodes, scorer(z_act), gait_scorer(z_gait), emit, groups=ds.group)
    noisy = {}
    for kind, X in corrupted(ds.X).items() if want_noise() else ():
        Zc = prep(((X - mu) / sd).astype(np.float32))
        noisy[kind] = (None if m_act is None else scorer(z_act, RB.embed(m_act, Zc, dev)),
                       gait_scorer(z_gait, RB.embed(m_gait, Zc, dev)))
    run_controls(ds.s, ds.y, dyn, tests, args.episodes, scorer(z_act), gait_scorer(z_gait), emit, noisy,
                 lambda idx: z_gait[idx], ds.group, ds.pairs,
                 verify=ocsvm_verify if full and name == "idnet" else None)

    for i, held in enumerate(new_activity_splits(ds.name)):
        held = [ds.activities.index(c) for c in held]
        keep = [c for c in range(len(ds.activities)) if c not in held]
        lab = np.full(len(ds.y), -1, dtype=np.int64)
        for j, c in enumerate(keep):
            lab[ds.y == c] = j
        z = train(lab, len(keep), fit[lab[fit] >= 0], val[lab[val] >= 0])
        run_new_activities(ds.s, ds.y, tests, held, args.episodes, scorer(z), emit, "G%d" % i)


def episodic_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key=0):
    RB.set_seed(seed)
    row_name = name
    rng = np.random.default_rng(seed)
    tr = np.isin(ds.s, T)
    if HOLD is not None:      # R1, as in _supervised_fold
        tr &= ~HOLD["excl"]
    va = np.isin(ds.s, V)
    mu = ds.X[tr].mean(axis=(0, 2), keepdims=True)
    sd = ds.X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    Z = ((ds.X - mu) / sd).astype(np.float32)
    in_ch, seq_len = ds.X.shape[1], ds.X.shape[2]
    augs = MD.build_augmentations(seed) if name == "mada" else None

    def learner(n_way):
        if name == "protonet":
            return FS.ProtoNet(in_ch, dev, seq_len=seq_len)
        if name == "matching":
            return FS.MatchingNet(in_ch, dev, seq_len=seq_len)
        if name == "matching_full":
            return FS.MatchingNetFCE(in_ch, dev, seq_len=seq_len)
        if name == "maml":
            return FS.MAML(in_ch, n_way, dev, seq_len=seq_len)
        return MD.MADA(in_ch, n_way, dev, augs, seq_len=seq_len)

    def train(n_way, k, q, labels, a, b, groups=None):
        lr = learner(n_way)
        RB.train_mada(lr, Z[a], labels[a], dev, args.meta_epochs, rng, n_way, k, q, groups=groups,
                      episodes=args.episodes_per_epoch, Xv=Z[b], yv=labels[b],
                      min_epochs=args.meta_epochs // 2)      # the same early-stop rule as ML-DSTA
        return lr

    def scorer(lr, Zq=None):
        Zq = Z if Zq is None else Zq

        def f(si, sl, qi, ql):
            xs = torch.from_numpy(Z[si]).to(dev)
            ys = torch.from_numpy(sl).to(dev)
            xq = torch.from_numpy(Zq[qi]).to(dev)
            return float((lr.predict(xs, ys, xq).cpu().numpy() == ql).mean())
        return f

    def embedder(lr):
        net = getattr(lr.net, "encoder", lr.net)

        @torch.no_grad()
        def f(idx):
            net.eval()
            return np.concatenate([net(torch.from_numpy(Z[idx[a:a + 256]]).to(dev)).cpu().numpy()
                                   for a in range(0, len(idx), 256)])
        return f

    dyn = np.isin(ds.y, ds.dynamic)
    n_act = len(ds.activities)
    stored = load_models(args, ds.name, fold_key, row_name)
    only = gait_only(ds.name)
    if stored is None:
        act = None if only or args.id_only else train(n_act, 5, 15, ds.y, np.where(tr)[0], np.where(va)[0], groups=ds.s[tr])
        gait = train(5, 15, 10, ds.s, np.where(tr & dyn)[0], np.where(va & dyn)[0])
        save_models(args, ds.name, fold_key, row_name, {"act": None if act is None else act.state(), "gait": gait.state(),
                                                        "mu": mu, "sd": sd})
    else:
        act, gait = None if only else learner(n_act), learner(5)
        if stored["act"] is None:
            act = None
        elif not only:
            act.load(stored["act"])
        gait.load(stored["gait"])
    if only:
        if name in ("maml", "mada"):
            raise ValueError("MAML and MADA take a fixed 5-way gallery and are not run on SGRD-390")
        run_sgrd(ds.s, ds.group, tests, T, args.episodes, scorer(gait), emit, embedder(gait))
        return
    if args.act_aware:      # Part B, as in supervised_fold, with the method's own episodic head
        if name not in ("protonet", "matching", "matching_full"):
            raise ValueError("--act-aware is implemented for the metric learners only")
        act_of = inferred_activity(embedder(act)(np.arange(len(Z))), ds.y, ds.s, ds.dynamic, T, seed)
        for m in (gait.net, getattr(gait, "g_lstm", None), getattr(gait, "f_cell", None)):
            if m is not None:
                m.eval()

        @torch.no_grad()
        def pair(si, qi):      # as predict(): support and query through the encoder separately, in eval mode
            return gait.net(torch.from_numpy(Z[si]).to(dev)), gait.net(torch.from_numpy(Z[qi]).to(dev))

        @torch.no_grad()
        def head(zs, ys, zq):
            return gait._logits(zs, torch.as_tensor(ys, device=dev).long(), zq).float().cpu().numpy()
        score = act_aware_baseline(pair, head, act_of, [float(a) for a in args.act_aware.split(",")])
        run_act_aware(ds.s, ds.y, dyn, tests, T, V, args, emit, ds.name, score, row_name)
        return
    run_standard(ds.s, ds.y, dyn, tests, T, args.episodes, scorer(act), scorer(gait), emit, groups=ds.group)
    noisy = {}
    for kind, X in corrupted(ds.X).items() if want_noise() else ():
        Zc = ((X - mu) / sd).astype(np.float32)
        noisy[kind] = (None if act is None else scorer(act, Zc), scorer(gait, Zc))
    run_controls(ds.s, ds.y, dyn, tests, args.episodes, scorer(act), scorer(gait), emit, noisy,
                 embedder(gait), ds.group, ds.pairs, max_way=5 if name in ("maml", "mada") else None)

    for i, held in enumerate(new_activity_splits(ds.name)):
        held = [ds.activities.index(c) for c in held]
        keep = [c for c in range(n_act) if c not in held]
        lab = np.full(len(ds.y), -1, dtype=np.int64)
        for j, c in enumerate(keep):
            lab[ds.y == c] = j
        a, b = np.where(tr & (lab >= 0))[0], np.where(va & (lab >= 0))[0]
        lr = train(3, 5, 15, lab, a, b, groups=ds.s[a])
        run_new_activities(ds.s, ds.y, tests, held, args.episodes, scorer(lr), emit, "G%d" % i)


# --------------------------------------------------------------------------- ML-DSTA
def train_mldsta(in_ch, spec, raw, labels, subs, dyn_t, T, V, with_gait=True, shared_encoder=False, with_act=True):
    """Fold training, following mldsta_paper.main(). Activity-only when with_gait is False, and
    identification-only when with_act is False (SGRD-390: one activity, so no activity encoder is trained,
    and the identification encoder is selected on its own validation score, as under the separate rule).

    The paper's model trains one encoder per task. shared_encoder trains a single encoder on both,
    alternating their steps, and returns it under the shared rule alone.

    One training run read under each checkpoint rule, so only selection differs:
      shared    checkpoint, early stop and SWA choice on the mean of activity and gait validation,
                as in mldsta_paper.py
      separate  each encoder on its own validation score (rules "act" and "gait")
    Training continues until every rule has stopped; a rule's checkpoint and SWA freeze when it stops.
    Returns the models to load into, the adapter, and {rule: (activity state, gait state)}, with
    "separate" alone when activity-only.
    """
    C = MP.CONFIG
    device = MP.device
    train_t, val_t = torch.tensor(T, device=device), torch.tensor(V, device=device)
    assert with_act or (with_gait and not shared_encoder)
    scaler = MP.make_scaler()
    act = act_opt = swa_a = sch_a = None
    if with_act:
        act = MP.DualStreamEncoder(in_ch, spec, C['variant'], normalize=shared_encoder).to(device)
        act_opt = MP.optim.Adam(act.parameters(), lr=0.001, weight_decay=1e-4)
        MP.pretrain_model(act.pretrain_branch(), raw, labels, subs, T, C['pretrain_epochs'])
        swa_a, sch_a = AveragedModel(act), SWALR(act_opt, 0.0005)
    gait = adapter = gait_opt = swa_g = sch_g = None
    if with_gait:
        gait = act if shared_encoder else MP.DualStreamEncoder(in_ch, spec, C['variant'], normalize=True).to(device)
        adapter = MP.GaitAdapter(gait)
        how = C.get('gait_training', 'maml')
        assert how == 'maml' or not shared_encoder
        head = MP.SupHead(C['hidden_dim'], len(T), C['sup_loss']).to(device) if how == 'sup' else None
        gait_opt = act_opt if shared_encoder else MP.optim.Adam(
            list(gait.parameters()) + (list(head.parameters()) if head is not None else []),
            lr=C.get('gait_lr', 0.001), weight_decay=1e-4)
        MP.pretrain_model(gait.pretrain_branch(), raw, subs, subs, T, C['pretrain_epochs'])
        swa_g, sch_g = (swa_a, sch_a) if shared_encoder else (AveragedModel(gait), SWALR(gait_opt, 0.0005))
        if how == 'fomaml':
            fast = copy.deepcopy(gait)
        if how == 'sup':      # batches of training subjects' dynamic windows, labelled by training identity
            pool = torch.where(torch.isin(subs, train_t) & torch.isin(labels, dyn_t))[0]
            remap = torch.full((int(subs.max()) + 1,), -1, dtype=torch.long, device=device)
            remap[train_t] = torch.arange(len(T), device=device)
            batch = C['n_way_gait'] * (C['k_shot_gait'] + C['q_query_gait'])      # one episode's windows

    def validate(a, g):
        if a is None:      # identification only: run_validation_pass's gait half
            g.eval()
            accs = []
            for _ in range(C['val_episodes']):
                try:
                    sr, sl, qr, ql, _ = MP.generate_gait_episode(raw, labels, subs, val_t, dyn_classes=dyn_t)
                    accs.append(MP.evaluate_gait_episode(g, adapter, sr, sl, qr, ql)[0])
                except ValueError:
                    pass
            g.train()
            return float('nan'), float(np.mean(accs)) if accs else float('nan')
        if g is not None:
            return MP.run_validation_pass(a, g, adapter, raw, labels, subs, val_t, dyn_t)
        a.eval()
        accs = []
        with torch.no_grad():
            for _ in range(C['val_episodes']):
                try:
                    sr, sl, qr, ql, _ = MP.generate_activity_episode(raw, labels, subs, val_t)
                except ValueError:
                    continue
                logits = MP.MetaOptNetClassifier.classify(a(sr), sl, a(qr), C['ridge_penalty'])
                accs.append((torch.argmax(logits, dim=1) == ql).float().mean().item())
        a.train()
        return (float(np.mean(accs)) if accs else float('nan'),)

    def weights():
        return (copy.deepcopy(act.state_dict()) if with_act else None,
                copy.deepcopy(gait.state_dict()) if with_gait else None)

    def swa_weights():
        if (swa_a if with_act else swa_g).n_averaged.item() == 0:
            return None
        return (copy.deepcopy(swa_a.module.state_dict()) if with_act else None,
                copy.deepcopy(swa_g.module.state_dict()) if with_gait else None)

    rules = {r: dict(best=-float('inf'), bad=0, state=None, swa=None, stopped=False)
             for r in (SELECT if with_gait and with_act else ("act",) if with_act else ("gait",))}
    log = {k: [] for k in ('act_loss', 'act_grad', 'gait_loss', 'gait_grad')}
    for epoch in range(C['meta_epochs']):
        is_swa = epoch >= C['meta_epochs'] * 0.5
        for _ in range(C['episodes_per_epoch']):
            margin = min(C['arcface_margin'], C['arcface_margin'] * (epoch / (C['meta_epochs'] * 0.5)))
            if with_act:
                sr, sl, qr, ql, _ = MP.generate_activity_episode(raw, labels, subs, train_t)
                act_opt.zero_grad(set_to_none=True)
                s_e, s_c = act(sr, return_consistency=True)
                q_e, q_c = act(qr, return_consistency=True)
                logits = MP.MetaOptNetClassifier.classify(s_e, sl, q_e, C['ridge_penalty'])
                loss = MP.F.cross_entropy(logits, ql, label_smoothing=0.1)
                loss = loss + C['consistency_weight'] * ((s_c + q_c) / 2.0)
                scaler.scale(loss).backward()
                if C.get('log_grad_norm'):      # unscaling first leaves the step itself unchanged
                    scaler.unscale_(act_opt)
                    log['act_loss'].append(loss.item())
                    log['act_grad'].append(float(torch.norm(torch.stack([p.grad.detach().norm() for p in act.parameters()
                                                                         if p.grad is not None]))))
                scaler.step(act_opt)
                scaler.update()
            if with_gait and how == 'sup':
                idx = pool[torch.randint(len(pool), (batch,), device=device)]
                g_loss = MP.gait_sup_step(gait, head, gait_opt, MP.fetch(raw, idx), remap[subs[idx]], margin)
            elif with_gait:
                sr, sl, qr, ql, _ = MP.generate_gait_episode(raw, labels, subs, train_t, dyn_classes=dyn_t)
                if how == 'fomaml':
                    g_loss = MP.gait_fomaml_step(gait, gait_opt, fast, sr, sl, qr, ql, margin)
                else:
                    g_loss = MP.gait_meta_step(gait, gait_opt, sr, sl, qr, ql, margin)
            if with_gait:
                if C.get('log_grad_norm'):
                    log['gait_loss'].append(g_loss)
                    log['gait_grad'].append(MP.LAST_GRAD_NORM)
        if is_swa:
            if with_act:
                swa_a.update_parameters(act); sch_a.step()
            if with_gait and not shared_encoder:
                swa_g.update_parameters(gait); sch_g.step()
        vals = validate(act, gait)
        if C.get('log_grad_norm'):
            m = lambda k: float(np.mean(log[k])) if log[k] else float('nan')
            print("  epoch %d: act loss %.4f grad %.3f | gait loss %.4f grad %.3f | val %s" % (
                epoch + 1, m('act_loss'), m('act_grad'), m('gait_loss'), m('gait_grad'),
                " ".join("%.4f" % v for v in vals)), flush=True)
            for k in log:
                log[k].clear()
        for name, r in rules.items():
            if r['stopped']:
                continue
            score = SELECT[name](vals)
            if score > r['best']:
                r['best'], r['bad'], r['state'] = score, 0, weights()
            else:
                r['bad'] += 1
            if r['bad'] >= C['early_stop_patience'] and is_swa:
                r['stopped'], r['swa'] = True, swa_weights()
        if all(r['stopped'] for r in rules.values()):
            break
    last, last_swa = weights(), swa_weights()

    def load(state):
        if with_act:
            act.load_state_dict(state[0])
        if with_gait:
            gait.load_state_dict(state[1])

    def choose(name):
        r = rules[name]
        state, swa = r['state'] or last, r['swa'] if r['stopped'] else last_swa
        load(state)
        b = SELECT[name](validate(act, gait))
        if swa is not None:
            load(swa)
            if SELECT[name](validate(act, gait)) > b:
                return swa
        return state

    if not with_gait:
        return act, gait, adapter, {"separate": (choose("act")[0], None)}
    if not with_act:
        return act, gait, adapter, {"separate": (None, choose("gait")[1])}
    if shared_encoder:
        return act, gait, adapter, {"shared": choose("shared")}
    return act, gait, adapter, {"shared": choose("shared"), "separate": (choose("act")[0], choose("gait")[1])}


def val_emitter(path, ds_name, tests):
    """Writes scores on a fold's validation subjects, each model named with the fold's first test subject."""
    def emit(subj, cond, accs, names):
        new = not os.path.exists(path)
        acc, _ = split_metrics(accs)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            if new:
                w.writeheader()
            w.writerows(dict(dataset=ds_name, subject=subj, model="%s@%d" % (n, min(tests)), condition="VAL-" + cond,
                             acc=round(acc, 5), episodes=len(accs)) for n in names)
        print("  val s%-2d %-11s %.4f" % (subj, cond, acc), flush=True)
    return emit


@torch.no_grad()
def activity_reference(act, all_raw, lbl, sub, dyn_ids, T, seed, per_class=300):
    """Mean activity embedding of each dynamic activity, from training subjects' windows only."""
    rng = np.random.default_rng(seed)
    act.eval()
    means = []
    for c in dyn_ids:
        idx = np.where((lbl == c) & np.isin(sub, T))[0]
        idx = rng.choice(idx, min(per_class, len(idx)), replace=False)
        z = torch.cat([act(MP.fetch(all_raw, torch.as_tensor(idx[a:a + 256], device=MP.device))).float()
                       for a in range(0, len(idx), 256)])
        means.append(F.normalize(F.normalize(z, dim=1).mean(0), dim=0))
    return torch.stack(means)


def act_aware_scorer(act, gait, adapter, tensors, ref, alphas):
    """Identification with one prototype per identity and inferred activity, mixed with the usual score.

    Each support and query window gets the activity whose training-subject mean is nearest in the
    activity encoder's space. A query is compared with each identity's support windows of its own
    inferred activity, or with the usual sub-centres when that identity has none. The score is
    (1 - alpha) * usual + alpha * same-activity, so alpha = 0 is evaluate_gait_episode, drawing the
    same random numbers in the same order. Returns one accuracy per alpha.
    """
    def activity(x):
        with MP.amp_autocast():
            z = act(x)
        return (F.normalize(z.float(), dim=1) @ ref.T).argmax(1)

    def f(si, sl, qi, ql):
        s_raw, s_lab, q_raw, q_lab = tensors(si, sl, qi, ql)
        m = adapter._adapt(gait, s_raw, s_lab)
        with torch.no_grad():
            s_emb = m(s_raw)
            protos = MP.ArcFaceClassifier.compute_subcenter_prototypes(s_emb, s_lab, MP.CONFIG['k_sub_centers'])
            q = [F.normalize(e.float(), dim=1) for e in (m(q_raw), m(MP.signal_augmentation(q_raw)))]
            act.eval()
            s_act, q_act = activity(s_raw), activity(q_raw)
            n_id, n_act = protos.size(0), ref.size(0)
            p = F.normalize(protos.view(-1, protos.size(-1)).float(), dim=1)
            usual = sum(e @ p.T for e in q).view(len(q_raw), n_id, -1).max(2)[0] / 2
            s_n = F.normalize(s_emb.float(), dim=1)
            same_p = torch.zeros(n_id, n_act, s_n.size(1), device=s_n.device)
            have = torch.zeros(n_id, n_act, dtype=torch.bool, device=s_n.device)
            for c in range(n_id):
                for a in range(n_act):
                    pick = (s_lab == c) & (s_act == a)
                    if pick.any():
                        same_p[c, a] = F.normalize(s_n[pick].mean(0), dim=0)
                        have[c, a] = True
            own = same_p[:, q_act].transpose(0, 1)      # query, identity, dim
            same = sum((e.unsqueeze(1) * own).sum(2) for e in q) / 2
            same = torch.where(have[:, q_act].T, same, usual)
            return np.array([((1 - al) * usual + al * same).argmax(1).eq(q_lab).float().mean().item() for al in alphas])
    return f


def adapt_grid_scorer(gait, tensors, lrs, steps, ref_lr=0.01):
    """Meta-learning study: for each inner learning rate, one adaptation of a copy of the identification encoder
    on the support set, done as GaitAdapter._adapt does it and scored as GaitAdapter.evaluate scores, after each
    step count in steps. Step 0 is the same model at every rate, so it is scored once, under ref_lr. Returns the
    (lr, steps) cells and a scorer giving one accuracy per cell."""
    assert ref_lr in lrs
    cells = [(ref_lr, 0)] if 0 in steps else []
    cells += [(lr, t) for lr in lrs for t in steps if t > 0]
    m = copy.deepcopy(gait)
    C = MP.CONFIG

    def score(s_raw, s_lab, q_raw, q_lab):
        m.eval()
        with torch.no_grad():
            protos = MP.ArcFaceClassifier.compute_subcenter_prototypes(m(s_raw), s_lab, C['k_sub_centers'])
            return MP.score_against_prototypes(m(q_raw), m(MP.signal_augmentation(q_raw)), protos, q_lab)[0]

    def f(si, sl, qi, ql):
        s_raw, s_lab, q_raw, q_lab = tensors(si, sl, qi, ql)
        out = {}
        for lr in lrs:
            if not any(c[0] == lr for c in cells):
                continue
            m.load_state_dict(gait.state_dict())
            opt = MP.optim.SGD(m.parameters(), lr=lr)
            for t in range(max(steps) + 1):
                if (lr, t) in cells:
                    out[(lr, t)] = score(s_raw, s_lab, q_raw, q_lab)
                if t == max(steps):
                    break
                m.train()
                opt.zero_grad(set_to_none=True)
                emb, cons = m(s_raw, return_consistency=True)
                loss = MP.inner_support_loss(emb, s_lab)
                (loss + C['consistency_weight'] * cons).backward()
                opt.step()
        return np.array([out[c] for c in cells])
    return cells, f


def mldsta_fold(raw, lbl, sub, classes, dyn_ids, in_ch, spec, ds_name, tests, T, V, args, emit, seed, group=None, pairs=None):
    device = MP.device
    t0 = time.time()
    MP.set_seed(seed + args.train_seed_offset)
    all_raw = torch.from_numpy(np.ascontiguousarray(raw)).float()
    if device.type == 'cuda':
        all_raw = all_raw.pin_memory()
    labels = torch.LongTensor(lbl).to(device)
    sub_train = sub.copy()
    if HOLD is not None:      # R1: held-out blocks and gaps get no subject, so no training step can draw them
        sub_train[HOLD["excl"]] = -1
    subs = torch.LongTensor(sub_train).to(device)
    dyn_t = torch.tensor(dyn_ids, device=device)
    saved = os.path.join(args.save_dir, "%s_%s_%d.pt" % (ds_name.replace(" ", ""), args.load_from, seed)) \
        if args.load_from else None
    if args.resume_partial and not saved and args.save_dir:      # this fold's own model, when an earlier run saved it
        own = os.path.join(args.save_dir, "%s_%s_%d.pt" % (ds_name.replace(" ", ""), args.tag or "mldsta", seed))
        saved = own if os.path.exists(own) else None
    choose = args.choose_tags.split(",") if args.choose_tags else []
    model_path = lambda t: os.path.join(args.save_dir, "%s_%s_%d.pt" % (ds_name.replace(" ", ""), t, seed))
    if choose:      # meta-learning study: the fold's candidates, all trained and saved by earlier runs
        saved = model_path(choose[0])
    if saved:      # reuse a fold's trained encoders, built as train_mldsta builds them
        act = MP.DualStreamEncoder(in_ch, spec, MP.CONFIG['variant'], normalize=args.shared_encoder).to(device)
        gait = act if args.shared_encoder else MP.DualStreamEncoder(in_ch, spec, MP.CONFIG['variant'], normalize=True).to(device)
        adapter = MP.GaitAdapter(gait)
        states = torch.load(saved, map_location=device)
        print("  loaded %s" % os.path.basename(saved), flush=True)
    else:
        act, gait, adapter, states = train_mldsta(in_ch, spec, all_raw, labels, subs, dyn_t, T, V,
                                                  shared_encoder=args.shared_encoder,
                                                  with_act=not gait_only(ds_name) and not args.id_only)
        if args.id_only:      # the identification encoder alone; build an activity encoder only to keep shapes
            act = MP.DualStreamEncoder(in_ch, spec, MP.CONFIG['variant']).to(device)
        print("  trained in %.1f min" % ((time.time() - t0) / 60), flush=True)
    if args.fixed_score_seed:      # scoring draws from torch's generator; fix it so loaded and trained models match
        MP.set_seed(seed + 7)
    if args.save_dir and not saved:
        os.makedirs(args.save_dir, exist_ok=True)
        torch.save(states, os.path.join(args.save_dir, "%s_%s_%d.pt" % (ds_name.replace(" ", ""), args.tag or "mldsta", seed)))
    if args.train_only:
        return

    def tensors(si, sl, qi, ql, q_raw=None):
        return (MP.fetch(all_raw, torch.as_tensor(si, device=device)), torch.as_tensor(sl, device=device).long(),
                MP.fetch(all_raw if q_raw is None else q_raw, torch.as_tensor(qi, device=device)),
                torch.as_tensor(ql, device=device).long())

    def act_scorer(model, q_raw=None):
        return lambda si, sl, qi, ql: MP.evaluate_activity_task(model, *tensors(si, sl, qi, ql, q_raw))[0]

    def gait_scorer(q_raw=None):
        if PRF:      # evaluate_gait_episode returns accuracy, F1, precision, recall
            return lambda si, sl, qi, ql: np.array(MP.evaluate_gait_episode(gait, adapter, *tensors(si, sl, qi, ql, q_raw)))
        return lambda si, sl, qi, ql: MP.evaluate_gait_episode(gait, adapter, *tensors(si, sl, qi, ql, q_raw))[0]

    @torch.no_grad()
    def embed(idx):
        gait.eval()
        return np.concatenate([gait(MP.fetch(all_raw, torch.as_tensor(idx[a:a + 256], device=device))).cpu().numpy()
                               for a in range(0, len(idx), 256)])

    score_gait = gait_scorer()
    if gait_only(ds_name):      # SGRD-390: the identification encoder alone, under the separate rule
        gait.load_state_dict(states["separate"][1])
        names = (mldsta_row(args.tag, "separate"),)
        run_sgrd(sub, group, tests, T, args.episodes, score_gait, lambda subj, cond, accs: emit(subj, cond, accs, names),
                 embed)
        return
    dyn = np.isin(lbl, dyn_ids)
    bad = {k: torch.from_numpy(v).float() for k, v in corrupted(raw).items()} if want_noise() else {}
    if device.type == 'cuda':
        bad = {k: v.pin_memory() for k, v in bad.items()}
    val = val_emitter(args.out[:-4] + "_val.csv", ds_name, tests) if args.score_val else None
    val_tests = {v: [u for u in V if u != v] for v in V}
    val_eps = args.val_episodes or args.episodes
    if choose:      # keep the candidate with the highest validation identification (F, standard adaptation)
        means = []
        for t in choose:
            st = torch.load(model_path(t), map_location=device)
            gait.load_state_dict(st["separate"][1])
            accs = []
            for v, U in val_tests.items():
                if ((sub == v) & dyn).sum() >= 2 * 25 + 2:
                    rng = np.random.default_rng(episode_seed(v))
                    accs += [score_gait(*gait_episode(sub, dyn, v, U, rng, True)) for _ in range(val_eps)]
            means.append(float(np.mean(accs)))
            print("  candidate %s: validation F %.4f" % (t, means[-1]), flush=True)
        pick = choose[int(np.argmax(means))]      # ties go to the first in the protocol's order
        states = torch.load(model_path(pick), map_location=device)
        path = args.out[:-4] + "_choice.csv"
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["dataset", "fold_first_test", "chosen"] + choose)
            w.writerow([ds_name, min(tests), pick] + ["%.5f" % m for m in means])
        print("  chose %s" % pick, flush=True)
    if args.adapt_grid:      # identification (F) after 0..n adaptation steps at several inner learning rates
        lrs, steps = ([float(x) for x in part.split(",")] for part in args.adapt_grid.split(";"))
        gait.load_state_dict(states["separate"][1])
        cells, score = adapt_grid_scorer(gait, tensors, lrs, [int(s) for s in steps])
        rows = ["%s_g%03ds%02d" % (mldsta_row(args.tag, "separate"), round(1000 * lr), t) for lr, t in cells]

        def no_activity(*_):
            raise ValueError("--adapt-grid scores identification only; pass --conditions F")

        def split(write):
            return lambda subj, cond, accs: [write(subj, cond, [a[i] for a in accs], (n,)) for i, n in enumerate(rows)]
        run_standard(sub, lbl, dyn, tests, T, args.episodes, no_activity, score, split(emit))
        if val:
            run_standard(sub, lbl, dyn, val_tests, T, val_eps, no_activity, score, split(val), low_k=False)
        return
    if args.act_aware:      # identification only, one row per alpha, and nothing else from this fold
        alphas = [float(a) for a in args.act_aware.split(",")]

        def no_activity(*_):
            raise ValueError("--act-aware scores identification only; pass gait --conditions")
        for rule, (sa, sg) in states.items():
            if rule not in args.rules.split(","):
                continue
            act.load_state_dict(sa)
            gait.load_state_dict(sg)
            score = act_aware_scorer(act, gait, adapter, tensors,
                                     activity_reference(act, all_raw, lbl, sub, dyn_ids, T, seed), alphas)
            rows = ["mldsta_%s%03d_%s" % (args.tag, round(100 * a), rule) for a in alphas]

            def split(write):
                return lambda subj, cond, accs: [write(subj, cond, [a[i] for a in accs], (n,)) for i, n in enumerate(rows)]
            run_standard(sub, lbl, dyn, tests, T, args.episodes, no_activity, score, split(emit))
            if val:
                run_standard(sub, lbl, dyn, val_tests, T, args.episodes, no_activity, score, split(val), low_k=False)
        return
    for rule, (sa, sg) in states.items():
        if rule not in args.rules.split(","):
            continue
        if sa is not None:      # None when trained with --id-only
            act.load_state_dict(sa)
        gait.load_state_dict(sg)
        names = (mldsta_row(args.tag, rule),)
        scored = lambda subj, cond, accs: emit(subj, cond, accs, names)
        run_standard(sub, lbl, dyn, tests, T, args.episodes, act_scorer(act), score_gait, scored, groups=group)
        if val:      # the same episodes on the fold's validation subjects, for choosing a configuration
            run_standard(sub, lbl, dyn, val_tests, T, args.episodes, act_scorer(act), score_gait,
                         lambda subj, cond, accs: val(subj, cond, accs, names), low_k=False)
        if rule != "separate" and not args.shared_encoder:      # controls on the main result only
            continue
        noisy = {k: (act_scorer(act, v), gait_scorer(v)) for k, v in bad.items()}
        run_controls(sub, lbl, dyn, tests, args.episodes, act_scorer(act), score_gait, scored, noisy, embed, group, pairs)
        kept = MP.CONFIG['inner_steps']
        for steps in (0, 1, 10):
            if wanted("F-steps%d" % steps):
                MP.CONFIG['inner_steps'] = steps
                for subj, U in tests.items():
                    if ((sub == subj) & dyn).sum() >= 52:
                        rng = np.random.default_rng(episode_seed(subj))
                        scored(subj, "F-steps%d" % steps, [score_gait(*gait_episode(sub, dyn, subj, U, rng, True)) for _ in range(args.episodes)])
        MP.CONFIG['inner_steps'] = kept
    del act, gait, adapter, states, bad
    names = [str(c).lower() for c in classes]
    for i, held in enumerate(new_activity_splits(ds_name)):
        held = [names.index(c.lower()) for c in held]
        keep = [c for c in range(len(names)) if c not in held]
        mask = np.isin(lbl, keep)
        lab = np.full(len(lbl), -1, dtype=np.int64)
        for j, c in enumerate(keep):
            lab[lbl == c] = j
        MP.set_seed(seed + 1 + i)      # so this training doesn't depend on how many episodes were scored before it
        act_g, _, _, st = train_mldsta(in_ch, spec, all_raw[mask], torch.LongTensor(lab[mask]).to(device),
                                       torch.LongTensor(sub[mask]).to(device), dyn_t, T, V, with_gait=False)
        act_g.load_state_dict(st["separate"][0])      # no gait encoder here, so both rules read the same
        run_new_activities(sub, lbl, tests, held, args.episodes, act_scorer(act_g), emit, "G%d" % i)
        del act_g, st
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------ main
def mldsta_row(tag, rule):
    return "mldsta_%s%s" % (tag + "_" if tag else "", rule)


def finished(path, partial=False):
    """The (dataset, subject, model) triples with a _done row; the file keeps only their rows. With partial,
    rows of unfinished folds stay as well, less a last line cut off mid-write, and come back second as
    (dataset, subject, model, condition)."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
        return set(), set()
    with open(path, newline="") as fh:
        text = fh.read()
    if partial and not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    rows = list(csv.DictReader(io.StringIO(text)))
    done = {(r["dataset"], int(r["subject"]), r["model"]) for r in rows if r["condition"] == "_done"}
    owned = lambda r: ((r["dataset"], int(r["subject"]), re.sub(r"_aa\d{3}$|_g\d{3}s\d{2}$", "", r["model"])) in done
                       or (r["dataset"], int(r["subject"]), r["model"]) in done)
    rest = [r for r in rows if partial and not owned(r) and r["condition"] != "_done"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()      # a baseline's --act-aware rows, <name>_aaNNN, belong to its _done row <name>
        w.writerows(r for r in rows if owned(r))
        w.writerows(rest)
    return done, {(r["dataset"], int(r["subject"]), r["model"], r["condition"]) for r in rest}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results_audit", "strict_eval_perfold.csv"))
    ap.add_argument("--datasets", default="uci,wisdm")
    ap.add_argument("--methods", default="mccnngru,protonet,matching,mldsta")
    ap.add_argument("--stride", type=int, default=5, help="use every n-th subject as a fold")
    ap.add_argument("--max-folds", type=int, default=6)
    ap.add_argument("--pretrain-batch", type=int, default=0, help="ML-DSTA pre-training batch, 0 for the backend's "
                                                                    "choice; 128 matches the 4 GB laptop on a larger GPU")
    ap.add_argument("--resume-partial", action="store_true", help="keep an unfinished fold's rows and score only "
                                                                   "what is missing (run_sgrd)")
    ap.add_argument("--folds", default="", help="comma list of fold numbers (from 1) to run, empty for all; each "
                                                "fold is seeded from its own subjects, so folds can run in parallel")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=50, help="supervised baselines")
    ap.add_argument("--meta-epochs", type=int, default=30, help="tuned setting, tune_mldsta.csv")
    ap.add_argument("--episodes-per-epoch", type=int, default=50)
    ap.add_argument("--conditions", default="", help="comma list to score, empty for all")
    ap.add_argument("--train-subjects", type=int, default=0, help="training subjects per fold, 0 for all")
    ap.add_argument("--subject-folds", type=int, default=0, help="n folds of test subjects, 0 for leave-one-out")
    ap.add_argument("--tag", default="", help="names the ML-DSTA variant in the result rows")
    ap.add_argument("--rules", default="shared,separate", help="ML-DSTA selection rules to score")
    ap.add_argument("--variant", default="full", help="ML-DSTA ablation: full, spectral, temporal, concat, and for the "
                    "fusion study concatmlp, gated, film, noblend, noattn, nomult")
    ap.add_argument("--consistency-weight", type=float, default=None, help="ML-DSTA rho, default the paper's 0.05")
    ap.add_argument("--train-seed-offset", type=int, default=0, help="added to the fold's training seed only; "
                    "episodes are unchanged (fusion study, seed repeats)")
    ap.add_argument("--log-training", action="store_true", help="print ML-DSTA's per-epoch loss, gradient norm and "
                    "validation scores")
    ap.add_argument("--inner-steps", type=int, default=5, help="ML-DSTA inner steps, in training and test")
    ap.add_argument("--k-sub", type=int, default=2, help="ML-DSTA sub-centres per identity")
    ap.add_argument("--shared-encoder", action="store_true", help="one ML-DSTA encoder for both tasks")
    ap.add_argument("--no-gravity", action="store_true", help="ML-DSTA on UCI without the total-acceleration channels")
    ap.add_argument("--save-dir", default="", help="keep each fold's trained ML-DSTA weights here")
    ap.add_argument("--load-from", default="", help="load each fold's ML-DSTA weights from --save-dir under this tag")
    ap.add_argument("--score-val", action="store_true", help="also score ML-DSTA on each fold's validation subjects")
    ap.add_argument("--fixed-score-seed", action="store_true", help="reseed torch before scoring ML-DSTA")
    ap.add_argument("--act-aware", default="", help="comma list of alphas: score ML-DSTA identification with "
                                                     "activity-aware prototypes (act_aware_scorer), one row each")
    ap.add_argument("--save-baselines", default="", help="keep each fold's trained baseline models here")
    ap.add_argument("--load-baselines", default="", help="load each fold's baseline models from here when saved, "
                                                         "and train them otherwise")
    ap.add_argument("--gait-training", default="maml", choices=["maml", "fomaml", "sup"],
                    help="meta-learning study: how ML-DSTA's identification encoder is trained")
    ap.add_argument("--sup-loss", default="ce", choices=["ce", "arc"], help="with --gait-training sup")
    ap.add_argument("--gait-lr", type=float, default=0.001, help="Adam learning rate of the identification encoder")
    ap.add_argument("--id-only", action="store_true", help="train the identification model only (ML-DSTA and, "
                    "for R1, the baselines)")
    ap.add_argument("--holdout-frac", type=float, default=0.0, help="R1: hold out the last fraction of each training "
                    "subject's windows per dynamic activity (holdout_masks)")
    ap.add_argument("--channels", default="full", choices=["full", "nograv", "gframe", "acc4"],
                    help="R5, R9: channel_variant")
    ap.add_argument("--train-only", action="store_true", help="train and save each fold's ML-DSTA, score nothing")
    ap.add_argument("--choose-tags", default="", help="comma list of saved ML-DSTA tags; per fold, load the one "
                    "with the highest validation F (standard adaptation), ties to the first")
    ap.add_argument("--adapt-grid", default="", help="'lr,lr,...;steps,steps,...': score ML-DSTA identification "
                    "(F) after each step count at each inner learning rate, one row per cell")
    ap.add_argument("--val-episodes", type=int, default=0, help="episodes per validation subject, 0 for --episodes")
    ap.add_argument("--prf", action="store_true", help="also record macro F1, precision and recall per episode, "
                    "written as means to <out>_prf.csv (supervised baselines, their activity-aware scoring and "
                    "ML-DSTA's standard scoring)")
    ap.add_argument("--loo-inner", action="store_true", help="self-inclusion check: leave-one-out own-identity "
                    "prototypes in every inner-loop step (MP.loo_support_loss), in training and at test time")
    args = ap.parse_args()

    global KEEP, SCORED, PRF, HOLD
    KEEP =set(args.conditions.split(",")) if args.conditions else None
    PRF = args.prf
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MP.CONFIG.update(meta_epochs=args.meta_epochs, episodes_per_epoch=args.episodes_per_epoch, variant=args.variant,
                     inner_steps=args.inner_steps, k_sub_centers=args.k_sub, log_grad_norm=args.log_training,
                     gait_training=args.gait_training, sup_loss=args.sup_loss, gait_lr=args.gait_lr,
                     loo_inner=args.loo_inner)
    if args.consistency_weight is not None:
        MP.CONFIG['consistency_weight'] = args.consistency_weight
    MP.configure_backend()
    if args.pretrain_batch:      # configure_backend picks 128 below 6 GB of VRAM and 256 above
        MP.CONFIG['pretrain_batch'] = args.pretrain_batch
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done, partial = finished(args.out, args.resume_partial)
    methods = args.methods.split(",")

    for key in args.datasets.split(","):
        ds = D.load(key, SOURCES[key])
        if args.channels != "full":      # R5, R9
            ds = dataclasses.replace(ds, X=channel_variant(ds.X, args.channels, LAYOUT[key]))
        print(ds, flush=True)
        if key == "uci":
            raw, lbl, sub, classes = MP.load_uci("UCI HAR Dataset")
            dyn_ids = [i for i, n in enumerate(classes) if 'walking' in n.lower()]
            if args.no_gravity:      # ML-DSTA's loader puts total acceleration first; see loader_compare
                raw = raw[:, 3:]
            if args.channels != "full":
                raw = channel_variant(raw, args.channels, LAYOUT["mp_uci"])
            if args.holdout_frac:      # the R1 masks are built on data.py's windows
                assert np.array_equal(sub, ds.s), "ML-DSTA's UCI windows are not in data.py's order"
        else:
            raw, lbl, sub, classes = ds.X, ds.y, ds.s, ds.activities
            dyn_ids = list(ds.dynamic)
        in_ch, spec = raw.shape[1], 130 * raw.shape[1]
        subjects = np.unique(ds.s)
        folds = subject_folds(subjects, args.subject_folds) if args.subject_folds else [[int(t)] for t in subjects[::args.stride]]
        for fold_no, test in enumerate(folds[:args.max_folds]):
            if args.folds and fold_no + 1 not in {int(f) for f in args.folds.split(",")}:
                continue
            seed = episode_seed(test[0])
            order = np.random.default_rng(seed).permutation([int(t) for t in subjects if t not in test]).tolist()
            if args.subject_folds:      # each test subject's unseen distractors are the others in its fold
                rest = order
                tests = {t: [o for o in test if o != t] for t in test}
            else:
                rest = order[N_UNSEEN:]
                tests = {test[0]: order[:N_UNSEEN]}
            n_val = max(2, int(len(rest) * MP.CONFIG['val_split_ratio']))
            V, T = rest[:n_val], rest[n_val:]
            if args.train_subjects:
                T = limit_subjects(ds.s, np.isin(ds.y, ds.dynamic), T, args.train_subjects)
            HOLD = holdout_masks(ds.s, ds.y, ds.dynamic, T, args.holdout_frac) if args.holdout_frac else None

            for name in methods:
                rows = tuple(mldsta_row(args.tag, r) for r in args.rules.split(",")) if name == "mldsta" else \
                    (name + ("_s%d" % args.train_seed_offset if args.train_seed_offset else ""),)
                if (ds.name, test[-1], rows[0]) in done:      # _done goes in last, once the whole fold is scored
                    continue
                SCORED = {(p[1], p[3]) for p in partial if p[0] == ds.name and p[2] == rows[0] and p[1] in test}
                if SCORED:
                    print("%s fold %d %s: resuming, %d (subject, condition) pairs kept" % (
                        ds.name, fold_no + 1, name, len(SCORED)), flush=True)

                def emit(subj, cond, accs, names=rows):
                    acc, m = split_metrics(accs)
                    with open(args.out, "a", newline="") as fh:
                        csv.DictWriter(fh, FIELDS).writerows(dict(
                            dataset=ds.name, subject=subj, model=n, condition=cond,
                            acc=round(acc, 5), episodes=len(accs)) for n in names)
                    if m is not None:      # --prf: macro F1, precision and recall, means over the episodes
                        path = args.out[:-4] + "_prf.csv"
                        new = not os.path.exists(path)
                        with open(path, "a", newline="") as fh:
                            w = csv.DictWriter(fh, PRF_FIELDS)
                            if new:
                                w.writeheader()
                            w.writerows(dict(dataset=ds.name, subject=subj, model=n, condition=cond,
                                             f1=round(float(m[0]), 5), precision=round(float(m[1]), 5),
                                             recall=round(float(m[2]), 5), episodes=len(accs)) for n in names)
                    print("  s%-2d %-15s %-11s %.4f  %.1f min" % (subj, "+".join(names)[:15], cond, acc,
                                                                  (time.time() - t0) / 60), flush=True)

                t0 = time.time()
                if name == "mldsta":
                    mldsta_fold(raw, lbl, sub, classes, dyn_ids, in_ch, spec, ds.name, tests, T, V, args, emit, seed,
                                ds.group, ds.pairs)
                elif name in ("protonet", "matching", "matching_full", "maml", "mada"):
                    episodic_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_no)
                else:
                    supervised_fold(ds, name, tests, T, V, args, emit, seed, dev, fold_no)
                for subj in test:
                    emit(subj, "_done", [0.0])
                print("%s fold %d %s done, %.1f min" % (ds.name, fold_no + 1, name, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
