"""Trains the baselines under the paper's LOSO protocol and writes per-fold results.

Example
-------
    python run_baselines.py --dataset uci   --root /data/UCI_HAR_Dataset --out results/
    python run_baselines.py --dataset wisdm --root /data/WISDM_ar_v1.1_raw.txt --out results/
    python run_baselines.py --dataset synthetic --epochs 2 --episodes 20 --out /tmp/smoke

Tier-1 baselines from the Related Work section (CNN-LSTM [30], MC-CNN-GRU [11],
CL-GAN [20], MADA [7]):

    python run_baselines.py --dataset uci --root "UCI HAR Dataset" --models tier1 --out results_tier1

Writes <out>/<dataset>_perfold.csv for the default five models, or
<out>/<dataset>_<models>_perfold.csv for any other selection, with one row per
(model, task, fold), and prints the summary table in the same layout as Table 6.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import augment as A
import data as D
import mada as MD
import models as M
import protocol as P
from pso import pso_search
from smo import smo_optimize


DEFAULT_MODELS = "blstm,hdl,wisnet,amccnn,smodnn"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_supervised(model, X, y, dev, epochs, bs=256, lr=1e-3, wd=1e-4,
                     Xv=None, yv=None, patience=3, min_epochs=0, verbose=False):
    """bs/lr/wd default to the values reported in each baseline's paper."""
    """Standard supervised training on the meta-training pool of the current fold."""
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    best, best_state, bad = -1.0, None, 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for a in range(0, len(perm), bs):
            idx = perm[a:a + bs]
            if len(idx) < 2:
                # a trailing batch of one window breaks BatchNorm over [B, D] features
                continue
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad()
            logits, _ = model(xb)
            loss = lossf(logits, yb)
            aux = getattr(getattr(model, "encoder", None), "aux_loss", None)
            if aux is not None:      # new method study candidates (models.MCCNNGRUFFT, MCCNNGRUVC); none otherwise
                loss = loss + aux(xb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)

        if Xv is not None and len(Xv):
            acc = evaluate_plain(model, Xv, yv, dev)
            if verbose:
                print("      epoch %2d  loss %.4f  val %.4f" % (ep + 1, tot / len(Xt), acc))
            if acc > best:
                best, bad = acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience and ep >= min_epochs:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_plain(model, X, y, dev, bs=512):
    model.eval()
    correct = 0
    for a in range(0, len(X), bs):
        xb = torch.from_numpy(X[a:a + bs]).to(dev)
        pred = model(xb)[0].argmax(1).cpu().numpy()
        correct += int((pred == y[a:a + bs]).sum())
    return correct / max(len(X), 1)


def nt_xent(z1, z2, tau):
    """SimCLR normalised-temperature cross-entropy over a batch of positive pairs."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = len(z1)
    sim = (z @ z.T) / tau
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def pretrain_contrastive(model, X, dev, epochs, rng, bs=256, lr=1e-3, tau=0.2,
                         verbose=False):
    """Self-supervised contrastive pre-training of model.encoder (Jahangir et al. [20]).

    Two augmented views per window (augment.augment_batch), a 2-layer projection head
    that is discarded afterwards, NT-Xent loss. Labels are never used, so the encoder can be
    shared by the activity and gait branches of the same fold.
    """
    enc = model.encoder.to(dev).train()
    d = model.head.in_features
    proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=lr)
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        tot, nb = 0.0, 0
        for a in range(0, len(perm), bs):
            idx = perm[a:a + bs]
            if len(idx) < 2:
                continue
            v1 = torch.from_numpy(A.augment_batch(X[idx], rng)).float().to(dev)
            v2 = torch.from_numpy(A.augment_batch(X[idx], rng)).float().to(dev)
            opt.zero_grad()
            loss = nt_xent(proj(enc(v1)), proj(enc(v2)), tau)
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
        if verbose:
            print("      contrastive epoch %2d  loss %.4f" % (ep + 1, tot / max(nb, 1)))
    return model


def _sample_task(y, rng, n_way, k_shot, q_query, groups=None, tries=20):
    """Episode from the training pool; with `groups`, all windows come from one group
    (one subject), mirroring the single-subject activity episodes used at test time."""
    for _ in range(tries):
        pool = np.arange(len(y))
        if groups is not None:
            pool = np.where(groups == rng.choice(np.unique(groups)))[0]
        ep = P.sample_activity_episode(y, pool, rng, n_way, k_shot, q_query)
        if ep is not None:
            return ep
    return None


def _task_tensors(X, task, dev):
    si, sl, qi, ql = task
    return (torch.from_numpy(X[si]).to(dev), torch.from_numpy(sl).to(dev),
            torch.from_numpy(X[qi]).to(dev), ql)


def train_mada(learner, X, y, dev, epochs, rng, n_way, k_shot, q_query, groups=None,
               episodes=100, Xv=None, yv=None, val_episodes=20, patience=3, min_epochs=0,
               verbose=False):
    """Meta-trains a mada.MADA learner (Algorithm 1 of [7]) on the fold's training pool.

    Early stopping on episodic accuracy over the validation split, as for the supervised
    baselines. Validation tasks pool all validation windows: the 20% split rarely holds K + Q
    windows per class for a single subject. An epoch with no drawable validation task does
    not count towards early stopping.
    """
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        tot, nb = 0.0, 0
        for _ in range(episodes):
            task = _sample_task(y, rng, n_way, k_shot, q_query, groups)
            if task is None:
                continue
            xs, ys, xq, yq = _task_tensors(X, task, dev)
            tot += learner.meta_step(xs, ys, xq, torch.from_numpy(yq).to(dev))
            nb += 1

        if Xv is None or not len(Xv):
            continue
        accs = []
        for _ in range(val_episodes):
            task = _sample_task(yv, rng, n_way, k_shot, q_query)
            if task is None:
                continue
            xs, ys, xq, yq = _task_tensors(Xv, task, dev)
            accs.append(float((learner.predict(xs, ys, xq).cpu().numpy() == yq).mean()))
        if not accs:
            continue
        acc = float(np.mean(accs))
        if verbose:
            print("      meta-epoch %2d  loss %.4f  val %.4f" % (ep + 1, tot / max(nb, 1), acc))
        if acc > best:
            best, bad, best_state = acc, 0, learner.state()
        else:
            bad += 1
            if bad >= patience and ep >= min_epochs:
                break
    if best_state is not None:
        learner.load(best_state)
    return learner


def run_fold_mada(ds, fold, held_out, args, dev, rows, rng, Xtr, Xte, Xall, train_idx,
                  test_idx, fit_idx, val_idx):
    """MADA [7] on one LOSO fold. Unlike the embedding baselines, MADA classifies each test
    episode with its own adapted network (its meta-test phase), not the shared ridge head."""
    in_ch, seq_len = ds.X.shape[1], ds.X.shape[2]
    augs = MD.build_augmentations(args.seed)
    kw = dict(inner_lr=args.mada_inner_lr, inner_steps=args.mada_inner_steps,
              lr=M.TRAIN_DEFAULTS["mada"]["lr"], aug_sample=args.mada_aug_sample,
              seq_len=seq_len)
    s_tr, y_act = ds.s[train_idx], ds.y[train_idx]

    # ---- activity branch: single-subject training tasks, as at test time
    act = MD.MADA(in_ch, args.act_way, dev, augs, **kw)
    train_mada(act, Xtr[fit_idx], y_act[fit_idx], dev, args.epochs, rng, args.act_way,
               args.act_k, args.act_q, groups=s_tr[fit_idx], episodes=args.meta_episodes,
               Xv=Xtr[val_idx], yv=y_act[val_idx], verbose=args.verbose)
    if args.verbose:
        print("      learned augmentation weights (rel. identity):",
              {k: round(v, 2) for k, v in act.weight_summary().items()})
    accs, y_local = [], ds.y[test_idx]
    for _ in range(args.episodes):
        ep = P.sample_activity_episode(y_local, np.arange(len(test_idx)), rng,
                                       args.act_way, args.act_k, args.act_q)
        if ep is None:
            continue
        xs, ys, xq, yq = _task_tensors(Xte, ep, dev)
        pred = act.predict(xs, ys, xq).cpu().numpy()
        accs.append(P.episode_metrics(yq, pred, int(ep[1].max()) + 1))
    _record(rows, "mada", ds.name, "HAR", fold, held_out, accs)

    # ---- gait branch: training identities are the meta-training subjects
    train_subjects = np.unique(s_tr)
    remap = {int(s): i for i, s in enumerate(train_subjects)}
    y_sub = np.asarray([remap[int(s)] for s in s_tr], dtype=np.int64)
    dyn_tr = np.isin(y_act, ds.dynamic)
    g_fit, g_val = fit_idx[dyn_tr[fit_idx]], val_idx[dyn_tr[val_idx]]
    gait = MD.MADA(in_ch, args.gait_way, dev, augs, **kw)
    train_mada(gait, Xtr[g_fit], y_sub[g_fit], dev, args.epochs, rng, args.gait_way,
               args.gait_k, args.gait_q, episodes=args.meta_episodes,
               Xv=Xtr[g_val], yv=y_sub[g_val], verbose=args.verbose)
    accs = []
    for _ in range(args.episodes):
        ep = P.sample_gait_episode(ds.s, ds.y, held_out, train_subjects, ds.dynamic, rng,
                                   args.gait_way, args.gait_k, args.gait_q)
        if ep is None:
            continue
        xs, ys, xq, yq = _task_tensors(Xall, ep, dev)
        pred = gait.predict(xs, ys, xq).cpu().numpy()
        accs.append(P.episode_metrics(yq, pred, int(ep[1].max()) + 1))
    _record(rows, "mada", ds.name, "GAIT-UI", fold, held_out, accs)


@torch.no_grad()
def embed(model, X, dev, bs=512):
    model.eval()
    out = []
    for a in range(0, len(X), bs):
        xb = torch.from_numpy(X[a:a + bs]).to(dev)
        out.append(model.encoder(xb).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def run_fold(ds, model_name, fold, held_out, args, dev, rows):
    rng = np.random.default_rng(args.seed + 1000 * fold)
    test_mask = ds.s == held_out
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    train_subjects = np.unique(ds.s[train_idx])

    Xtr_raw = ds.X[train_idx]
    mu = Xtr_raw.mean(axis=(0, 2), keepdims=True)
    sd = Xtr_raw.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr = ((Xtr_raw - mu) / sd).astype(np.float32)
    Xte = ((ds.X[test_idx] - mu) / sd).astype(np.float32)
    Xall = ((ds.X - mu) / sd).astype(np.float32)

    fit_idx, val_idx = P.split_validation(np.arange(len(train_idx)), rng)
    in_ch = ds.X.shape[1]
    if model_name == "mada":
        return run_fold_mada(ds, fold, held_out, args, dev, rows, rng, Xtr, Xte, Xall,
                             train_idx, test_idx, fit_idx, val_idx)

    cfg = dict(M.TRAIN_DEFAULTS[model_name])

    # ---- activity branch -------------------------------------------------
    y_act = ds.y[train_idx]
    Xfit, yfit = Xtr[fit_idx], y_act[fit_idx]

    if args.gan_epochs and model_name in ("hdl", "contrastive"):
        # GAN-based synthetic augmentation, fitted on this fold's meta-training pool only.
        # For CL-GAN [20] this conditional GAN stands in for the paper's TimeGAN.
        gan = A.ConditionalGAN(in_ch, Xfit.shape[-1], len(ds.activities),
                               device=str(dev)).fit(Xfit, yfit, epochs=args.gan_epochs,
                                                    verbose=args.verbose)
        n_per_class = max(1, int(args.gan_ratio * len(Xfit) / len(ds.activities)))
        Xs, ys = gan.sample(n_per_class)
        Xfit = np.concatenate([Xfit, Xs])
        yfit = np.concatenate([yfit, ys])
    if args.augment and model_name == "hdl":
        Xa = A.augment_batch(Xtr[fit_idx], rng)
        Xfit = np.concatenate([Xfit, Xa])
        yfit = np.concatenate([yfit, y_act[fit_idx]])

    if model_name == "amccnn":
        # data transformation + data addition on the training pool (Shi et al.)
        Xfit, yfit = A.amc_augment_pool(Xfit, yfit, rng, args.amc_copies)
        if args.amc_concat:
            Xfit = A.amc_reconstruct(Xfit, rng, args.amc_concat)
            Xte = A.amc_reconstruct(Xte, rng, args.amc_concat, deterministic=True)
            Xall = A.amc_reconstruct(Xall, rng, args.amc_concat, deterministic=True)

    if args.pso and model_name == "hdl":
        def objective(lr, batch_size, dropout):
            probe = M.build(model_name, in_ch, len(ds.activities), args.dim, dropout=dropout)
            train_supervised(probe, Xfit, yfit, dev, args.pso_epochs, bs=batch_size,
                             lr=lr, wd=cfg["weight_decay"], patience=99)
            return evaluate_plain(probe, Xtr[val_idx], y_act[val_idx], dev)

        best, _ = pso_search(objective, particles=args.pso_particles, iters=args.pso_iters,
                             seed=args.seed + fold, verbose=args.verbose)
        cfg.update(lr=best["lr"], batch_size=best["batch_size"], dropout=best["dropout"])

    act_model = M.build(model_name, in_ch, len(ds.activities), args.dim,
                        dropout=cfg["dropout"])
    pretrained_encoder = None
    if model_name == "contrastive":
        pretrain_contrastive(act_model, Xtr[fit_idx], dev, args.cl_epochs, rng,
                             bs=cfg["batch_size"], lr=cfg["lr"], tau=args.cl_temp,
                             verbose=args.verbose)
        pretrained_encoder = {k: v.detach().clone()
                              for k, v in act_model.encoder.state_dict().items()}
    train_supervised(act_model, Xfit, yfit, dev, args.epochs, bs=cfg["batch_size"],
                     lr=cfg["lr"], wd=cfg["weight_decay"],
                     Xv=Xtr[val_idx], yv=y_act[val_idx], verbose=args.verbose)
    if args.smo and model_name == "smodnn":
        refine_with_smo(act_model, Xtr[val_idx], y_act[val_idx], dev, args)
    z_test = embed(act_model, Xte, dev)

    accs = []
    y_local = ds.y[test_idx]
    for _ in range(args.episodes):
        ep = P.sample_activity_episode(y_local, np.arange(len(test_idx)), rng,
                                       args.act_way, args.act_k, args.act_q)
        if ep is None:
            continue
        si, sl, qi, ql = ep
        pred = P.score_episode(z_test[si], sl, z_test[qi], args.head)
        accs.append(P.episode_metrics(ql, pred, int(sl.max()) + 1))
    _record(rows, model_name, ds.name, "HAR", fold, held_out, accs)

    # ---- gait branch -----------------------------------------------------
    remap = {int(s): i for i, s in enumerate(train_subjects)}
    y_sub = np.asarray([remap[int(s)] for s in ds.s[train_idx]], dtype=np.int64)
    dyn_tr = np.isin(ds.y[train_idx], ds.dynamic)
    gait_model = M.build(model_name, in_ch, len(train_subjects), args.dim,
                         dropout=cfg["dropout"])
    g_fit = fit_idx[dyn_tr[fit_idx]]
    g_val = val_idx[dyn_tr[val_idx]]
    if pretrained_encoder is not None:
        # the contrastive encoder is label-free, so both branches start from it
        gait_model.encoder.load_state_dict(pretrained_encoder)
    train_supervised(gait_model, Xtr[g_fit], y_sub[g_fit], dev, args.epochs,
                     bs=cfg["batch_size"], lr=cfg["lr"], wd=cfg["weight_decay"],
                     Xv=Xtr[g_val], yv=y_sub[g_val], verbose=args.verbose)
    if args.smo and model_name == "smodnn":
        refine_with_smo(gait_model, Xtr[g_val], y_sub[g_val], dev, args)
    z_all = embed(gait_model, Xall, dev)

    accs = []
    for _ in range(args.episodes):
        ep = P.sample_gait_episode(ds.s, ds.y, held_out, train_subjects, ds.dynamic, rng,
                                   args.gait_way, args.gait_k, args.gait_q)
        if ep is None:
            continue
        si, sl, qi, ql = ep
        pred = P.score_episode(z_all[si], sl, z_all[qi], args.head)
        accs.append(P.episode_metrics(ql, pred, int(sl.max()) + 1))
    _record(rows, model_name, ds.name, "GAIT-UI", fold, held_out, accs)


@torch.no_grad()
def _set_flat(layer, vec, dev):
    w_num = layer.weight.numel()
    layer.weight.copy_(torch.tensor(vec[:w_num], dtype=torch.float32,
                                    device=dev).view_as(layer.weight))
    if layer.bias is not None:
        layer.bias.copy_(torch.tensor(vec[w_num:], dtype=torch.float32,
                                      device=dev).view_as(layer.bias))


def refine_with_smo(model, Xv, yv, dev, args):
    """Spider Monkey Optimization of the RNN hidden layer (Kolkar & Geetha).

    Fitness is validation cross-entropy on this fold's validation split, so the held-out
    subject is never involved.
    """
    layer = model.encoder.hidden_layer
    start = np.concatenate([layer.weight.detach().cpu().numpy().ravel(),
                            layer.bias.detach().cpu().numpy().ravel()])
    Xt = torch.from_numpy(Xv).to(dev)
    yt = torch.from_numpy(yv).to(dev)
    lossf = nn.CrossEntropyLoss()
    baseline = None

    def fitness(vec):
        _set_flat(layer, vec, dev)
        model.eval()
        with torch.no_grad():
            return float(lossf(model(Xt)[0], yt))

    baseline = fitness(start)
    best, cost, _ = smo_optimize(fitness, start, population=args.smo_population,
                                 iters=args.smo_iters, seed=args.seed,
                                 verbose=args.verbose)
    _set_flat(layer, best if cost < baseline else start, dev)
    if args.verbose:
        print("      smo: val loss %.4f -> %.4f" % (baseline, min(cost, baseline)))


def _record(rows, model_name, dataset, task, fold, subject, ep_metrics):
    if not ep_metrics:
        return
    agg = {k: float(np.mean([m[k] for m in ep_metrics])) for k in ep_metrics[0]}
    rows.append({"model": M.PRETTY[model_name], "dataset": dataset, "task": task,
                 "fold": fold, "subject": subject, "episodes": len(ep_metrics), **agg})
    print("    fold %2d (subj %2d) %-8s acc=%.4f  f1=%.4f"
          % (fold, subject, task, agg["acc"], agg["f1"]))


def _write_rows(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    print("\n" + "=" * 78)
    print("Per-fold means -> mean accuracy with 95% Student t-interval (as in Table 6)")
    print("=" * 78)
    print("%-12s %-10s %-9s %18s %10s %6s" % ("dataset", "method", "task",
                                              "accuracy (%)", "macro F1", "folds"))
    keys = sorted({(r["dataset"], r["model"], r["task"]) for r in rows})
    for dset, model, task in keys:
        sel = [r for r in rows if (r["dataset"], r["model"], r["task"]) == (dset, model, task)]
        m, half = P.t_interval([r["acc"] for r in sel])
        f1 = float(np.mean([r["f1"] for r in sel]))
        print("%-12s %-10s %-9s %11.2f ± %-4.2f %10.4f %6d"
              % (dset, model, task, 100 * m, 100 * half, f1, len(sel)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["uci", "wisdm", "synthetic"], required=True)
    ap.add_argument("--root", default=None, help="dataset folder (uci) or raw txt (wisdm)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help="comma-separated model keys, or 'tier1' for %s" % M.TIER1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--head", choices=["ridge", "proto"], default="ridge")
    ap.add_argument("--act-way", type=int, default=6)
    ap.add_argument("--act-k", type=int, default=5)
    ap.add_argument("--act-q", type=int, default=15)
    ap.add_argument("--gait-way", type=int, default=5)
    ap.add_argument("--gait-k", type=int, default=15)
    ap.add_argument("--gait-q", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=0, help="0 = all subjects")
    ap.add_argument("--pso", action="store_true",
                    help="PSO-tune lr/batch/dropout for HDL, as in Subna & Kamalraj")
    ap.add_argument("--pso-particles", type=int, default=6)
    ap.add_argument("--pso-iters", type=int, default=3)
    ap.add_argument("--pso-epochs", type=int, default=3,
                    help="epochs per PSO probe run")
    ap.add_argument("--gan-epochs", type=int, default=0,
                    help="epochs to train the conditional GAN (0 disables it)")
    ap.add_argument("--gan-ratio", type=float, default=0.25,
                    help="synthetic windows as a fraction of the real training pool")
    ap.add_argument("--augment", action="store_true",
                    help="add crop/rotate/flip/jitter augmented copies for HDL")
    ap.add_argument("--amc-copies", type=int, default=1,
                    help="transformed copies added to the pool for AMC-CNN")
    ap.add_argument("--amc-concat", type=int, default=0,
                    help="horizontally connected copies per reconstructed sample (0 = off)")
    ap.add_argument("--smo", action="store_true",
                    help="refine the SMO-DNN hidden layer with spider monkey optimization")
    ap.add_argument("--smo-population", type=int, default=20)
    ap.add_argument("--smo-iters", type=int, default=15)
    ap.add_argument("--cl-epochs", type=int, default=10,
                    help="contrastive pre-training epochs for CL-GAN [20]")
    ap.add_argument("--cl-temp", type=float, default=0.2, help="NT-Xent temperature")
    ap.add_argument("--meta-episodes", type=int, default=100,
                    help="training episodes per epoch for MADA [7]")
    ap.add_argument("--mada-inner-lr", type=float, default=0.1,
                    help="MADA inner-loop step size alpha (not stated in [7])")
    ap.add_argument("--mada-inner-steps", type=int, default=2,
                    help="MADA adaptation steps (2 in [7])")
    ap.add_argument("--mada-aug-sample", type=int, default=16,
                    help="augmentations sampled per MADA meta-training step")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.models == "tier1":
        args.models = M.TIER1

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    ds = D.load(args.dataset, args.root)
    print(ds)

    # A non-default model set gets its own file so it never overwrites the main baselines.
    stem = ds.name.replace(" ", "_")
    if args.models != DEFAULT_MODELS:
        stem += "_" + args.models.replace(",", "-")
    path = os.path.join(args.out, "%s_perfold.csv" % stem)

    dev = torch.device(args.device)
    rows, t0 = [], time.time()
    for model_name in args.models.split(","):
        probe = M.build(model_name, ds.X.shape[1], len(ds.activities), args.dim)
        print("\n>>> %s  (%.2fM trainable parameters)"
              % (M.PRETTY[model_name], M.param_count(probe) / 1e6))
        for fold, subj in P.loso_folds(ds.s):
            if args.max_folds and fold >= args.max_folds:
                break
            run_fold(ds, model_name, fold, subj, args, dev, rows)
            _write_rows(path, rows)        # after every fold, so a crash keeps finished folds
    summarize(rows)
    print("\nwrote %s   (%.1f min)" % (path, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
