"""Particle swarm optimisation of batch size, learning rate and dropout ratio.

Subna & Kamalraj tune exactly these three hyper-parameters with PSO. Search runs inside the
current LOSO fold on its validation split only, so the held-out subject never influences
tuning — otherwise the comparison leaks test information into the baseline.

    best, history = pso_search(objective, epochs=4, particles=6, iters=3)

`objective(lr, batch_size, dropout) -> validation accuracy` is supplied by the caller
(run_baselines.py trains a short run and returns validation accuracy).
"""
from __future__ import annotations

import math

import numpy as np

# search space: log10(lr), log2(batch size), dropout
BOUNDS = np.array([[-4.0, -2.3],     # lr in [1e-4, 5e-3]
                   [5.0, 10.0],      # batch size in [32, 1024]
                   [0.0, 0.5]])      # dropout ratio


def _decode(pos):
    lr = float(10 ** pos[0])
    batch = int(2 ** round(float(pos[1])))
    dropout = float(np.clip(pos[2], 0.0, 0.6))
    return lr, batch, dropout


def pso_search(objective, particles=6, iters=3, w=0.7, c1=1.5, c2=1.5,
               seed=0, verbose=True):
    """Standard global-best PSO. Returns (best_params, history).

    Cost is 1 - validation accuracy, so lower is better.
    """
    rng = np.random.default_rng(seed)
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    pos = rng.uniform(lo, hi, size=(particles, 3))
    vel = rng.uniform(-1, 1, size=(particles, 3)) * (hi - lo) * 0.1

    pbest = pos.copy()
    pbest_cost = np.full(particles, math.inf)
    gbest, gbest_cost = pos[0].copy(), math.inf
    history = []

    for it in range(iters):
        for i in range(particles):
            lr, batch, dropout = _decode(pos[i])
            acc = objective(lr=lr, batch_size=batch, dropout=dropout)
            cost = 1.0 - acc
            history.append({"iter": it, "particle": i, "lr": lr, "batch_size": batch,
                            "dropout": dropout, "val_acc": acc})
            if verbose:
                print("      pso it%d p%d  lr=%.2e batch=%4d drop=%.2f  val=%.4f"
                      % (it, i, lr, batch, dropout, acc))
            if cost < pbest_cost[i]:
                pbest_cost[i], pbest[i] = cost, pos[i].copy()
            if cost < gbest_cost:
                gbest_cost, gbest = cost, pos[i].copy()

        r1, r2 = rng.random((particles, 3)), rng.random((particles, 3))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        pos = np.clip(pos + vel, lo, hi)

    lr, batch, dropout = _decode(gbest)
    best = {"lr": lr, "batch_size": batch, "dropout": dropout,
            "val_acc": 1.0 - gbest_cost}
    if verbose:
        print("      pso best: lr=%.2e batch=%d dropout=%.2f (val %.4f)"
              % (lr, batch, dropout, best["val_acc"]))
    return best, history
