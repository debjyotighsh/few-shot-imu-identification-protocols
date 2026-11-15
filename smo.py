"""Spider Monkey Optimization (SMO), used to train the hidden layer of the SMO-DNN baseline.

Kolkar & Geetha (Multimedia Tools Appl. 82(30):47253-47270, 2023) apply SMO to the hidden
layer of a recurrent network, with the fitness function evaluated there. This is a standard
SMO with the six canonical phases:

  local leader phase          perturb towards the group leader and a random group member
  global leader phase         probabilistic update towards the global leader
  global leader learning      refresh the global leader from the population
  local leader learning       refresh each group leader
  local leader decision       re-initialise a stagnant group, or pull it towards the global leader
  global leader decision      split groups while below the maximum, otherwise merge back to one

The caller supplies `fitness(vector) -> scalar cost` (lower is better) and the starting
point, normally the flattened weights of the layer being optimised.

    best_vec, best_cost, history = smo_optimize(fitness, x0, iters=15, population=20)
"""
from __future__ import annotations

import numpy as np


def smo_optimize(fitness, x0, population=20, iters=15, max_groups=4, pr=0.1,
                 local_limit=5, global_limit=10, scale=0.1, seed=0, verbose=False):
    """Returns (best_vector, best_cost, history).

    x0     starting vector (e.g. current layer weights, flattened)
    scale  spread of the initial swarm around x0, relative to |x0|
    pr     perturbation rate, linearly annealed from pr to 0.8 as in the original SMO
    """
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, dtype=np.float64)
    dim = x0.size
    spread = scale * (np.abs(x0).mean() + 1e-6)

    pos = x0[None, :] + rng.normal(0, spread, size=(population, dim))
    pos[0] = x0.copy()                                  # keep the trained weights as a seed
    cost = np.array([fitness(p) for p in pos])

    groups = [np.arange(population)]                    # one group to start
    local_leader = {0: int(np.argmin(cost))}
    local_count = {0: 0}
    g_best = int(np.argmin(cost))
    global_best, global_cost = pos[g_best].copy(), float(cost[g_best])
    global_count = 0
    history = [global_cost]

    for it in range(iters):
        pr_t = pr + (0.8 - pr) * (it / max(iters - 1, 1))

        # ---- local leader phase
        for gi, members in enumerate(groups):
            lead = pos[local_leader[gi]]
            for m in members:
                if rng.random() >= pr_t:
                    r = int(rng.choice(members))
                    cand = (pos[m] + rng.random() * (lead - pos[m])
                            + rng.uniform(-1, 1) * (pos[r] - pos[m]))
                    c = fitness(cand)
                    if c < cost[m]:
                        pos[m], cost[m] = cand, c

        # ---- global leader phase (selection probability from fitness)
        fit = 1.0 / (1.0 + np.maximum(cost, 0))
        prob = 0.9 * fit / (fit.max() + 1e-12) + 0.1
        for gi, members in enumerate(groups):
            for m in members:
                if rng.random() < prob[m]:
                    r = int(rng.choice(members))
                    cand = (pos[m] + rng.random() * (global_best - pos[m])
                            + rng.uniform(-1, 1) * (pos[r] - pos[m]))
                    c = fitness(cand)
                    if c < cost[m]:
                        pos[m], cost[m] = cand, c

        # ---- global leader learning
        best = int(np.argmin(cost))
        if cost[best] < global_cost:
            global_best, global_cost, global_count = pos[best].copy(), float(cost[best]), 0
        else:
            global_count += 1

        # ---- local leader learning
        for gi, members in enumerate(groups):
            best_m = int(members[np.argmin(cost[members])])
            if best_m != local_leader[gi] and cost[best_m] < cost[local_leader[gi]]:
                local_leader[gi], local_count[gi] = best_m, 0
            else:
                local_count[gi] = local_count.get(gi, 0) + 1

        # ---- local leader decision
        for gi, members in enumerate(groups):
            if local_count[gi] > local_limit:
                local_count[gi] = 0
                lead = pos[local_leader[gi]]
                for m in members:
                    if rng.random() >= pr_t:
                        pos[m] = x0 + rng.normal(0, spread, size=dim)
                    else:
                        pos[m] = (pos[m] + rng.random() * (global_best - pos[m])
                                  + rng.random() * (pos[m] - lead))
                    cost[m] = fitness(pos[m])

        # ---- global leader decision: split or merge
        if global_count > global_limit:
            global_count = 0
            if len(groups) < max_groups:
                order = np.argsort(cost)
                k = len(groups) + 1
                groups = [np.sort(order[i::k]) for i in range(k)]
            else:
                groups = [np.arange(population)]
            local_leader = {gi: int(m[np.argmin(cost[m])]) for gi, m in enumerate(groups)}
            local_count = {gi: 0 for gi in range(len(groups))}

        history.append(global_cost)
        if verbose:
            print("      smo iter %2d  groups=%d  best cost=%.4f"
                  % (it, len(groups), global_cost))

    return global_best, global_cost, history
