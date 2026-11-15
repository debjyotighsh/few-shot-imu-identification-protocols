"""Meta-learning study, cost (evaluation_protocol.md, "Meta-learning study"): time and peak GPU memory of

  - one identification episode (5-way, 15 support and 10 query windows each) after 0, 1, 5, 10 and 20
    adaptation steps, scored as GaitAdapter.evaluate scores;
  - one training step of the identification encoder: second-order MAML (the paper's), first-order MAML,
    no inner loop, and the supervised step on a batch of 125 windows.

Untrained ML-DSTA encoder of UCI HAR's shape (9 channels, 128 samples) on random windows: the time does not depend
on the weights or the data. No result file is read.

    python meta_cost.py [--reps 30]
"""
import argparse
import copy
import time

import torch

import mldsta_paper as MP

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=30)
args = ap.parse_args()

dev = MP.device
MP.set_seed(0)
C = MP.CONFIG
in_ch, T = 9, 128
n, k, q = C['n_way_gait'], C['k_shot_gait'], C['q_query_gait']
sr, qr = torch.randn(n * k, in_ch, T, device=dev), torch.randn(n * q, in_ch, T, device=dev)
sl, ql = torch.arange(n, device=dev).repeat_interleave(k), torch.arange(n, device=dev).repeat_interleave(q)
xb, yb = torch.randn(n * (k + q), in_ch, T, device=dev), torch.randint(0, 19, (n * (k + q),), device=dev)


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(args.reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / args.reps, torch.cuda.max_memory_allocated() / 2 ** 20


def encoder():
    return MP.DualStreamEncoder(in_ch, 130 * in_ch, 'full', normalize=True).to(dev)


print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
print("\nidentification episode, adaptation then scoring (ms, peak MB):")
g = encoder()
for steps in (0, 1, 5, 10, 20):
    C['inner_steps'] = steps
    ad = MP.GaitAdapter(g)
    ms, mb = timed(lambda: ad.evaluate(g, sr, sl, qr, ql))
    print("  %2d steps  %7.1f ms  %6.0f MB" % (steps, ms, mb))
C['inner_steps'] = 5

print("\ntraining step of the identification encoder (ms, peak MB):")
for name in ("MAML, second order (paper)", "MAML, first order", "no inner loop", "supervised, batch 125"):
    g = encoder()
    if name.startswith("supervised"):
        head = MP.SupHead(C['hidden_dim'], 19, 'arc').to(dev)
        opt = torch.optim.Adam(list(g.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
        fn = lambda: MP.gait_sup_step(g, head, opt, xb, yb, 0.5)
    else:
        opt = torch.optim.Adam(g.parameters(), lr=1e-3, weight_decay=1e-4)
        if name == "MAML, first order":
            fast = copy.deepcopy(g)
            fn = lambda: MP.gait_fomaml_step(g, opt, fast, sr, sl, qr, ql, 0.5)
        else:
            C['inner_steps'] = 0 if name == "no inner loop" else 5
            fn = lambda: MP.gait_meta_step(g, opt, sr, sl, qr, ql, 0.5)
    g.train()
    ms, mb = timed(fn)
    C['inner_steps'] = 5
    print("  %-28s %7.1f ms  %6.0f MB" % (name, ms, mb))
