"""MADA baseline: meta-learning with automated data augmentation.

Vettoruzzo, Bouguelia & Rognvaldsson, "Efficient few-shot human activity recognition via
meta-learning and data augmentation", Neural Comput. Appl. 37:19461-19477, 2025 [7].

What follows the paper:
  * Algorithm 1 / Eqs. (3)-(4): MAML in which the inner loop adapts theta on the weighted sum of
    support losses over M augmented copies of the support set, sum_m sigmoid(w_m) L(theta, D_m),
    and the outer step updates both theta and the augmentation weights w from the query loss
    of the adapted parameters. Two inner gradient steps; Adam, lr 1e-3, for the outer update.
  * Meta-test: theta is adapted on the augmented support set with the learned weights, then
    the adapted network classifies the query set.
  * Section 4.3 augmentation bank: identity, reversing, Gaussian noise (17, s in [1e-5, 10]),
    convolution with Hann / Hamming / triangular / cosine windows (9, sizes 3-40), drift (43,
    2-20 drift points, max drift 1e-5 to 10), pooling (10, sizes 3-20), quantisation (18,
    3-40 levels), time warping (42, 1-40 speed changes, max speed ratio up to 40), and reverse
    plus noise (17). The listed counts sum to 158; the paper states M = 157.
  * The paper's 3-block CNN: 3 x [Conv(64, k=3)-BN-ReLU-MaxPool(2)] -> flatten -> 3 x
    FC(100)-ReLU (models.MADACNN), plus the N-way output layer.

NOTE, settings the paper does not state or that are changed for cost:
  * inner learning rate alpha (default 0.1) and meta-batch size (one task per outer step);
  * the inner loss is the weighted mean over augmentations rather than the sum, so alpha does
    not have to scale with M;
  * each meta-training step uses a random subset of `aug_sample` augmentations (default 16),
    an unbiased estimate of the full weighted mean, because second-order MAML through all 158
    augmented support sets does not fit in 4 GB of VRAM. Meta-test adaptation uses all M;
  * augmentations are re-implemented in torch rather than taken from TsAug, and the paper's
    main 1D-ResNet backbone is replaced by its 3-block CNN variant;
  * training length follows the shared --epochs / --meta-episodes budget, not 5e4 steps.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import get_window
from torch.func import functional_call

import models as M


# ------------------------------------------------------------------ augmentation bank
def _noise(s):
    return lambda x: x + s * torch.randn_like(x)


def _reverse(x):
    return x.flip(-1)


def _reverse_noise(s):
    return lambda x: _noise(s)(x.flip(-1))


def _convolve(kind, size):
    kernel = torch.tensor(get_window(kind, size, fftbins=False), dtype=torch.float32)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)

    def f(x):
        b, c, t = x.shape
        y = F.conv1d(x.reshape(b * c, 1, t), kernel.to(x.device), padding=size // 2)
        return y[..., :t].reshape(b, c, t)
    return f


def _pool(size):
    def f(x):
        t = x.shape[-1]
        y = F.avg_pool1d(x, size, stride=size, ceil_mode=True)
        return y.repeat_interleave(size, dim=-1)[..., :t]
    return f


def _quantize(levels):
    def f(x):
        lo = x.amin(dim=-1, keepdim=True)
        hi = x.amax(dim=-1, keepdim=True)
        span = (hi - lo).clamp_min(1e-8)
        return lo + torch.round((x - lo) / span * (levels - 1)) / (levels - 1) * span
    return f


def _drift(max_drift, n_points):
    def f(x):
        b, c, t = x.shape
        knots = torch.cumsum(torch.empty(b, c, n_points + 1, device=x.device).uniform_(-1, 1), -1)
        knots = knots / knots.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * max_drift
        return x + F.interpolate(knots, size=t, mode="linear", align_corners=True)
    return f


def _time_warp(n_changes, max_ratio):
    def f(x):
        b, c, t = x.shape
        speed = torch.exp(torch.rand(b, n_changes + 1, device=x.device) * math.log(max_ratio))
        speed = F.interpolate(speed[:, None], size=t, mode="nearest")[:, 0]
        pos = torch.cumsum(speed, dim=-1)
        pos = (pos - pos[:, :1]) / (pos[:, -1:] - pos[:, :1]).clamp_min(1e-8) * (t - 1)
        i0 = pos.floor().long().clamp(0, t - 1)
        i1 = (i0 + 1).clamp(max=t - 1)
        frac = (pos - i0.float())[:, None]
        g0 = x.gather(-1, i0[:, None].expand(b, c, t))
        g1 = x.gather(-1, i1[:, None].expand(b, c, t))
        return g0 + frac * (g1 - g0)
    return f


def build_augmentations(seed=0):
    """The Section 4.3 bank as (name, fn) pairs; parameter grids are drawn once from `seed`."""
    rng = np.random.default_rng(seed)
    scales = np.logspace(-5, 1, 17)
    augs = [("identity", lambda x: x), ("reverse", _reverse)]
    augs += [("noise_%.0e" % s, _noise(float(s))) for s in scales]
    for kind, size in (("hann", 3), ("hann", 15), ("hann", 40), ("hamming", 7),
                       ("hamming", 25), ("triang", 5), ("triang", 20), ("cosine", 10),
                       ("cosine", 30)):
        augs.append(("convolve_%s_%d" % (kind, size), _convolve(kind, size)))
    for _ in range(43):
        n, d = int(rng.integers(2, 21)), float(10 ** rng.uniform(-5, 1))
        augs.append(("drift_%d_%.0e" % (n, d), _drift(d, n)))
    for size in np.linspace(3, 20, 10).round().astype(int):
        augs.append(("pool_%d" % size, _pool(int(size))))
    for levels in np.linspace(3, 40, 18).round().astype(int):
        augs.append(("quantize_%d" % levels, _quantize(int(levels))))
    for _ in range(42):
        n, r = int(rng.integers(1, 41)), float(rng.uniform(1.5, 40))
        augs.append(("warp_%d_%.1f" % (n, r), _time_warp(n, r)))
    augs += [("reverse_noise_%.0e" % s, _reverse_noise(float(s))) for s in scales]
    return augs


# ------------------------------------------------------------------------- learner
class MADA:
    """MAML learner with one learnable importance weight per augmentation."""

    def __init__(self, in_ch, n_way, dev, augs, inner_lr=0.1, inner_steps=2, lr=1e-3,
                 aug_sample=16, chunk=16, seq_len=128):
        self.dev = dev
        self.augs = augs
        self.alpha = inner_lr
        self.steps = inner_steps
        self.aug_sample = min(aug_sample, len(augs))
        self.chunk = chunk
        self.net = M.build("mada", in_ch, n_way, seq_len=seq_len).to(dev).train()
        self.w = torch.zeros(len(augs), device=dev, requires_grad=True)
        self.opt = torch.optim.Adam(list(self.net.parameters()) + [self.w], lr=lr)

    def _logits(self, params, x):
        return functional_call(self.net, params, (x,))[0]

    def _aug_loss_sum(self, params, xs, ys, idx, w):
        """sum over idx of sigmoid(w_m) * CE(f_params(aug_m(xs)), ys)."""
        xa = torch.cat([self.augs[m][1](xs) for m in idx])
        ce = F.cross_entropy(self._logits(params, xa), ys.repeat(len(idx)), reduction="none")
        return (torch.sigmoid(w[idx]) * ce.view(len(idx), -1).mean(1)).sum()

    def _adapt(self, xs, ys, train):
        params = dict(self.net.named_parameters())
        if train:
            # second order through the inner loop, so w receives a meta-gradient
            idx = torch.randperm(len(self.augs))[:self.aug_sample].tolist()
            for _ in range(self.steps):
                loss = self._aug_loss_sum(params, xs, ys, idx, self.w) / len(idx)
                grads = torch.autograd.grad(loss, list(params.values()), create_graph=True)
                params = {n: p - self.alpha * g for (n, p), g in zip(params.items(), grads)}
            return params

        w = self.w.detach()
        params = {n: p.detach() for n, p in params.items()}
        everything = list(range(len(self.augs)))
        for _ in range(self.steps):
            params = {n: p.requires_grad_() for n, p in params.items()}
            total = None
            for a in range(0, len(everything), self.chunk):
                part = everything[a:a + self.chunk]
                loss = self._aug_loss_sum(params, xs, ys, part, w) / len(everything)
                g = torch.autograd.grad(loss, list(params.values()))
                total = g if total is None else [t + gi for t, gi in zip(total, g)]
            params = {n: (p - self.alpha * g).detach()
                      for (n, p), g in zip(params.items(), total)}
        return params

    def meta_step(self, xs, ys, xq, yq):
        self.opt.zero_grad()
        params = self._adapt(xs, ys, train=True)
        loss = F.cross_entropy(self._logits(params, xq), yq)
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    def predict(self, xs, ys, xq):
        params = self._adapt(xs, ys, train=False)
        with torch.no_grad():
            return self._logits(params, xq).argmax(1)

    def state(self):
        return {"net": {k: v.detach().clone() for k, v in self.net.state_dict().items()},
                "w": self.w.detach().clone()}

    def load(self, state):
        self.net.load_state_dict(state["net"])
        with torch.no_grad():
            self.w.copy_(state["w"])

    def weight_summary(self):
        """Mean sigmoid(w) per augmentation family, relative to identity (as in Fig. 4)."""
        s = torch.sigmoid(self.w.detach()).cpu().numpy()
        fams = {}
        for (name, _), v in zip(self.augs, s):
            fam = name.split("_")[0] if not name.startswith("reverse_noise") else "reverse+noise"
            fams.setdefault(fam, []).append(v)
        return {k: float(np.mean(v) / s[0]) for k, v in fams.items()}
