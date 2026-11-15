"""Synthetic augmentation for the Hybrid DL baseline.

The published model augments with GAN-generated samples plus geometric transforms
(cropping, rotation, flipping). Those transforms are defined for images; the sensor-domain
equivalents implemented here are random time cropping with resampling, 3-D rotation of the
tri-axial channels, axis sign flipping, scaling and jitter — the standard IMU analogues.

`ConditionalGAN` is a compact 1-D conditional DCGAN over windows, trained per LOSO fold on
that fold's meta-training pool only, so no held-out subject data enters the generator.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------- signal-domain transforms
def random_crop_resize(x, rng, min_frac=0.7):
    """Crop a random contiguous span and resample back to the original length."""
    T = x.shape[-1]
    L = rng.integers(int(min_frac * T), T)
    a = rng.integers(0, T - L + 1)
    seg = torch.from_numpy(np.ascontiguousarray(x[..., a:a + L]))[None].float()
    return torch.nn.functional.interpolate(seg, size=T, mode="linear",
                                           align_corners=False)[0].numpy()


def random_rotation(x, rng):
    """Random 3-D rotation of the first three (tri-axial) channels."""
    if x.shape[0] < 3:
        return x
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, i, j, k = q
    R = np.array([[1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
                  [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
                  [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)]])
    out = x.copy()
    out[:3] = R @ x[:3]
    return out


def random_flip(x, rng, p=0.5):
    """Sign flip on randomly chosen axes."""
    signs = np.where(rng.random(x.shape[0]) < p, -1.0, 1.0).astype(x.dtype)
    return x * signs[:, None]


def jitter_scale(x, rng, sigma=0.05, scale=(0.8, 1.2)):
    return x * rng.uniform(*scale) + rng.normal(0, sigma, size=x.shape).astype(x.dtype)


def augment_batch(X, rng, ops=("crop", "rotate", "flip", "jitter")):
    """Applies one randomly chosen transform per window."""
    out = np.empty_like(X)
    for n in range(len(X)):
        op = ops[rng.integers(len(ops))]
        w = X[n]
        if op == "crop":
            w = random_crop_resize(w, rng)
        elif op == "rotate":
            w = random_rotation(w, rng)
        elif op == "flip":
            w = random_flip(w, rng)
        else:
            w = jitter_scale(w, rng)
        out[n] = w
    return out


# ------------------------------------------------------------------- conditional 1-D GAN
class _Gen(nn.Module):
    def __init__(self, z_dim, n_classes, out_ch, T):
        super().__init__()
        self.T0 = max(T // 16, 4)
        self.embed = nn.Embedding(n_classes, z_dim)
        self.fc = nn.Linear(z_dim, 128 * self.T0)
        self.net = nn.Sequential(
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.ConvTranspose1d(32, 32, 4, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.ConvTranspose1d(32, out_ch, 4, stride=2, padding=1),
        )
        self.T = T

    def forward(self, z, y):
        h = self.fc(z * self.embed(y)).view(len(z), 128, self.T0)
        out = self.net(h)
        return out[..., : self.T]


class _Disc(nn.Module):
    def __init__(self, n_classes, in_ch, T):
        super().__init__()
        self.embed = nn.Embedding(n_classes, T)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch + 1, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 1),
        )

    def forward(self, x, y):
        cond = self.embed(y).unsqueeze(1)[..., : x.shape[-1]]
        return self.net(torch.cat([x, cond], dim=1))


class ConditionalGAN:
    """Small conditional DCGAN used to synthesise extra training windows per class."""

    def __init__(self, in_ch, T, n_classes, z_dim=64, device="cpu"):
        self.G = _Gen(z_dim, n_classes, in_ch, T).to(device)
        self.Dnet = _Disc(n_classes, in_ch, T).to(device)
        self.z_dim, self.device, self.n_classes = z_dim, device, n_classes

    def fit(self, X, y, epochs=20, batch=128, lr=2e-4, verbose=False):
        optG = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        optD = torch.optim.Adam(self.Dnet.parameters(), lr=lr, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            dl = gl = 0.0
            for a in range(0, len(perm), batch):
                idx = perm[a:a + batch]
                xr, yr = Xt[idx].to(self.device), yt[idx].to(self.device)
                n = len(xr)
                z = torch.randn(n, self.z_dim, device=self.device)
                xf = self.G(z, yr)

                optD.zero_grad()
                loss_d = (bce(self.Dnet(xr, yr), torch.ones(n, 1, device=self.device))
                          + bce(self.Dnet(xf.detach(), yr),
                                torch.zeros(n, 1, device=self.device)))
                loss_d.backward()
                optD.step()

                optG.zero_grad()
                loss_g = bce(self.Dnet(xf, yr), torch.ones(n, 1, device=self.device))
                loss_g.backward()
                optG.step()
                dl += float(loss_d) * n
                gl += float(loss_g) * n
            if verbose:
                print("      gan epoch %2d  D %.3f  G %.3f" % (ep + 1, dl / len(Xt), gl / len(Xt)))
        return self

    @torch.no_grad()
    def sample(self, n_per_class):
        self.G.eval()
        xs, ys = [], []
        for c in range(self.n_classes):
            y = torch.full((n_per_class,), c, dtype=torch.long, device=self.device)
            z = torch.randn(n_per_class, self.z_dim, device=self.device)
            xs.append(self.G(z, y).cpu().numpy())
            ys.append(np.full(n_per_class, c, dtype=np.int64))
        self.G.train()
        return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


# ------------------------------------------------- AMC-CNN feature-window reconstruction
def amc_transform(X, rng):
    """Data transformation stage of Shi et al.: scaling, rotation, jitter, permutation."""
    out = np.empty_like(X)
    for n in range(len(X)):
        w = X[n]
        op = rng.integers(4)
        if op == 0:
            w = w * rng.uniform(0.8, 1.2)                       # scaling
        elif op == 1:
            w = random_rotation(w, rng)                          # rotation
        elif op == 2:
            w = w + rng.normal(0, 0.05, size=w.shape).astype(w.dtype)   # jitter
        else:
            segs = np.array_split(w, 4, axis=-1)                 # permutation
            order = rng.permutation(len(segs))
            w = np.concatenate([segs[i] for i in order], axis=-1)
        out[n] = w
    return out


def amc_augment_pool(X, y, rng, n_copies=1):
    """Data addition stage: append transformed copies to the training pool."""
    if n_copies <= 0:
        return X, y
    Xs = [X] + [amc_transform(X, rng) for _ in range(n_copies)]
    ys = [y] * (n_copies + 1)
    return np.concatenate(Xs), np.concatenate(ys)


def amc_reconstruct(X, rng, n_concat=2, deterministic=False):
    """Horizontal connection: concatenate a window with transformed copies along time.

    NOTE: the paper builds reconstructed samples this way, but does not state how the
    connection is formed at inference. Here the same construction is used at train and test
    time, with deterministic transforms at test (fixed seed) so scoring is repeatable.
    Set n_concat = 0 to disable and use augmentation only.
    """
    if n_concat <= 0:
        return X
    r = np.random.default_rng(0) if deterministic else rng
    parts = [X] + [amc_transform(X, r) for _ in range(n_concat)]
    return np.concatenate(parts, axis=-1)
