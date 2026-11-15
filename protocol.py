"""LOSO folds, episode sampling, episodic scoring heads and metrics.

Mirrors Section IV-D of the paper so baselines and ML-DSTA are scored identically:
  * one subject held out per fold, never seen in training
  * activity episodes: N_way = min(6, classes present), K = 5, Q = 15, drawn from the
    held-out subject's own recordings
  * gait episodes: held-out subject + 4 distractors from the meta-training pool,
    K = 15 enrollment, Q = 10 query, restricted to dynamic activity classes
  * 600 episodes per fold, averaged to one value per subject, then a 95% Student
    t-interval across folds
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- folds
def loso_folds(subjects: np.ndarray):
    """Yields (fold_index, held_out_subject) for every subject."""
    for i, subj in enumerate(np.unique(subjects)):
        yield i, int(subj)


def split_validation(idx: np.ndarray, rng: np.random.Generator, frac=0.2):
    """20% of the meta-training pool held out for early stopping / model selection."""
    perm = rng.permutation(len(idx))
    n_val = max(1, int(round(frac * len(idx))))
    return idx[perm[n_val:]], idx[perm[:n_val]]


# --------------------------------------------------------------------------- episodes
def sample_activity_episode(y, pool_idx, rng, n_way=6, k_shot=5, q_query=15):
    """Support/query drawn from the same (held-out) subject, as in cross-subject HAR."""
    present = [c for c in np.unique(y[pool_idx]) if (y[pool_idx] == c).sum() >= k_shot + q_query]
    if len(present) < 2:
        return None
    classes = rng.choice(present, size=min(n_way, len(present)), replace=False)
    s_idx, q_idx, s_lab, q_lab = [], [], [], []
    for local, c in enumerate(classes):
        pool = pool_idx[y[pool_idx] == c]
        pick = rng.choice(pool, size=k_shot + q_query, replace=False)
        s_idx.append(pick[:k_shot]); q_idx.append(pick[k_shot:])
        s_lab += [local] * k_shot; q_lab += [local] * q_query
    return (np.concatenate(s_idx), np.asarray(s_lab),
            np.concatenate(q_idx), np.asarray(q_lab))


def sample_gait_episode(subj, y, held_out, train_subjects, dynamic, rng,
                        n_way=5, k_shot=15, q_query=10):
    """Held-out subject is always the target identity; distractors come from meta-training."""
    dyn = np.isin(y, dynamic)
    usable = [s for s in train_subjects
              if ((subj == s) & dyn).sum() >= k_shot + q_query]
    if ((subj == held_out) & dyn).sum() < k_shot + q_query or len(usable) < n_way - 1:
        return None
    ids = [held_out] + list(rng.choice(usable, size=n_way - 1, replace=False))
    s_idx, q_idx, s_lab, q_lab = [], [], [], []
    for local, sid in enumerate(ids):
        pool = np.where((subj == sid) & dyn)[0]
        pick = rng.choice(pool, size=k_shot + q_query, replace=False)
        s_idx.append(pick[:k_shot]); q_idx.append(pick[k_shot:])
        s_lab += [local] * k_shot; q_lab += [local] * q_query
    return (np.concatenate(s_idx), np.asarray(s_lab),
            np.concatenate(q_idx), np.asarray(q_lab))


# --------------------------------------------------------------------------- heads
def _onehot(y, n):
    out = np.zeros((len(y), n), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def score_episode(z_s, y_s, z_q, head="ridge", lam=0.5):
    """Fits a classifier on the support embeddings and predicts the query embeddings.

    ridge — the same closed-form ridge regression ML-DSTA uses (Eq. 11), which keeps the
            head identical across methods so only the representation differs.
    proto — cosine nearest-prototype, the usual few-shot metric baseline.
    """
    n_way = int(y_s.max()) + 1
    if head == "proto":
        protos = np.stack([z_s[y_s == c].mean(0) for c in range(n_way)])
        a = z_q / (np.linalg.norm(z_q, axis=1, keepdims=True) + 1e-8)
        b = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)
        return (a @ b.T).argmax(1)

    Y = _onehot(y_s, n_way)
    Zs = z_s.astype(np.float64)
    d = Zs.shape[1]
    if Zs.shape[0] >= d:
        W = np.linalg.solve(Zs.T @ Zs + lam * np.eye(d), Zs.T @ Y)
    else:
        W = Zs.T @ np.linalg.solve(Zs @ Zs.T + lam * np.eye(Zs.shape[0]), Y)
    return (z_q.astype(np.float64) @ W).argmax(1)


# --------------------------------------------------------------------------- metrics
def macro_prf(y_true, y_pred, n_classes):
    ps, rs, fs = [], [], []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        ps.append(p); rs.append(r)
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs))


def episode_metrics(y_true, y_pred, n_classes):
    acc = float((y_true == y_pred).mean())
    p, r, f1 = macro_prf(y_true, y_pred, n_classes)
    return {"acc": acc, "precision": p, "recall": r, "f1": f1}


def t_interval(values, conf=0.95):
    """95% Student t-interval over per-fold means — one value per held-out subject."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()), 0.0
    half = stats.t.ppf(0.5 + conf / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(half)
