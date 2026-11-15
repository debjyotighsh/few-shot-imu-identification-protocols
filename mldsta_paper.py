"""
ML-DSTA: CNN + FFT -> DSTIM -> task-specific meta-learners.

Paper-faithful build of "Meta-Learned Dual-Stream Spectro-Temporal Architecture for Human
Activity Recognition and Gait-Based User Identification" (the original ML-DSTA manuscript). It starts
from mldsta_gpu.py and changes only what the manuscript specifies differently, each marked
with  # [PAPER]:

  a. DSTIM output follows eq. (10): z = LayerNorm(a_t*z'_t + a_f*z'_f + W_m[(a_t*z'_t)*(a_f*z'_f)]),
     with z in R^D for both tasks (mldsta_gpu.py used a Linear+LayerNorm over the plain sum and
     a 256-d gait embedding).
  b. Gait meta-training is MAML-style (eqs. 13-14): M inner SGD steps on the support set with
     m_arc = 0, differentiable through `higher`, then the margin ArcFace meta-loss on the query
     set against prototypes from the adapted encoder. mldsta_gpu.py skipped the inner loop
     during training and only adapted at test time.
  c. FFT band masking and gait-support augmentation are not described in the paper and are off
     by default (CONFIG['fft_mask_ratio'], CONFIG['augment_gait_support'] restore them).
  d. --variant {full,spectral,temporal,concat} runs the ablations of Section IV-E / Tables 4-5.

Per-fold metrics go to mldsta_paper_<dataset>_<variant>_perfold.csv, the same wide layout
stats_tests.py already reads for --proposed.

    python mldsta_paper.py --dataset UCI --limit-folds 1 --eval-episodes 50 --meta-epochs 2
    python mldsta_paper.py --dataset UCI --root "UCI HAR Dataset"
    python mldsta_paper.py --dataset WISDM --root Wisdm --variant temporal

Laptop-GPU changes inherited from mldsta_gpu.py are memory and speed only, and are marked
with  # [GPU]  so they are easy to audit:

  1. Evaluation-time inner-loop adaptation no longer builds a differentiable graph.
     `higher` is only needed when a meta-gradient flows back through the inner loop, which
     never happens at test time. A reusable scratch model + plain SGD gives identical
     numbers at a fraction of the memory.
  2. Mixed precision (optional) for the episodic loops, with the ridge solve and the
     ArcFace angular terms forced back to fp32 where fp16 is numerically unsafe.
  3. Dataset tensors can live in pinned CPU memory and stream per episode, so VRAM holds
     the model rather than the corpus.
  4. TF32, cuDNN autotuning, per-fold teardown, and an out-of-memory guard that halves the
     pre-training batch and retries instead of crashing the run.
  5. CLI flags so a fold count / episode count can be trimmed for a smoke test without
     editing the file.

--amp applies to pre-training, the activity episodes and evaluation; the gait MAML step
always runs in fp32 because its inner-loop gradients are taken without a loss scaler.
"""

import argparse
import contextlib
import copy
import gc
import os
import random
import tarfile
import time
import urllib.request
import warnings
import zipfile

import higher
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch.optim.swa_utils import SWALR, AveragedModel
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =========================================================
# 0. Reproducibility & Configuration
# =========================================================
CONFIG = {
    'dataset': "UCI",  # "WISDM" or "UCI"
    'seq_len': 128,
    'step_size': 64,

    # Activity Recognition
    'n_way_act': 6,
    'k_shot_act': 5,
    'q_query_act': 15,
    'ridge_penalty': 0.5,

    # Gait/Biometric Recognition
    'n_way_gait': 5,
    'k_shot_gait': 15,
    'q_query_gait': 10,
    'k_sub_centers': 2,
    'arcface_scale': 30.0,
    'arcface_margin': 0.50,
    'inner_lr': 0.01,
    'inner_steps': 5,
    # meta-learning study (evaluation_protocol.md): how the identification encoder is trained
    'gait_training': 'maml',  # maml (the paper's, second order) | fomaml | sup
    'sup_loss': 'ce',         # sup only: ce (linear head) | arc (sub-center ArcFace head)
    'gait_lr': 0.001,         # Adam learning rate of the identification encoder
    # self-inclusion check (evaluation_protocol.md): leave-one-out own-identity prototypes in the inner loop
    'loo_inner': False,

    # Training & Evaluation Protocol
    'meta_epochs': 10,
    'episodes_per_epoch': 50,
    'eval_episodes': 600,
    'val_episodes': 20,
    'pretrain_epochs': 5,
    'pretrain_batch': 256,
    'val_split_ratio': 0.2,
    'early_stop_patience': 3,

    # Extracted Magic Numbers
    'fft_mask_ratio': 0.0,          # [PAPER] not in the manuscript; mldsta_gpu.py used 0.15
    'augment_gait_support': False,  # [PAPER] not in the manuscript; mldsta_gpu.py used True
    'supcon_temp': 0.05,
    'hidden_dim': 128,
    'variant': 'full',              # [PAPER] ablation: full | spectral | temporal | concat

    # DSTIM Regularization (VICReg-style)
    'consistency_weight': 0.05,
    'lambda_sim': 25.0,
    'lambda_var': 25.0,
    'lambda_cov': 1.0,

    # [GPU] laptop-specific switches
    'amp': False,             # mixed precision in the episodic loops
    'data_on_gpu': None,      # None = decide from free VRAM
    'deterministic': True,    # False enables cuDNN autotuning (faster, less reproducible)
    'use_higher_at_eval': False,   # True restores the original higher-based eval path
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = CONFIG['deterministic']
    torch.backends.cudnn.benchmark = not CONFIG['deterministic']


def configure_backend():
    """[GPU] TF32 matmuls and cuDNN autotuning, plus a report of what we are running on."""
    if device.type != "cuda":
        print("CUDA not available - running on CPU. Expect this to be slow.")
        return 0.0
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024 ** 3
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {props.name}  |  {total_gb:.1f} GB VRAM  |  compute {props.major}.{props.minor}")
    if CONFIG['data_on_gpu'] is None:
        CONFIG['data_on_gpu'] = total_gb >= 6.0
    if total_gb < 6.0:
        CONFIG['pretrain_batch'] = min(CONFIG['pretrain_batch'], 128)
        print(f"Small VRAM detected: pre-training batch set to {CONFIG['pretrain_batch']}, "
              f"dataset kept in CPU memory.")
    return total_gb


# [GPU] AMP helpers. autocast is a no-op on CPU and when --amp is off.
def amp_autocast():
    if CONFIG['amp'] and device.type == 'cuda':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return contextlib.nullcontext()


def make_scaler():
    enabled = CONFIG['amp'] and device.type == 'cuda'
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except AttributeError:                              # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def fetch(raw, idx):
    """[GPU] Gather windows, streaming from pinned CPU memory when the corpus is off-GPU."""
    if raw.is_cuda:
        return raw[idx]
    return raw[idx.cpu()].to(device, non_blocking=True)


def cuda_mem_note():
    if device.type != 'cuda':
        return ""
    return (f" | peak VRAM {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB")


# =========================================================
# 1. DATA PIPELINES
# =========================================================
def load_wisdm(root=None):
    data_dir = "./data"
    primary_url = "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz"
    tar_path = os.path.join(data_dir, "WISDM_ar_latest.tar.gz")
    extracted_dir = os.path.join(data_dir, "WISDM_ar_v1.1")
    file_path = os.path.join(extracted_dir, "WISDM_ar_v1.1_raw.txt")
    fallback_url = ("https://raw.githubusercontent.com/brangerbriz/machine-learning-docs/"
                    "master/data/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt")

    # [GPU] accept a local path (file or folder) so nothing is downloaded on a laptop
    if root:
        if os.path.isdir(root):
            hits = [f for f in os.listdir(root)
                    if f.lower().endswith(".txt") and "raw" in f.lower()]
            if not hits:
                raise FileNotFoundError(f"No WISDM raw .txt in {root}")
            file_path = os.path.join(root, hits[0])
        else:
            file_path = root

    if not os.path.exists(file_path):
        os.makedirs(extracted_dir, exist_ok=True)
        try:
            print("Downloading WISDM Dataset (primary source)...")
            urllib.request.urlretrieve(primary_url, tar_path)
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=data_dir)
            if not os.path.exists(file_path):
                raise FileNotFoundError("raw.txt not found after extracting primary tarball.")
        except Exception as e:
            print(f"Primary WISDM source failed ({e}); falling back to GitHub mirror...")
            urllib.request.urlretrieve(fallback_url, file_path)

    print(f"Parsing WISDM raw text file: {file_path}")
    cols = ['user', 'activity', 'timestamp', 'x', 'y', 'z']
    df = pd.read_csv(file_path, header=None, names=cols, on_bad_lines='skip')
    df['z'] = df['z'].astype(str).str.replace(';', '', regex=False)
    df['z'] = pd.to_numeric(df['z'], errors='coerce')
    df = df.dropna()
    df['m'] = np.sqrt(df['x'] ** 2 + df['y'] ** 2 + df['z'] ** 2)

    le = LabelEncoder()
    df['activity'] = le.fit_transform(df['activity'])

    segments, labels, subjects = [], [], []
    for (user, activity), group in df.groupby(['user', 'activity']):
        data = group[['x', 'y', 'z', 'm']].values.astype(np.float32)
        if len(data) < CONFIG['seq_len']:
            continue
        indices = range(0, len(data) - CONFIG['seq_len'] + 1, CONFIG['step_size'])
        segments.extend([data[i: i + CONFIG['seq_len']].T for i in indices])
        labels.extend([activity] * len(indices))
        subjects.extend([user] * len(indices))

    return np.asarray(segments, dtype=np.float32), np.array(labels), np.array(subjects), le.classes_


def load_uci(root=None):
    data_dir = "./data"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
    zip_path = os.path.join(data_dir, "UCI_HAR_Dataset.zip")
    extracted_dir = root if root else os.path.join(data_dir, "UCI HAR Dataset")

    if not os.path.exists(extracted_dir):
        os.makedirs(data_dir, exist_ok=True)
        print("Downloading UCI HAR Dataset...")
        import requests
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
        with open(zip_path, 'wb') as f:
            f.write(response.content)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

    def load_signals(group_name):
        filepath = os.path.join(extracted_dir, group_name, "Inertial Signals")
        filenames = [
            f"total_acc_x_{group_name}.txt", f"total_acc_y_{group_name}.txt", f"total_acc_z_{group_name}.txt",
            f"body_acc_x_{group_name}.txt", f"body_acc_y_{group_name}.txt", f"body_acc_z_{group_name}.txt",
            f"body_gyro_x_{group_name}.txt", f"body_gyro_y_{group_name}.txt", f"body_gyro_z_{group_name}.txt"
        ]
        signals = [pd.read_csv(os.path.join(filepath, n), sep=r"\s+", header=None).values
                   for n in filenames]
        return np.dstack(signals).transpose(0, 2, 1).astype(np.float32)

    print(f"Parsing UCI HAR pre-windowed signals: {extracted_dir}")
    train_x = load_signals('train')
    train_y = pd.read_csv(os.path.join(extracted_dir, 'train', 'y_train.txt'),
                          sep=r"\s+", header=None).values.flatten()
    train_sub = pd.read_csv(os.path.join(extracted_dir, 'train', 'subject_train.txt'),
                            sep=r"\s+", header=None).values.flatten()

    test_x = load_signals('test')
    test_y = pd.read_csv(os.path.join(extracted_dir, 'test', 'y_test.txt'),
                         sep=r"\s+", header=None).values.flatten()
    test_sub = pd.read_csv(os.path.join(extracted_dir, 'test', 'subject_test.txt'),
                           sep=r"\s+", header=None).values.flatten()

    all_raw = np.concatenate([train_x, test_x], axis=0)
    all_labels = LabelEncoder().fit_transform(np.concatenate([train_y, test_y], axis=0))
    all_subs = np.concatenate([train_sub, test_sub], axis=0)
    class_names = ['Walking', 'Walking_Upstairs', 'Walking_Downstairs', 'Sitting', 'Standing', 'Laying']
    return all_raw, all_labels, all_subs, class_names


# =========================================================
# 2. CORE ARCHITECTURE  (unchanged)
# =========================================================
class TemporalAttentionPooling(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(in_features, in_features // 2, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(in_features // 2, 1, kernel_size=1),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        attn_weights = self.attention(x)
        return torch.sum(x * attn_weights, dim=-1)


class CNNBranch(nn.Module):
    def __init__(self, in_channels, hidden_dim=CONFIG['hidden_dim']):
        super().__init__()
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.InstanceNorm1d(64, affine=True),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.InstanceNorm1d(128, affine=True),
            nn.GELU(),
            nn.Conv1d(128, hidden_dim, kernel_size=3, padding=1),
            nn.InstanceNorm1d(hidden_dim, affine=True),
            nn.GELU(),
        )
        self.attention_pool = TemporalAttentionPooling(hidden_dim)

    def forward(self, x):
        return self.attention_pool(self.temporal_encoder(x))


class FFTBranch(nn.Module):
    def __init__(self, spectral_features, hidden_dim=CONFIG['hidden_dim']):
        super().__init__()
        self.spectral_encoder = nn.Sequential(
            nn.Linear(spectral_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, x):
        # [GPU] rfft is not implemented for fp16; run the transform in fp32 and let the
        # linear layer autocast normally.
        with torch.autocast(device_type=x.device.type, enabled=False):
            fft_complex = torch.fft.rfft(x.float(), dim=-1)
            magnitude = fft_complex.abs()
            phase = fft_complex.angle()

            if self.training:
                mask_size = int(magnitude.size(2) * CONFIG['fft_mask_ratio'])
                if mask_size > 0 and magnitude.size(2) > mask_size:
                    batch_size = magnitude.size(0)
                    starts = torch.randint(0, magnitude.size(2) - mask_size,
                                           (batch_size,), device=magnitude.device)
                    freq_idx = torch.arange(magnitude.size(2), device=magnitude.device).view(1, 1, -1)
                    starts_ = starts.view(-1, 1, 1)
                    band_mask = (freq_idx >= starts_) & (freq_idx < starts_ + mask_size)
                    magnitude = magnitude.masked_fill(band_mask, 0.0)

            fft_features = torch.cat([magnitude, phase], dim=-1)
            flat = fft_features.view(fft_features.size(0), -1)
        return self.spectral_encoder(flat)


class DSTIM(nn.Module):
    """blend, attn and mult switch off one part each for the fusion study (evaluation_protocol.md, "Fusion study");
    with all three off it is two-way FiLM fusion. The reported model uses all three, and builds its layers in
    the same order as before, so its initialization and saved weights are unchanged."""

    def __init__(self, in_dim=CONFIG['hidden_dim'], blend=True, attn=True, mult=True):
        super().__init__()
        self.blend, self.attn, self.mult = blend, attn, mult
        self.t_to_f_modulator = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, in_dim * 2)
        )
        self.f_to_t_modulator = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, in_dim * 2)
        )
        if blend:
            self.alpha_network = nn.Sequential(
                nn.Linear(in_dim * 2, in_dim), nn.GELU(), nn.Linear(in_dim, in_dim), nn.Sigmoid()
            )
        if attn:
            self.channel_attention = nn.Sequential(
                nn.Linear(in_dim * 2, in_dim), nn.GELU(), nn.Linear(in_dim, in_dim * 2), nn.Sigmoid()
            )
        # [PAPER] eq. (10): W_m in R^{D x D} acts on the multimodal interaction term only
        if mult:
            self.interaction_projection = nn.Linear(in_dim, in_dim, bias=False)
        self.output_norm = nn.LayerNorm(in_dim)

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, temporal_features, spectral_features, return_consistency=False):
        t_params = self.f_to_t_modulator(spectral_features)
        gamma_t, beta_t = t_params.chunk(2, dim=-1)

        f_params = self.t_to_f_modulator(temporal_features)
        gamma_f, beta_f = f_params.chunk(2, dim=-1)

        if self.blend:
            joint_context = torch.cat([temporal_features, spectral_features], dim=-1)
            alpha = self.alpha_network(joint_context)
            gamma_shared = (alpha * gamma_t) + ((1.0 - alpha) * gamma_f)
            interacted_t = (temporal_features * gamma_shared) + beta_t
            interacted_f = (spectral_features * gamma_shared) + beta_f
        else:      # each stream keeps the scale its partner predicted for it
            interacted_t = (temporal_features * gamma_t) + beta_t
            interacted_f = (spectral_features * gamma_f) + beta_f

        consistency_loss = None
        if return_consistency:
            consistency_loss = self.compute_vicreg_loss(interacted_t, interacted_f)

        if self.attn:
            joint_features = torch.cat([interacted_t, interacted_f], dim=-1)
            attention_weights = self.channel_attention(joint_features)
            att_t, att_f = attention_weights.chunk(2, dim=-1)
            weighted_t = interacted_t * att_t
            weighted_f = interacted_f * att_f
        else:
            weighted_t, weighted_f = interacted_t, interacted_f
        fused = weighted_t + weighted_f
        if self.mult:
            fused = fused + self.interaction_projection(weighted_t * weighted_f)
        fused = self.output_norm(fused)

        if return_consistency:
            return fused, consistency_loss
        return fused

    def compute_vicreg_loss(self, interacted_t, interacted_f):
        # [GPU] covariance in fp32: fp16 accumulation of a D x D outer product loses
        # precision badly and can produce NaNs under autocast.
        interacted_t = interacted_t.float()
        interacted_f = interacted_f.float()
        N, D = interacted_t.size()
        sim_loss = F.mse_loss(interacted_t, interacted_f)

        if N > 1:
            std_t = torch.sqrt(interacted_t.var(dim=0) + 1e-04)
            std_f = torch.sqrt(interacted_f.var(dim=0) + 1e-04)
            var_loss = torch.mean(F.relu(1.0 - std_t)) + torch.mean(F.relu(1.0 - std_f))

            t_centered = interacted_t - interacted_t.mean(dim=0)
            f_centered = interacted_f - interacted_f.mean(dim=0)
            cov_t = (t_centered.T @ t_centered) / (N - 1)
            cov_f = (f_centered.T @ f_centered) / (N - 1)

            cov_loss = (self.off_diagonal(cov_t).pow(2).sum() / D) + \
                       (self.off_diagonal(cov_f).pow(2).sum() / D)
        else:
            var_loss = torch.tensor(0.0, device=interacted_t.device)
            cov_loss = torch.tensor(0.0, device=interacted_t.device)

        return (CONFIG['lambda_sim'] * sim_loss) + \
               (CONFIG['lambda_var'] * var_loss) + \
               (CONFIG['lambda_cov'] * cov_loss)


class GatedFusion(nn.Module):
    """Fusion study: z = LayerNorm(g * z_t + (1 - g) * z_f), g = sigmoid(MLP([z_t; z_f])), MLP 2D -> D -> D."""

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.Sigmoid())
        self.output_norm = nn.LayerNorm(d)

    def forward(self, zt, zf):
        g = self.gate(torch.cat([zt, zf], dim=-1))
        return self.output_norm(g * zt + (1.0 - g) * zf)


# fusion-study variants built on DSTIM, with the parts each one keeps (blend, attn, mult)
DSTIM_PARTS = {'full': (True, True, True), 'noblend': (False, True, True), 'noattn': (True, False, True),
               'nomult': (True, True, False), 'film': (False, False, False)}
CONCAT_MLP_HIDDEN = 600      # 385 * 600 + 384 = 231,384 fusion parameters, against DSTIM's 231,040


class DualStreamEncoder(nn.Module):
    """Temporal stream + spectral stream fused by DSTIM, eqs. (1)-(10).

    [PAPER] `variant` selects the ablations of Section IV-E:
      full     - both streams, DSTIM fusion (the proposed model)
      spectral - temporal stream removed
      temporal - spectral stream removed
      concat   - both streams, DSTIM replaced by plain concatenation
    and the fusion study (evaluation_protocol.md, "Fusion study"):
      concatmlp - concatenation, then an MLP 2D -> 600 -> D and LayerNorm, parameter-matched to DSTIM
      gated     - GatedFusion
      film, noblend, noattn, nomult - DSTIM with parts removed (DSTIM_PARTS)
    Only the DSTIM-based variants have the z'_t / z'_f pair that L_cons is defined on, so the other variants
    return a zero consistency term.
    """

    def __init__(self, in_channels, spectral_features, variant='full', normalize=False):
        super().__init__()
        d = CONFIG['hidden_dim']
        self.variant = variant
        self.normalize = normalize
        self.cnn_branch = CNNBranch(in_channels, d) if variant != 'spectral' else None
        self.fft_branch = FFTBranch(spectral_features, d) if variant != 'temporal' else None
        if variant in DSTIM_PARTS:
            self.dstim = DSTIM(d, *DSTIM_PARTS[variant])
        elif variant == 'gated':
            self.fusion = GatedFusion(d)
        elif variant == 'concatmlp':
            self.fusion = nn.Sequential(nn.Linear(2 * d, CONCAT_MLP_HIDDEN), nn.GELU(),
                                        nn.Linear(CONCAT_MLP_HIDDEN, d), nn.LayerNorm(d))
        else:
            self.output_norm = nn.LayerNorm(2 * d if variant == 'concat' else d)

    def pretrain_branch(self):
        """The stream SupCon pre-training targets: the CNN branch, or the FFT branch when the
        temporal stream is ablated away."""
        return self.cnn_branch if self.cnn_branch is not None else self.fft_branch

    def forward(self, x, return_consistency=False):
        cons = None
        if self.variant in DSTIM_PARTS:
            out = self.dstim(self.cnn_branch(x), self.fft_branch(x), return_consistency)
            z, cons = out if return_consistency else (out, None)
        elif self.variant == 'gated':
            z = self.fusion(self.cnn_branch(x), self.fft_branch(x))
        elif self.variant == 'concatmlp':
            z = self.fusion(torch.cat([self.cnn_branch(x), self.fft_branch(x)], dim=-1))
        elif self.variant == 'concat':
            z = self.output_norm(torch.cat([self.cnn_branch(x), self.fft_branch(x)], dim=-1))
        else:
            z = self.output_norm(self.pretrain_branch()(x))

        if self.normalize:
            z = F.normalize(z, p=2, dim=1)
        if return_consistency:
            return z, (cons if cons is not None else z.new_zeros(()))
        return z


# =========================================================
# 3. EPISODE GENERATORS
# =========================================================
def generate_episode_indices(mask, n_way, k_shot, q_query, group_ids, required_subject=None):
    """Returns support/query indices, episodic labels, and the episodic-label -> global-id map."""
    valid_ids = torch.unique(group_ids[mask])
    actual_n_way = min(n_way, len(valid_ids))

    if actual_n_way == 0 or (required_subject is not None and required_subject not in valid_ids):
        raise ValueError("Missing data.")

    if required_subject is not None:
        remaining = valid_ids[valid_ids != required_subject]
        perm = torch.randperm(len(remaining), device=valid_ids.device)
        selected_ids = torch.cat([
            torch.tensor([required_subject], device=valid_ids.device),
            remaining[perm[:actual_n_way - 1]]
        ])
    else:
        perm = torch.randperm(len(valid_ids), device=valid_ids.device)
        selected_ids = valid_ids[perm[:actual_n_way]]

    support_indices, query_indices, support_labels, query_labels = [], [], [], []

    for episodic_label, entity_id in enumerate(selected_ids.tolist()):
        entity_mask = (group_ids == entity_id) & mask
        indices = torch.where(entity_mask)[0]
        n = len(indices)
        shuffled = indices[torch.randperm(n, device=indices.device)]

        if n >= (k_shot + q_query):
            chosen_support = shuffled[:k_shot]
            chosen_query = shuffled[k_shot:k_shot + q_query]
        else:
            n_support_pool = max(1, round(n * k_shot / (k_shot + q_query)))
            n_support_pool = min(n_support_pool, n - 1) if n > 1 else n
            support_pool = shuffled[:n_support_pool]
            query_pool = shuffled[n_support_pool:] if n_support_pool < n else shuffled[:1]
            chosen_support = support_pool[torch.randint(0, len(support_pool), (k_shot,),
                                                        device=indices.device)]
            chosen_query = query_pool[torch.randint(0, len(query_pool), (q_query,),
                                                    device=indices.device)]

        support_indices.append(chosen_support)
        query_indices.append(chosen_query)
        support_labels.extend([episodic_label] * len(chosen_support))
        query_labels.extend([episodic_label] * len(chosen_query))

    return (torch.cat(support_indices), torch.tensor(support_labels, device=device),
            torch.cat(query_indices), torch.tensor(query_labels, device=device),
            selected_ids)


def generate_activity_episode(all_raw, all_labels, all_subs, allowed_subjects):
    mask = torch.isin(all_subs, allowed_subjects)
    s_idx, s_lbl, q_idx, q_lbl, selected_ids = generate_episode_indices(
        mask, CONFIG['n_way_act'], CONFIG['k_shot_act'], CONFIG['q_query_act'], all_labels
    )
    return fetch(all_raw, s_idx), s_lbl, fetch(all_raw, q_idx), q_lbl, selected_ids


def generate_gait_episode(all_raw, all_labels, all_subs, allowed_subjects,
                          required_subject=None, dyn_classes=None):
    mask = torch.isin(all_labels, dyn_classes) & torch.isin(all_subs, allowed_subjects)
    s_idx, s_lbl, q_idx, q_lbl, selected_ids = generate_episode_indices(
        mask, CONFIG['n_way_gait'], CONFIG['k_shot_gait'], CONFIG['q_query_gait'],
        all_subs, required_subject
    )
    return fetch(all_raw, s_idx), s_lbl, fetch(all_raw, q_idx), q_lbl, selected_ids


# =========================================================
# 4. CLASSIFIERS
# =========================================================
class MetaOptNetClassifier:
    @staticmethod
    def classify(support_embeddings, support_labels, query_embeddings, penalty=0.5):
        # [GPU] the linear solve is numerically fragile in fp16; keep it in fp32.
        support_embeddings = support_embeddings.float()
        query_embeddings = query_embeddings.float()
        n_ways = support_labels.max().item() + 1
        Y = F.one_hot(support_labels, num_classes=n_ways).float()
        N, D = support_embeddings.shape

        if N < D:
            I = torch.eye(N, device=support_embeddings.device)
            W = support_embeddings.t() @ torch.linalg.solve(
                support_embeddings @ support_embeddings.t() + penalty * I, Y
            )
        else:
            I = torch.eye(D, device=support_embeddings.device)
            W = torch.linalg.solve(
                support_embeddings.t() @ support_embeddings + penalty * I,
                support_embeddings.t() @ Y
            )
        return query_embeddings @ W


class ArcFaceClassifier:
    @staticmethod
    def compute_subcenter_prototypes(support_embeddings, support_labels, k_centers=2, max_iter=5):
        support_embeddings = support_embeddings.float()          # [GPU] fp32 k-means
        n_classes = support_labels.max().item() + 1
        d = support_embeddings.size(1)
        prototypes = torch.zeros((n_classes, k_centers, d), device=support_embeddings.device)

        for c in range(n_classes):
            class_embs = support_embeddings[support_labels == c]
            n_samples = class_embs.size(0)

            if n_samples <= k_centers:
                for k in range(min(n_samples, k_centers)):
                    prototypes[c, k] = class_embs[k]
                for k in range(n_samples, k_centers):
                    prototypes[c, k] = class_embs[0]
            else:
                indices = torch.randperm(n_samples, device=class_embs.device)[:k_centers]
                centers = class_embs[indices]
                for _ in range(max_iter):
                    dists = torch.cdist(class_embs, centers)
                    cluster_assignments = torch.argmin(dists, dim=1)
                    new_centers = torch.zeros_like(centers)
                    for k in range(k_centers):
                        m = (cluster_assignments == k)
                        new_centers[k] = class_embs[m].mean(dim=0) if m.sum() > 0 else centers[k]
                    centers = new_centers
                prototypes[c] = centers

        return F.normalize(prototypes, p=2, dim=-1)

    @staticmethod
    def compute_loss(query_embeddings, prototypes, labels, margin=0.50, scale=30.0):
        # [GPU] acos saturates in fp16 near +/-1; force fp32 for the angular terms.
        q_norm = F.normalize(query_embeddings.float(), p=2, dim=1)
        prototypes = prototypes.float()

        if prototypes.dim() == 3:
            p_flat = prototypes.view(-1, prototypes.size(-1))
            cos_theta = torch.matmul(q_norm, p_flat.T)
            cos_theta = cos_theta.view(q_norm.size(0), prototypes.size(0), prototypes.size(1))
            cos_theta, _ = torch.max(cos_theta, dim=2)
        else:
            cos_theta = torch.matmul(q_norm, prototypes.T)

        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cos_theta)
        target_logits = torch.cos(theta + margin)

        one_hot = F.one_hot(labels, num_classes=prototypes.size(0))
        logits = cos_theta * (1 - one_hot) + target_logits * one_hot
        return F.cross_entropy(logits * scale, labels)


def _subcenters_with_assignment(support_embeddings, support_labels, k_centers=2, max_iter=5):
    """compute_subcenter_prototypes' k-means, step for step and with the same random draws, keeping per class the
    window indices, the raw (unnormalised) centres and each window's sub-centre. assign is None when the class has
    at most k_centers windows, which are then the prototypes themselves (returned in place of the centres)."""
    support_embeddings = support_embeddings.float()
    n_classes = support_labels.max().item() + 1
    groups = []
    for c in range(n_classes):
        idx = torch.where(support_labels == c)[0]
        class_embs = support_embeddings[idx]
        n_samples = class_embs.size(0)
        if n_samples <= k_centers:
            groups.append((idx, class_embs, None))
            continue
        indices = torch.randperm(n_samples, device=class_embs.device)[:k_centers]
        centers = class_embs[indices]
        assign = None
        for _ in range(max_iter):
            dists = torch.cdist(class_embs, centers)
            assign = torch.argmin(dists, dim=1)
            new_centers = torch.zeros_like(centers)
            for k in range(k_centers):
                m = (assign == k)
                new_centers[k] = class_embs[m].mean(dim=0) if m.sum() > 0 else centers[k]
            centers = new_centers
        groups.append((idx, centers, assign))
    return groups


def loo_support_loss(support_embeddings, support_labels, k_centers=2, scale=30.0, use_loo=True):
    """Self-inclusion check (evaluation_protocol.md): the inner-loop support loss, sub-center ArcFace with margin 0,
    with each window's own-identity prototypes recomputed without it (k-means assignments kept); other identities'
    prototypes as usual. A window with no own prototype left keeps the usual term. use_loo=False gives the usual
    loss, for checking."""
    groups = _subcenters_with_assignment(support_embeddings, support_labels, k_centers)
    e = support_embeddings.float()
    q = F.normalize(e, p=2, dim=1)
    n, n_cls, d = e.size(0), len(groups), e.size(1)
    protos = []
    for idx, centers, assign in groups:
        if assign is None:
            protos.append(torch.stack([centers[j] if j < centers.size(0) else centers[0] for j in range(k_centers)]))
        else:
            protos.append(centers)
    P = F.normalize(torch.stack(protos), p=2, dim=-1)
    cos = torch.matmul(q, P.view(-1, d).T).view(n, n_cls, k_centers).max(dim=2)[0]
    own_std = cos.gather(1, support_labels.view(-1, 1)).squeeze(1)
    own_loo = torch.zeros(n, device=e.device)
    has = torch.zeros(n, dtype=torch.bool, device=e.device)
    if use_loo:
        for idx, centers, assign in groups:
            m, z, qi = idx.numel(), e[idx], q[idx]
            if assign is None:      # the windows are the prototypes: the own ones are the other windows
                if m < 2:
                    continue
                cand = torch.matmul(qi, F.normalize(z, p=2, dim=1).T)
                valid = ~torch.eye(m, dtype=torch.bool, device=e.device)
            else:
                sizes = torch.bincount(assign, minlength=k_centers).float()
                n_own = sizes[assign].unsqueeze(1)
                loo = (n_own * centers[assign] - z) / (n_own - 1).clamp(min=1.0)
                # a singleton cluster leaves an exact zero vector, which is masked out below but whose normalisation
                # has a NaN second derivative (the meta-gradient); put a detached non-zero placeholder there instead
                loo = torch.where(n_own > 1, loo, centers[assign].detach())
                pick = F.one_hot(assign, k_centers).bool().unsqueeze(-1)
                cands = torch.where(pick, loo.unsqueeze(1).expand(m, k_centers, d),
                                    centers.unsqueeze(0).expand(m, k_centers, d))
                cand = (F.normalize(cands, p=2, dim=-1) * qi.unsqueeze(1)).sum(-1)
                valid = ~(pick.squeeze(-1) & (n_own <= 1))
            ok = valid.any(1)
            best = cand.masked_fill(~valid, -2.0).max(1)[0]
            own_loo = own_loo.index_copy(0, idx, torch.where(ok, best, torch.zeros_like(best)))
            has = has.index_copy(0, idx, ok)
    own = torch.where(has, own_loo, own_std)
    one_hot = F.one_hot(support_labels, num_classes=n_cls)
    cos_theta = cos * (1 - one_hot) + own.unsqueeze(1) * one_hot
    cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
    target_logits = torch.cos(torch.acos(cos_theta))
    logits = cos_theta * (1 - one_hot) + target_logits * one_hot
    return F.cross_entropy(logits * scale, support_labels)


def inner_support_loss(support_embeddings, support_labels):
    """The inner-loop loss on the support set: sub-center ArcFace with margin 0, against prototypes from the support
    embeddings themselves; with CONFIG['loo_inner'], the leave-one-out version (loo_support_loss)."""
    if CONFIG['loo_inner']:
        return loo_support_loss(support_embeddings, support_labels, CONFIG['k_sub_centers'], CONFIG['arcface_scale'])
    protos = ArcFaceClassifier.compute_subcenter_prototypes(support_embeddings, support_labels, CONFIG['k_sub_centers'])
    return ArcFaceClassifier.compute_loss(support_embeddings, protos, support_labels, margin=0.0,
                                          scale=CONFIG['arcface_scale'])


# =========================================================
# 5. AUGMENTATION & UTILITIES
# =========================================================
def signal_augmentation(raw_signals):
    warp = torch.empty(raw_signals.size(0), 1, 1, device=raw_signals.device).uniform_(0.8, 1.2)
    return (raw_signals * warp) + (torch.randn_like(raw_signals) * 0.05)


def compute_supcon_loss(features, labels, temperature=CONFIG['supcon_temp']):
    features = F.normalize(features.float(), p=2, dim=1)
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)

    anchor_dot_contrast = torch.div(torch.matmul(features, features.T), temperature)
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    mask.fill_diagonal_(0)
    exp_logits = torch.exp(logits) * (1 - torch.eye(features.shape[0], device=features.device))
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

    per_anchor_positive_count = mask.sum(1)
    per_anchor_loss = (mask * log_prob).sum(1) / (per_anchor_positive_count + 1e-9)
    return -per_anchor_loss.mean()


def compute_95_ci(data):
    if len(data) < 2:
        return (float(data[0]), 0.0) if len(data) == 1 else (float('nan'), float('nan'))
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    return m, se * stats.t.ppf((1 + 0.95) / 2., n - 1)


def macro_scores(y_true, y_pred):
    y_true, y_pred = y_true.cpu(), y_pred.cpu()
    return (f1_score(y_true, y_pred, average='macro', zero_division=0),
            precision_score(y_true, y_pred, average='macro', zero_division=0),
            recall_score(y_true, y_pred, average='macro', zero_division=0))


# =========================================================
# 6. EVALUATION
# =========================================================
def pretrain_model(model, all_raw, target_labels, all_subs, train_subjects, epochs=5):
    """[GPU] batch size adapts downward on OOM instead of aborting the run."""
    sub_mask = torch.isin(all_subs, torch.tensor(train_subjects, device=all_subs.device))
    train_idx = torch.where(sub_mask)[0]
    train_labels = target_labels[sub_mask]

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scaler = make_scaler()
    model.train()
    batch_size = CONFIG['pretrain_batch']

    for epoch in range(epochs):
        perm = torch.randperm(len(train_idx), device=train_idx.device)
        i = 0
        while i < len(perm):
            sel = perm[i:i + batch_size]
            if len(sel) < 2:
                break
            try:
                x_raw = fetch(all_raw, train_idx[sel])
                y = train_labels[sel]
                optimizer.zero_grad(set_to_none=True)
                with amp_autocast():
                    v1, v2 = signal_augmentation(x_raw), signal_augmentation(x_raw)
                    features = torch.cat([model(v1), model(v2)], dim=0)
                loss = compute_supcon_loss(features, torch.cat([y, y], dim=0))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                i += batch_size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                batch_size = max(16, batch_size // 2)
                CONFIG['pretrain_batch'] = batch_size
                print(f"  [GPU] OOM during pre-training -> batch size reduced to {batch_size}")


def evaluate_activity_task(model, support_raw, support_labels, query_raw, query_labels):
    model.eval()
    with torch.no_grad():
        with amp_autocast():
            support_emb = model(support_raw)
            query_emb = model(query_raw)
        logits = MetaOptNetClassifier.classify(support_emb, support_labels, query_emb,
                                               CONFIG['ridge_penalty'])
        predictions = torch.argmax(logits, dim=1)
        acc = (predictions == query_labels).float().mean().item()
        f1, precision, recall = macro_scores(query_labels, predictions)
        return acc, f1, precision, recall


class GaitAdapter:
    """[GPU] Reusable scratch model for test-time inner-loop adaptation.

    At evaluation no meta-gradient flows back through the inner loop, so the differentiable
    `higher` context is unnecessary: it keeps a full parameter copy plus the graph of all
    five inner steps alive for every one of the 600 episodes per fold. Loading weights into
    one persistent scratch model and stepping plain SGD gives the same adapted parameters
    with a fraction of the memory and roughly 3x the throughput.

    Set CONFIG['use_higher_at_eval'] = True to restore the original code path if you want
    to verify the two agree.
    """

    def __init__(self, template_model):
        self.model = copy.deepcopy(template_model).to(device)
        self.opt = optim.SGD(self.model.parameters(), lr=CONFIG['inner_lr'])

    def _adapt(self, source_model, support_raw, support_labels):
        self.model.load_state_dict(source_model.state_dict())
        self.model.train()
        for _ in range(CONFIG['inner_steps']):
            self.opt.zero_grad(set_to_none=True)
            support_emb, support_cons = self.model(support_raw, return_consistency=True)
            loss = inner_support_loss(support_emb, support_labels)
            (loss + CONFIG['consistency_weight'] * support_cons).backward()
            self.opt.step()
        self.model.eval()
        return self.model

    def evaluate(self, source_model, support_raw, support_labels, query_raw, query_labels):
        fmodel = self._adapt(source_model, support_raw, support_labels)
        with torch.no_grad():
            final_protos = ArcFaceClassifier.compute_subcenter_prototypes(
                fmodel(support_raw), support_labels, CONFIG['k_sub_centers'])
            query_emb = fmodel(query_raw)
            query_emb_aug = fmodel(signal_augmentation(query_raw))
            return score_against_prototypes(query_emb, query_emb_aug, final_protos, query_labels)


def score_against_prototypes(query_emb, query_emb_aug, protos, query_labels):
    p_norm = F.normalize(protos.view(-1, protos.size(-1)).float(), p=2, dim=1)
    cos_orig = torch.matmul(F.normalize(query_emb.float(), p=2, dim=1), p_norm.T)
    cos_aug = torch.matmul(F.normalize(query_emb_aug.float(), p=2, dim=1), p_norm.T)
    cos_sim = (cos_orig + cos_aug) / 2.0
    cos_sim = cos_sim.view(query_emb.size(0), protos.size(0), protos.size(1))
    cos_sim, _ = torch.max(cos_sim, dim=2)
    predictions = torch.argmax(cos_sim, dim=1)
    acc = (predictions == query_labels).float().mean().item()
    f1, precision, recall = macro_scores(query_labels, predictions)
    return acc, f1, precision, recall


def evaluate_gait_episode_higher(model, support_raw, support_labels, query_raw, query_labels):
    """Original higher-based path, kept for verification (CONFIG['use_higher_at_eval'])."""
    inner_opt = torch.optim.SGD(model.parameters(), lr=CONFIG['inner_lr'])
    # [GPU] track_higher_grads=False stops the second-order graph being retained.
    with higher.innerloop_ctx(model, inner_opt, copy_initial_weights=True,
                              track_higher_grads=False) as (fmodel, diffopt):
        fmodel.train()
        for _ in range(CONFIG['inner_steps']):
            support_emb, support_cons = fmodel(support_raw, return_consistency=True)
            arc_loss = inner_support_loss(support_emb, support_labels)
            diffopt.step(arc_loss + CONFIG['consistency_weight'] * support_cons)

        fmodel.eval()
        with torch.no_grad():
            final_protos = ArcFaceClassifier.compute_subcenter_prototypes(
                fmodel(support_raw), support_labels, CONFIG['k_sub_centers'])
            return score_against_prototypes(fmodel(query_raw),
                                            fmodel(signal_augmentation(query_raw)),
                                            final_protos, query_labels)


def evaluate_gait_episode(model, adapter, support_raw, support_labels, query_raw, query_labels):
    if CONFIG['use_higher_at_eval']:
        return evaluate_gait_episode_higher(model, support_raw, support_labels,
                                            query_raw, query_labels)
    return adapter.evaluate(model, support_raw, support_labels, query_raw, query_labels)


def run_validation_pass(activity_model, gait_model, adapter, all_raw, all_labels, all_subs,
                        val_subs_tensor, dyn_classes_tensor):
    activity_model.eval()
    gait_model.eval()
    act_accs, gait_accs = [], []

    with torch.no_grad():
        for _ in range(CONFIG['val_episodes']):
            try:
                sr, sl, qr, ql, _ = generate_activity_episode(all_raw, all_labels, all_subs,
                                                              val_subs_tensor)
                with amp_autocast():
                    s_emb = activity_model(sr)
                    q_emb = activity_model(qr)
                logits = MetaOptNetClassifier.classify(s_emb, sl, q_emb, CONFIG['ridge_penalty'])
                act_accs.append((torch.argmax(logits, dim=1) == ql).float().mean().item())
            except ValueError:
                pass

    for _ in range(CONFIG['val_episodes']):
        try:
            sr, sl, qr, ql, _ = generate_gait_episode(all_raw, all_labels, all_subs,
                                                      val_subs_tensor,
                                                      dyn_classes=dyn_classes_tensor)
            acc, _, _, _ = evaluate_gait_episode(gait_model, adapter, sr, sl, qr, ql)
            gait_accs.append(acc)
        except ValueError:
            pass

    activity_model.train()
    gait_model.train()
    return (float(np.mean(act_accs)) if act_accs else float('nan'),
            float(np.mean(gait_accs)) if gait_accs else float('nan'))


def gait_meta_step(gait_model, gait_opt, support_raw, support_labels, query_raw, query_labels,
                   margin):
    """[PAPER] One MAML outer step for gait identification, eqs. (13)-(14).

    Inner loop: M differentiable SGD steps on the support set with m_arc = 0 (eq. 13).
    Outer loss: sub-center ArcFace with the scheduled margin on the query set, scored against
    prototypes recomputed from the adapted encoder, plus rho * L_cons (eq. 14). The meta-gradient
    flows back through the inner loop to theta via `higher`. Runs in fp32: the inner-loop
    gradients are taken without a loss scaler, so fp16 would underflow.
    """
    if CONFIG['augment_gait_support']:
        support_raw = signal_augmentation(support_raw)
    inner_opt = optim.SGD(gait_model.parameters(), lr=CONFIG['inner_lr'])
    gait_opt.zero_grad(set_to_none=True)
    with higher.innerloop_ctx(gait_model, inner_opt, copy_initial_weights=False) as (fmodel, diffopt):
        for _ in range(CONFIG['inner_steps']):
            s_emb, s_cons = fmodel(support_raw, return_consistency=True)
            inner_loss = inner_support_loss(s_emb, support_labels)
            diffopt.step(inner_loss + CONFIG['consistency_weight'] * s_cons)

        s_emb, s_cons = fmodel(support_raw, return_consistency=True)
        q_emb, q_cons = fmodel(query_raw, return_consistency=True)
        protos = ArcFaceClassifier.compute_subcenter_prototypes(
            s_emb, support_labels, CONFIG['k_sub_centers'])
        loss = ArcFaceClassifier.compute_loss(
            q_emb, protos, query_labels, margin, CONFIG['arcface_scale'])
        loss = loss + CONFIG['consistency_weight'] * ((s_cons + q_cons) / 2.0)
        loss.backward()
    if CONFIG.get('log_grad_norm'):      # fusion study: gradient norm of the outer step, read only for the log
        global LAST_GRAD_NORM
        LAST_GRAD_NORM = float(torch.norm(torch.stack([p.grad.detach().norm() for p in gait_model.parameters()
                                                       if p.grad is not None])))
    gait_opt.step()
    return loss.item()


LAST_GRAD_NORM = float('nan')


def _grad_norm(params):
    g = [p.grad.detach().norm() for p in params if p.grad is not None]
    return float(torch.norm(torch.stack(g))) if g else float('nan')


def gait_fomaml_step(gait_model, gait_opt, fast, support_raw, support_labels, query_raw, query_labels, margin):
    """First-order MAML (meta-learning study): gait_meta_step's inner loop and outer loss, run on `fast`, a copy
    of gait_model; the outer gradient is taken at the adapted weights and applied to gait_model's weights,
    without differentiating through the inner loop."""
    if CONFIG['augment_gait_support']:
        support_raw = signal_augmentation(support_raw)
    fast.load_state_dict(gait_model.state_dict())
    fast.train()
    inner_opt = optim.SGD(fast.parameters(), lr=CONFIG['inner_lr'])
    for _ in range(CONFIG['inner_steps']):
        inner_opt.zero_grad(set_to_none=True)
        s_emb, s_cons = fast(support_raw, return_consistency=True)
        inner_loss = inner_support_loss(s_emb, support_labels)
        (inner_loss + CONFIG['consistency_weight'] * s_cons).backward()
        inner_opt.step()
    inner_opt.zero_grad(set_to_none=True)
    s_emb, s_cons = fast(support_raw, return_consistency=True)
    q_emb, q_cons = fast(query_raw, return_consistency=True)
    protos = ArcFaceClassifier.compute_subcenter_prototypes(s_emb, support_labels, CONFIG['k_sub_centers'])
    loss = ArcFaceClassifier.compute_loss(q_emb, protos, query_labels, margin, CONFIG['arcface_scale'])
    loss = loss + CONFIG['consistency_weight'] * ((s_cons + q_cons) / 2.0)
    loss.backward()
    gait_opt.zero_grad(set_to_none=True)
    for p, fp in zip(gait_model.parameters(), fast.parameters()):
        p.grad = None if fp.grad is None else fp.grad.detach().clone()
    if CONFIG.get('log_grad_norm'):
        global LAST_GRAD_NORM
        LAST_GRAD_NORM = _grad_norm(gait_model.parameters())
    gait_opt.step()
    return loss.item()


class SupHead(nn.Module):
    """Classification head over the training identities for supervised training of the identification encoder
    (meta-learning study): `ce`, a linear layer under cross-entropy; or `arc`, sub-center ArcFace with
    k_sub_centers centres per identity, scored as ArcFaceClassifier.compute_loss scores prototypes."""

    def __init__(self, d, n_classes, loss):
        super().__init__()
        self.loss_type = loss
        if loss == 'ce':
            self.fc = nn.Linear(d, n_classes)
        else:
            self.centers = nn.Parameter(torch.randn(n_classes, CONFIG['k_sub_centers'], d) * 0.01)

    def forward(self, z, labels, margin):
        if self.loss_type == 'ce':
            return F.cross_entropy(self.fc(z.float()), labels)
        return ArcFaceClassifier.compute_loss(z, F.normalize(self.centers, p=2, dim=-1), labels, margin,
                                              CONFIG['arcface_scale'])


def gait_sup_step(gait_model, head, opt, x, y, margin):
    """One supervised step of the identification encoder on a batch of training windows, plus rho * L_cons."""
    opt.zero_grad(set_to_none=True)
    z, cons = gait_model(x, return_consistency=True)
    loss = head(z, y, margin) + CONFIG['consistency_weight'] * cons
    loss.backward()
    if CONFIG.get('log_grad_norm'):
        global LAST_GRAD_NORM
        LAST_GRAD_NORM = _grad_norm(gait_model.parameters())
    opt.step()
    return loss.item()


# =========================================================
# 7. MAIN TRAINING LOOP
# =========================================================
def parse_args():
    ap = argparse.ArgumentParser(description="ML-DSTA, paper-faithful build")
    ap.add_argument("--dataset", choices=["UCI", "WISDM"], default=CONFIG['dataset'])
    ap.add_argument("--variant", choices=["full", "spectral", "temporal", "concat"],
                    default=CONFIG['variant'], help="ablation of Section IV-E")
    ap.add_argument("--root", default=None, help="local dataset path (skips download)")
    ap.add_argument("--amp", action="store_true", help="mixed precision in episodic loops")
    ap.add_argument("--fast", action="store_true",
                    help="cuDNN autotuning instead of deterministic kernels")
    ap.add_argument("--cpu-data", action="store_true",
                    help="keep the corpus in pinned CPU memory (saves VRAM)")
    ap.add_argument("--gpu-data", action="store_true", help="force the corpus onto the GPU")
    ap.add_argument("--limit-folds", type=int, default=0, help="0 = all subjects")
    ap.add_argument("--meta-epochs", type=int, default=CONFIG['meta_epochs'])
    ap.add_argument("--eval-episodes", type=int, default=CONFIG['eval_episodes'])
    ap.add_argument("--pretrain-batch", type=int, default=CONFIG['pretrain_batch'])
    ap.add_argument("--use-higher-at-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    CONFIG.update(dataset=args.dataset, variant=args.variant, amp=args.amp,
                  meta_epochs=args.meta_epochs,
                  eval_episodes=args.eval_episodes, pretrain_batch=args.pretrain_batch,
                  deterministic=not args.fast, use_higher_at_eval=args.use_higher_at_eval)
    if args.cpu_data:
        CONFIG['data_on_gpu'] = False
    if args.gpu_data:
        CONFIG['data_on_gpu'] = True

    configure_backend()
    set_seed(args.seed)

    print(f"\n{'=' * 60}")
    print(f" CNN + FFT -> DSTIM -> CLASSIFIER  (variant: {CONFIG['variant']})")
    print(f" {CONFIG['dataset']} | AMP={CONFIG['amp']} | data on "
          f"{'GPU' if CONFIG['data_on_gpu'] else 'CPU'} | deterministic={CONFIG['deterministic']}")
    print(f"{'=' * 60}\n")

    if CONFIG['dataset'] == "WISDM":
        raw, lbl, sub, classes = load_wisdm(args.root)
        in_ch, spec_feat = 4, 520
        dyn_classes = [i for i, n in enumerate(classes)
                       if n.lower() in ['walking', 'jogging', 'upstairs', 'downstairs']]
    else:
        raw, lbl, sub, classes = load_uci(args.root)
        in_ch, spec_feat = 9, 1170
        dyn_classes = [i for i, n in enumerate(classes) if 'walking' in n.lower()]

    # [GPU] labels and subject ids are tiny and stay on the GPU for fast masking; the raw
    # corpus is the big tensor, so it can be pinned on the host and streamed per episode.
    all_raw = torch.from_numpy(np.ascontiguousarray(raw)).float()
    if CONFIG['data_on_gpu']:
        all_raw = all_raw.to(device)
    elif device.type == 'cuda':
        all_raw = all_raw.pin_memory()
    all_labels = torch.LongTensor(lbl).to(device)
    all_subs = torch.LongTensor(sub).to(device)
    dyn_classes_tensor = torch.tensor(dyn_classes, device=device)
    unique_subjects = torch.unique(all_subs).tolist()
    # [GPU] --limit-folds restricts how many folds are *run*; the training pool must stay
    # the full cohort, otherwise a truncated list leaves no training subjects at all.
    fold_subjects = unique_subjects[:args.limit_folds] if args.limit_folds else unique_subjects
    if args.limit_folds:
        print(f"Running {len(fold_subjects)} of {len(unique_subjects)} folds "
              f"(training pool still uses all remaining subjects).")

    print(f"Windows: {tuple(all_raw.shape)} | subjects: {len(torch.unique(all_subs))} | "
          f"classes: {len(classes)} | corpus {all_raw.element_size() * all_raw.nelement() / 1024**2:.0f} MB")

    results = {"act_acc": [], "act_f1": [], "act_prec": [], "act_rec": [],
               "gait_acc": [], "gait_f1": [], "gait_prec": [], "gait_rec": []}
    skipped_fold_tasks = {"act": 0, "gait": 0}

    for fold_idx, test_subject in enumerate(tqdm(fold_subjects, desc="LOSO Folds")):
        fold_start = time.time()
        available_train_subjects = [s for s in unique_subjects if s != test_subject]
        random.shuffle(available_train_subjects)
        num_val = int(len(available_train_subjects) * CONFIG['val_split_ratio'])
        val_subjects = available_train_subjects[:max(1, num_val)]
        train_subjects = available_train_subjects[max(1, num_val):]

        # [GPU] fail loudly rather than silently training on nothing
        if len(train_subjects) < max(2, CONFIG['n_way_gait'] - 1):
            raise RuntimeError(
                f"Fold {fold_idx}: only {len(train_subjects)} training subjects available; "
                f"gait episodes need at least {CONFIG['n_way_gait'] - 1} distractors.")

        train_subs_tensor = torch.tensor(train_subjects, device=device)
        val_subs_tensor = torch.tensor(val_subjects, device=device)

        activity_model = DualStreamEncoder(in_ch, spec_feat, CONFIG['variant']).to(device)
        gait_model = DualStreamEncoder(in_ch, spec_feat, CONFIG['variant'],
                                       normalize=True).to(device)
        adapter = GaitAdapter(gait_model)          # [GPU] one scratch model per fold

        act_opt = optim.Adam(activity_model.parameters(), lr=0.001, weight_decay=1e-4)
        gait_opt = optim.Adam(gait_model.parameters(), lr=0.001, weight_decay=1e-4)
        act_scaler = make_scaler()

        pretrain_model(activity_model.pretrain_branch(), all_raw, all_labels, all_subs,
                       train_subjects, CONFIG['pretrain_epochs'])
        # target_labels == all_subs here deliberately: the gait CNN branch is pre-trained
        # with subject-ID supervised contrastive learning, not activity labels.
        pretrain_model(gait_model.pretrain_branch(), all_raw, all_subs, all_subs,
                       train_subjects, CONFIG['pretrain_epochs'])

        swa_act = AveragedModel(activity_model)
        swa_gait = AveragedModel(gait_model)
        swa_sch_act = SWALR(act_opt, 0.0005)
        swa_sch_gait = SWALR(gait_opt, 0.0005)

        best_val_score = -float('inf')
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(CONFIG['meta_epochs']):
            is_swa = epoch >= (CONFIG['meta_epochs'] * 0.5)

            for _ in range(CONFIG['episodes_per_epoch']):
                cur_margin = min(CONFIG['arcface_margin'],
                                 CONFIG['arcface_margin'] * (epoch / (CONFIG['meta_epochs'] * 0.5)))

                # ---- activity episode
                try:
                    sr_a, sl_a, qr_a, ql_a, _ = generate_activity_episode(
                        all_raw, all_labels, all_subs, train_subs_tensor)
                    act_opt.zero_grad(set_to_none=True)
                    with amp_autocast():
                        s_emb_a, s_cons_a = activity_model(sr_a, return_consistency=True)
                        q_emb_a, q_cons_a = activity_model(qr_a, return_consistency=True)
                    logits = MetaOptNetClassifier.classify(s_emb_a, sl_a, q_emb_a,
                                                           CONFIG['ridge_penalty'])
                    loss_act = F.cross_entropy(logits, ql_a, label_smoothing=0.1)
                    loss_act = loss_act + CONFIG['consistency_weight'] * ((s_cons_a + q_cons_a) / 2.0)
                    act_scaler.scale(loss_act).backward()
                    act_scaler.step(act_opt)
                    act_scaler.update()
                except ValueError:
                    skipped_fold_tasks["act"] += 1

                # ---- gait episode
                try:
                    sr_g, sl_g, qr_g, ql_g, _ = generate_gait_episode(
                        all_raw, all_labels, all_subs, train_subs_tensor,
                        dyn_classes=dyn_classes_tensor)
                    gait_meta_step(gait_model, gait_opt, sr_g, sl_g, qr_g, ql_g, cur_margin)
                except ValueError:
                    skipped_fold_tasks["gait"] += 1

            if is_swa:
                swa_act.update_parameters(activity_model)
                swa_gait.update_parameters(gait_model)
                swa_sch_act.step()
                swa_sch_gait.step()

            act_val, gait_val = run_validation_pass(
                activity_model, gait_model, adapter, all_raw, all_labels, all_subs,
                val_subs_tensor, dyn_classes_tensor)

            finite = [v for v in (act_val, gait_val) if not np.isnan(v)]
            val_score = float(np.mean(finite)) if finite else -float('inf')

            if val_score > best_val_score:
                best_val_score = val_score
                best_state = {"activity": copy.deepcopy(activity_model.state_dict()),
                              "gait": copy.deepcopy(gait_model.state_dict())}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (epochs_without_improvement >= CONFIG['early_stop_patience']
                    and epoch >= (CONFIG['meta_epochs'] * 0.5)):
                break

        # ---------------- SWA vs best-checkpoint selection ----------------
        swa_has_avg = swa_act.n_averaged.item() > 0 and swa_gait.n_averaged.item() > 0

        best_act_val, best_gait_val = float('nan'), float('nan')
        if best_state is not None:
            activity_model.load_state_dict(best_state["activity"])
            gait_model.load_state_dict(best_state["gait"])
            best_act_val, best_gait_val = run_validation_pass(
                activity_model, gait_model, adapter, all_raw, all_labels, all_subs,
                val_subs_tensor, dyn_classes_tensor)

        swa_act_val, swa_gait_val = float('nan'), float('nan')
        if swa_has_avg:
            swa_act_val, swa_gait_val = run_validation_pass(
                swa_act.module, swa_gait.module, adapter, all_raw, all_labels, all_subs,
                val_subs_tensor, dyn_classes_tensor)

        best_score = np.nanmean([best_act_val, best_gait_val])
        swa_score = np.nanmean([swa_act_val, swa_gait_val])

        if swa_has_avg and (swa_score > best_score):
            eval_act_model, eval_gait_model = swa_act.module, swa_gait.module
            print(f"Fold {fold_idx}: using SWA model (val {swa_score:.4f} > {best_score:.4f})")
        else:
            if best_state is not None:
                activity_model.load_state_dict(best_state["activity"])
                gait_model.load_state_dict(best_state["gait"])
            eval_act_model, eval_gait_model = activity_model, gait_model
            print(f"Fold {fold_idx}: using best checkpoint (val {best_score:.4f})")

        # ---------------- final evaluation on the held-out subject ----------------
        act_accs, act_f1s, act_precs, act_recs = [], [], [], []
        gait_accs, gait_f1s, gait_precs, gait_recs = [], [], [], []
        test_subject_tensor = torch.tensor([test_subject], device=device)

        for _ in range(CONFIG['eval_episodes']):
            try:
                sr, sl, qr, ql, _ = generate_activity_episode(
                    all_raw, all_labels, all_subs, test_subject_tensor)
                acc, f1, prec, rec = evaluate_activity_task(eval_act_model, sr, sl, qr, ql)
                act_accs.append(acc); act_f1s.append(f1)
                act_precs.append(prec); act_recs.append(rec)
            except ValueError:
                skipped_fold_tasks["act"] += 1

            try:
                auth_pool = torch.tensor(
                    [test_subject] + list(np.random.choice(train_subjects,
                                                           CONFIG['n_way_gait'] - 1, replace=False)),
                    device=device)
                sr, sl, qr, ql, _ = generate_gait_episode(
                    all_raw, all_labels, all_subs, auth_pool,
                    required_subject=test_subject, dyn_classes=dyn_classes_tensor)
                acc, f1, prec, rec = evaluate_gait_episode(eval_gait_model, adapter,
                                                           sr, sl, qr, ql)
                gait_accs.append(acc); gait_f1s.append(f1)
                gait_precs.append(prec); gait_recs.append(rec)
            except ValueError:
                skipped_fold_tasks["gait"] += 1

        if act_accs:
            results["act_acc"].append(np.mean(act_accs))
            results["act_f1"].append(np.mean(act_f1s))
            results["act_prec"].append(np.mean(act_precs))
            results["act_rec"].append(np.mean(act_recs))
        if gait_accs:
            results["gait_acc"].append(np.mean(gait_accs))
            results["gait_f1"].append(np.mean(gait_f1s))
            results["gait_prec"].append(np.mean(gait_precs))
            results["gait_rec"].append(np.mean(gait_recs))

        if not act_accs or not gait_accs:
            print(f"  WARNING fold {fold_idx}: activity episodes={len(act_accs)}, "
                  f"gait episodes={len(gait_accs)} - check the episode sampler before "
                  f"trusting this fold.")
        print(f"Fold {fold_idx} (subject {test_subject}): "
              f"act {np.mean(act_accs) if act_accs else float('nan'):.4f} | "
              f"gait {np.mean(gait_accs) if gait_accs else float('nan'):.4f} | "
              f"{(time.time() - fold_start) / 60:.1f} min{cuda_mem_note()}")

        # [GPU] release everything this fold allocated before the next one starts
        del activity_model, gait_model, adapter, act_opt, gait_opt
        del swa_act, swa_gait, swa_sch_act, swa_sch_gait, best_state
        del act_scaler
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    # ---------------- final report ----------------
    print(f"\n{'=' * 60}")
    print(f" FINAL RESULTS: {CONFIG['dataset']} (LOSO with 95% CI)")
    print(f"{'=' * 60}")
    print(f" Folds contributing to activity results: {len(results['act_acc'])}/{len(fold_subjects)}")
    print(f" Folds contributing to gait results:     {len(results['gait_acc'])}/{len(fold_subjects)}")
    print(f" Skipped episode attempts -> activity: {skipped_fold_tasks['act']}, "
          f"gait: {skipped_fold_tasks['gait']}")

    for task, label in (("act", "Activity Recognition"), ("gait", "Gait Recognition")):
        acc_m, acc_ci = compute_95_ci(results[f'{task}_acc'])
        f1_m, f1_ci = compute_95_ci(results[f'{task}_f1'])
        p_m, p_ci = compute_95_ci(results[f'{task}_prec'])
        r_m, r_ci = compute_95_ci(results[f'{task}_rec'])
        print(f"\n{label}:")
        print(f"  Accuracy:  {acc_m * 100:.2f}% +/- {acc_ci * 100:.2f}%")
        print(f"  Precision: {p_m:.4f} +/- {p_ci:.4f}")
        print(f"  Recall:    {r_m:.4f} +/- {r_ci:.4f}")
        print(f"  F1 Score:  {f1_m:.4f} +/- {f1_ci:.4f}")

    # [GPU] per-fold values saved so significance testing does not need a re-run
    out = pd.DataFrame({k: pd.Series(v) for k, v in results.items()})
    out.insert(0, "subject", pd.Series(fold_subjects[:len(out)]))
    out_path = f"mldsta_paper_{CONFIG['dataset'].lower()}_{CONFIG['variant']}_perfold.csv"
    out.to_csv(out_path, index=False)
    print(f"\nPer-fold metrics written to {out_path}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
