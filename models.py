"""Baseline encoders for the ML-DSTA comparison.

All three map [B, C, T] -> [B, D] so every method is scored through the identical episodic
protocol. WISNet and Hybrid DL follow the block structure described in their papers rather
than a generic stand-in; deviations forced by the 1D IMU setting are marked NOTE and should
be reported in the text.

  BiLSTMAuth  Alotaibi & Alotaibi, Sensors 25(9):2817, 2025 [8]
              ViT-style patch embedding, multi-head self-attention, bidirectional LSTM.

  WISNet      Sharen et al., Expert Syst. Appl. 258:124999, 2024 [10]
              CNPM block (Conv k=5 - BN - MaxPool - ReLU with a 1x7-pooled convolutional
                 skip, Eqs. 6-8)
              -> IDBN_1: Basic block (kernels 3/5/7, convolutional skip) summed with an
                 Identity block sharing the stack but using an additive identity skip
                 (Eqs. 9-11)
              -> CASb: channel attention from GAP+GMP through a shared MLP, spatial
                 attention from channel-wise avg/max through a size-7 convolution
                 (Eqs. 12-13)
              -> residual sum with the CNPM output (Eq. 4)
              -> IDBN_2 with 64/128/256 filters -> global average pooling -> FC.
              Paper settings: Adam, lr 1e-3, weight decay 1e-4, dropout 0.3, 30 epochs,
              batch 1024.

  AMCCNN      Shi, Fang, Yang & Huang, IEEE Access 10:76596-76606, 2022 [12]
              Augmented multi-channel CNN: sliding-window feature windows are augmented by
              data transformation and data addition, horizontally connected into
              reconstructed samples (augment.amc_reconstruct), then passed through parallel
              convolution channels with different kernel sizes to extract multi-scale
              features, which are fused and pooled. The design is deliberately lightweight.

  SMODNN      Kolkar & Geetha, Multimedia Tools Appl. 82(30):47253-47270, 2023 [14]
              Recurrent network whose hidden layer is trained by Spider Monkey Optimization
              (smo.py) rather than gradient descent alone; the fitness function is evaluated
              at that hidden layer, as described in the paper.

  HybridDL    Subna & Kamalraj, Indian J. Sci. Technol. 18(23):1849-1861, 2025 [9]
              YOLOv8-style CSP backbone (stem, C2f stages, SPPF) feeding a ViT encoder,
              with PSO-tuned batch size / learning rate / dropout (pso.py) and GAN-based
              synthetic augmentation (augment.py).
              NOTE: the published pipeline runs YOLOv8 over image and video frames. A raw
              IMU stream has no frames, so the detector backbone is transposed to 1D and
              applied to the sensor window; the ViT classifier, PSO tuning and GAN
              augmentation carry over directly. Report this adaptation.

Tier-1 baselines from the Related Work section. CNNLSTM and MCCNNGRU were checked against
the full papers; ContrastiveCNN and Conv4 follow the published descriptions only, and every
setting those do not fix is marked NOTE.

  CNNLSTM     Mekruksavanich & Jitpattanakul, Electronics 10(3):308, 2021 [30]
              The one surveyed work doing activity and user identification in one pipeline.
              Of its four models (CNN, LSTM, CNN-LSTM, ConvLSTM), CNN-LSTM is the best user
              classifier on UCI HAR (Table 10, 92.44% on dynamic activities). Table 3 / Fig. 6:
              Conv(64, k=3, stride 1)-ReLU x 2 (valid padding, 128 -> 126 -> 124),
              Dropout 0.5, MaxPool 2 (-> 62), LSTM(100), Dropout 0.5, Dense(100);
              Adam, batch 64, 50 epochs.
              NOTE: Fig. 6 shows a Flatten between pooling and the LSTM; the 62-step pooled
              feature map is fed to the LSTM as the sequence instead. The paper's hierarchical
              ensemble (activity classifier routing to per-activity closed-set user
              classifiers, Fig. 8) is not reproduced: the shared protocol identifies an unseen
              enrolled user from one embedding per window. Its median + Butterworth filtering
              and min-max scaling are replaced by the shared per-fold standardisation.

  MCCNNGRU    Lu, Zhang, Cao, Deng & Yang, IEEE Access 10:66797-66810, 2022 [11]
              Fig. 5 / Section III-D: three channels with kernels 3, 5, 7, each
              Conv(64, same)-ReLU-BN-Conv(128, same)-ReLU-MaxPool(2); channel concatenation;
              GRU(128) -> GRU(64); global average pooling; BN; softmax classifier.
              Adam, lr 1e-3, batch 96, 100 epochs.
              NOTE: the paper's softmax layer is replaced by FC -> D (the embedding the shared
              protocol scores) plus the linear head of Classifier.

  ContrastiveCNN  Jahangir et al., Signal Image Video Process. 20(7):387, 2026 [20]
              Contrastive pre-training of the encoder, then supervised fine-tuning
              (run_baselines.pretrain_contrastive). TimeGAN augmentation is approximated
              by the conditional GAN in augment.py when --gan-epochs > 0.
              NOTE: the 3-block Conv(k=8; 32/64/128) encoder, SimCLR NT-Xent objective and
              temperature are assumptions, as is replacing TimeGAN.

  MADACNN     Vettoruzzo, Bouguelia & Rognvaldsson, Neural Comput. Appl. 37:19461, 2025 [7]
              The paper's CNN variant (Section 4.3): 3 x [Conv(64, k=3)-BN-ReLU-MaxPool(2)]
              -> flatten -> 3 x FC(100)-ReLU, used by the MAML learner in mada.py, which
              also holds the augmentation bank and the paper-level details.

Supervised encoders added for evaluation_protocol.md.

  DeepConvLSTM  Ordonez & Roggen, Sensors 16(1):115, 2016
              4 x Conv(64)-ReLU -> 2 x LSTM(128) with dropout 0.5 -> last time step -> FC.
              Layer counts, widths and dropout confirmed through Bock et al., Front. Comput.
              Sci. 2022.
              NOTE: kernel 5 and batch 100 are from memory of the paper, not checked against
              it. The paper's RMSProp is replaced by the shared Adam.

  IDNet       Gadaleta & Rossi, Pattern Recognit. 74:25-37, 2018 (arXiv 1606.03238)
              Conv(20, 1x10, linear) per row -> Conv(40, 4x10, tanh) across rows -> MaxPool
              -> FC(40, tanh), whose output is the feature vector.
              NOTE: walking-cycle extraction, the resampling to 200 samples and PCA are not
              reproduced: the shared protocol scores windows. idnet scores them through the ridge
              head; idnet_full (strict_eval.py) through the paper's one-class SVMs. The paper's eight rows are replaced by each dataset's channels, its
              SGD by the shared Adam, and its unstated pool size is taken as 1x2.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

D_DEFAULT = 128


# =============================================================== Bi-LSTM (Alotaibi) [8]
class BiLSTMAuth(nn.Module):
    """Patch embedding -> multi-head attention -> BiLSTM -> pooled embedding."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, patch: int = 8,
                 heads: int = 4, lstm_hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.patch = nn.Conv1d(in_ch, d, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.lstm = nn.LSTM(d, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * lstm_hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.patch(x).transpose(1, 2)
        h = h + self.pos[:, : h.size(1)]
        a = self.norm1(h)
        h = h + self.drop(self.attn(a, a, a, need_weights=False)[0])
        h, _ = self.lstm(self.norm2(h))
        return self.proj(h.mean(dim=1))


# ====================================================================== WISNet [10]
class CNPM(nn.Module):
    """Convolved-Normalized-Pooled block: Conv(k=5)-BN-MaxPool-ReLU plus a pooled skip."""

    def __init__(self, in_ch, out_ch=64, pool=2):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, 5, padding=2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.pool = nn.MaxPool1d(pool)
        self.skip_pool = nn.MaxPool1d(7, stride=1, padding=3)      # 1x7 max pooling
        self.skip_conv = nn.Conv1d(in_ch, out_ch, 1)
        self.skip_bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        main = self.pool(self.bn(self.conv(x)))
        skip = self.pool(self.skip_bn(self.skip_conv(self.skip_pool(x))))
        return F.relu(main + skip)


class _ConvStack(nn.Module):
    """Conv-BN-ReLU with kernels 3, 5, 7 — the widening receptive field of the IDBN stack."""

    def __init__(self, ch, kernels=(3, 5, 7)):
        super().__init__()
        layers = []
        for k in kernels:
            layers += [nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.ReLU()]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class IDBN(nn.Module):
    """Identity and Basic block: O_IDBN = O_BasicBlock + O_IdentityBlock (Eqs. 9-11)."""

    def __init__(self, in_ch, out_ch, kernels=(3, 5, 7)):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1),
                                   nn.BatchNorm1d(out_ch), nn.ReLU())
        self.basic = _ConvStack(out_ch, kernels)
        self.basic_skip = nn.Sequential(nn.Conv1d(out_ch, out_ch, 7, padding=3),
                                        nn.BatchNorm1d(out_ch))
        self.identity = _ConvStack(out_ch, kernels)

    def forward(self, x):
        h = self.entry(x)
        o_bb = F.relu(self.basic(h) + self.basic_skip(h))     # convolutional skip
        o_id = F.relu(self.identity(h) + h)                   # additive identity skip
        return o_bb + o_id


class CASb(nn.Module):
    """Channel and Spatial attention block (Eqs. 12-13)."""

    def __init__(self, ch, reduction=8, spatial_kernel=7):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(ch, hid), nn.ReLU(), nn.Linear(hid, ch))
        self.spatial = nn.Conv1d(2, 1, spatial_kernel, padding=spatial_kernel // 2)

    def forward(self, x):
        gap = self.mlp(x.mean(dim=2))
        gmp = self.mlp(x.amax(dim=2))
        x = x * torch.sigmoid(gap + gmp).unsqueeze(-1)                 # channel attention
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(s))                      # spatial attention


class WISNet(nn.Module):
    """CNPM -> IDBN_1 -> CASb -> residual -> IDBN_2 (64/128/256) -> GAP -> FC."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.3,
                 base: int = 64, idbn2_channels=(64, 128, 256), kernels=(3, 5, 7)):
        """base / idbn2_channels / kernels expose the two readings of the paper.

        The text gives both '49,666' and 'approximately 700,000' parameters, so the exact
        width is ambiguous. Defaults follow the stated 64/128/256 filters with the 3/5/7
        kernel stack (~3.4M parameters); WISNET_COMPACT below reproduces a ~0.7M-parameter
        model matching the second figure. Report whichever you use.
        """
        super().__init__()
        self.cnpm = CNPM(in_ch, base)
        self.idbn1 = IDBN(base, base, kernels)
        self.casb = CASb(base)
        stages, cin = [], base
        for cout in idbn2_channels:
            stages += [IDBN(cin, cout, kernels), nn.MaxPool1d(2)]
            cin = cout
        self.idbn2 = nn.Sequential(*stages)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, d)

    def forward(self, x):
        o_cnpm = self.cnpm(x)
        o_att = self.casb(self.idbn1(o_cnpm))
        o_clidb = o_cnpm + o_att                       # Eq. 4: attention-enhanced residual
        h = self.idbn2(o_clidb).mean(dim=2)            # global average pooling
        return self.fc(self.drop(h))


# ==================================================================== Hybrid DL [9]
class _ConvSiLU(nn.Module):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _Bottleneck(nn.Module):
    def __init__(self, ch, shortcut=True):
        super().__init__()
        self.cv1 = _ConvSiLU(ch, ch, 3)
        self.cv2 = _ConvSiLU(ch, ch, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class _C2f(nn.Module):
    """YOLOv8 C2f: split, run n bottlenecks, concatenate every intermediate output."""

    def __init__(self, cin, cout, n=1):
        super().__init__()
        self.c = cout // 2
        self.cv1 = _ConvSiLU(cin, 2 * self.c, 1)
        self.m = nn.ModuleList(_Bottleneck(self.c) for _ in range(n))
        self.cv2 = _ConvSiLU((2 + n) * self.c, cout, 1)

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        outs = [a, b]
        for blk in self.m:
            outs.append(blk(outs[-1]))
        return self.cv2(torch.cat(outs, dim=1))


class _SPPF(nn.Module):
    """Spatial pyramid pooling - fast, as in the YOLOv8 neck."""

    def __init__(self, ch, k=5):
        super().__init__()
        self.cv1 = _ConvSiLU(ch, ch // 2, 1)
        self.pool = nn.MaxPool1d(k, stride=1, padding=k // 2)
        self.cv2 = _ConvSiLU(2 * ch, ch, 1)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class Yolo1DBackbone(nn.Module):
    """YOLOv8-style CSP backbone transposed to one dimension."""

    def __init__(self, in_ch, width=(32, 64, 128), depth=(1, 2, 2)):
        super().__init__()
        c1, c2, c3 = width
        self.stem = _ConvSiLU(in_ch, c1, 3, s=2)
        self.stage1 = nn.Sequential(_ConvSiLU(c1, c2, 3, s=2), _C2f(c2, c2, depth[0]))
        self.stage2 = nn.Sequential(_ConvSiLU(c2, c3, 3, s=2), _C2f(c3, c3, depth[1]))
        self.stage3 = nn.Sequential(_C2f(c3, c3, depth[2]), _SPPF(c3))
        self.out_channels = c3

    def forward(self, x):
        return self.stage3(self.stage2(self.stage1(self.stem(x))))


class HybridDL(nn.Module):
    """YOLOv8-style backbone -> ViT encoder -> CLS embedding.

    dropout here, and the learning rate and batch size in run_baselines.py, are the three
    hyper-parameters the published model tunes with particle swarm optimisation.
    """

    def __init__(self, in_ch: int, d: int = D_DEFAULT, heads: int = 4, layers: int = 4,
                 dropout: float = 0.1, mlp_ratio: int = 2):
        super().__init__()
        self.backbone = Yolo1DBackbone(in_ch)
        self.proj = nn.Conv1d(self.backbone.out_channels, d, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=mlp_ratio * d,
                                         dropout=dropout, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.vit = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        tok = self.proj(self.backbone(x)).transpose(1, 2)          # [B, N, d]
        tok = torch.cat([self.cls.expand(tok.size(0), -1, -1), tok], dim=1)
        tok = tok + self.pos[:, : tok.size(1)]
        return self.norm(self.vit(tok)[:, 0])


# ================================================================= AMC-CNN (Shi) [12]
class _ConvChannel(nn.Module):
    """One convolution channel of the multi-channel bank, at a single kernel size."""

    def __init__(self, in_ch, k, width=(32, 64)):
        super().__init__()
        c1, c2 = width
        self.body = nn.Sequential(
            nn.Conv1d(in_ch, c1, k, padding=k // 2), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, k, padding=k // 2), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.MaxPool1d(2),
        )

    def forward(self, x):
        return self.body(x).mean(dim=2)          # global average pooling per channel


class AMCCNN(nn.Module):
    """Lightweight multi-channel CNN with parallel multi-scale kernels (Shi et al.).

    Kernel sizes differ per channel so the channels see different temporal scales; their
    pooled outputs are concatenated and fused. Data augmentation lives in augment.py and is
    applied to the training pool, per the paper's transformation / addition scheme.
    """

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.1,
                 kernels=(3, 5, 7, 11), width=(32, 64)):
        super().__init__()
        self.channels = nn.ModuleList(_ConvChannel(in_ch, k, width) for k in kernels)
        self.drop = nn.Dropout(dropout)
        self.fuse = nn.Sequential(nn.Linear(len(kernels) * width[1], d), nn.ReLU(),
                                  nn.Linear(d, d))

    def forward(self, x):
        feats = torch.cat([ch(x) for ch in self.channels], dim=1)
        return self.fuse(self.drop(feats))


# ============================================================ SMO-DNN (Kolkar) [14]
class SMODNN(nn.Module):
    """Recurrent network with an explicitly exposed hidden layer for SMO training.

    `hidden_layer` is the linear layer whose weights Spider Monkey Optimization searches;
    run_baselines.py trains the network by backpropagation first, then refines that layer
    with smo.smo_optimize using validation loss as the fitness function.
    """

    def __init__(self, in_ch: int, d: int = D_DEFAULT, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.2, cell: str = "lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(in_ch, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.hidden_layer = nn.Linear(hidden, d)      # <- optimised by SMO
        self.act = nn.Tanh()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h, _ = self.rnn(x.transpose(1, 2))            # [B, T, hidden]
        return self.act(self.hidden_layer(self.drop(h[:, -1])))


# =============================================================== CNN-LSTM (Mekruksavanich) [30]
class CNNLSTM(nn.Module):
    """Conv(64,k3)-ReLU x2 -> Dropout -> MaxPool(2) -> LSTM(100) -> Dropout -> Dense(100) -> FC."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.5,
                 filters: int = 64, kernel: int = 3, lstm_hidden: int = 100, dense: int = 100):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_ch, filters, kernel), nn.ReLU(),     # valid
                                  nn.Conv1d(filters, filters, kernel), nn.ReLU(),
                                  nn.Dropout(dropout), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(filters, lstm_hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.dense = nn.Sequential(nn.Linear(lstm_hidden, dense), nn.ReLU())
        self.fc = nn.Linear(dense, d)

    def forward(self, x):
        h, _ = self.lstm(self.conv(x).transpose(1, 2))    # [B, 62, hidden]
        return self.fc(self.dense(self.drop(h[:, -1])))


# ============================================================ multichannel CNN-GRU (Lu) [11]
class MCCNNGRU(nn.Module):
    """3 conv channels (k = 3/5/7) -> concat -> GRU(128) -> GRU(64) -> GAP -> BN -> FC."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.0,
                 kernels=(3, 5, 7), filters=(64, 128), gru_units=(128, 64)):
        super().__init__()
        f1, f2 = filters
        self.channels = nn.ModuleList(
            nn.Sequential(nn.Conv1d(in_ch, f1, k, padding=k // 2), nn.ReLU(),
                          nn.BatchNorm1d(f1),
                          nn.Conv1d(f1, f2, k, padding=k // 2), nn.ReLU(),
                          nn.MaxPool1d(2))
            for k in kernels)
        self.gru1 = nn.GRU(len(kernels) * f2, gru_units[0], batch_first=True)
        self.gru2 = nn.GRU(gru_units[0], gru_units[1], batch_first=True)
        self.bn = nn.BatchNorm1d(gru_units[1])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_units[1], d)

    def forward(self, x):
        h = torch.cat([ch(x) for ch in self.channels], dim=1)     # fused multi-scale maps
        h, _ = self.gru1(h.transpose(1, 2))                        # [B, T/2, 128]
        h, _ = self.gru2(h)                                        # [B, T/2, 64]
        return self.fc(self.drop(self.bn(h.mean(dim=1))))          # GAP -> BN

    def trunk(self, x):
        """The 64-d GAP -> BN vector that forward() projects to the embedding."""
        h = torch.cat([ch(x) for ch in self.channels], dim=1)
        h, _ = self.gru1(h.transpose(1, 2))
        h, _ = self.gru2(h)
        return self.bn(h.mean(dim=1))


# ================================================ new method study, candidates C2 and C3
# evaluation_protocol.md, "New method study, development stage": supervised MC-CNN-GRU training with a consistency
# loss added through aux_loss(), which run_baselines.train_supervised adds to the cross-entropy when present.
def consistency_loss(a, b, l_sim=25.0, l_var=25.0, l_cov=1.0):
    """ML-DSTA's VICReg-style consistency loss (mldsta_paper.DSTIM.compute_vicreg_loss) between two batches of
    vectors of the same width: invariance (MSE), variance (hinge at std 1, per stream) and covariance (off-diagonal
    squares, per stream), in fp32."""
    a, b = a.float(), b.float()
    n, d = a.shape
    sim = F.mse_loss(a, b)
    if n < 2:
        return l_sim * sim
    var = sum(torch.mean(F.relu(1.0 - torch.sqrt(v.var(dim=0) + 1e-4))) for v in (a, b))
    cov = 0.0
    for v in (a, b):
        c = v - v.mean(dim=0)
        m = (c.T @ c) / (n - 1)
        cov = cov + (m.pow(2).sum() - m.diagonal().pow(2).sum()) / d
    return l_sim * sim + l_var * var + l_cov * cov


class MCCNNGRUFFT(nn.Module):
    """C2: the MC-CNN-GRU trunk (64-d) and a Fourier stream (rFFT magnitude and phase of each channel, Linear to
    64, LayerNorm, GELU), concatenated and projected to the embedding; aux_loss is rho * L_cons between the two
    64-d stream vectors of the last training batch."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.0, seq_len: int = 128, rho: float = 0.05):
        super().__init__()
        self.temporal = MCCNNGRU(in_ch, d, dropout=dropout)
        self.spectral = nn.Sequential(nn.Linear(2 * in_ch * (seq_len // 2 + 1), 64), nn.LayerNorm(64), nn.GELU())
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, d)
        self.rho = rho
        self._streams = None

    def forward(self, x):
        zt = self.temporal.trunk(x)
        spec = torch.fft.rfft(x.float(), dim=-1)
        zf = self.spectral(torch.cat([spec.abs().flatten(1), torch.angle(spec).flatten(1)], dim=1))
        self._streams = (zt, zf) if self.training else None
        return self.fc(self.drop(torch.cat([zt, zf], dim=1)))

    def aux_loss(self, x):
        return self.rho * consistency_loss(*self._streams) if self._streams is not None else 0.0


class MCCNNGRUVC(MCCNNGRU):
    """C3: MC-CNN-GRU; aux_loss is rho * L_cons between the 64-d trunk vectors of two augmented views of the batch
    (amplitude U(0.8, 1.2) per window, Gaussian noise 0.05), as in ML-DSTA's SupCon views."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.0, rho: float = 0.05, **kw):
        super().__init__(in_ch, d, dropout=dropout, **kw)
        self.rho = rho

    @staticmethod
    def view(x):
        return x * torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.8, 1.2) + 0.05 * torch.randn_like(x)

    def aux_loss(self, x):
        return self.rho * consistency_loss(self.trunk(self.view(x)), self.trunk(self.view(x)))


# ==================================================== contrastive encoder (Jahangir) [20]
class ContrastiveCNN(nn.Module):
    """3 x (Conv(k=8)-BN-ReLU-MaxPool) with 32/64/128 filters -> GAP -> FC."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.35,
                 widths=(32, 64, 128), kernel: int = 8):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv1d(c, w, kernel, padding=kernel // 2, bias=False),
                       nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2)]
            c = w
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, d)

    def forward(self, x):
        return self.fc(self.drop(self.body(x).mean(dim=2)))


# ============================================================== MADA backbone (Vettoruzzo) [7]
class MADACNN(nn.Module):
    """3 x (Conv(64,k3)-BN-ReLU-MaxPool2) -> flatten -> 3 x FC(d)-ReLU, d = 100 in [7]."""

    def __init__(self, in_ch: int, d: int = 100, dropout: float = 0.0,
                 filters: int = 64, seq_len: int = 128):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(3):
            layers += [nn.Conv1d(c, filters, 3, padding=1), nn.BatchNorm1d(filters),
                       nn.ReLU(), nn.MaxPool1d(2)]
            c = filters
        self.body = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(filters * (seq_len // 8), d), nn.ReLU(),
                                nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())

    def forward(self, x):
        return self.fc(self.body(x))


# ================================================================== DeepConvLSTM (Ordonez)
class DeepConvLSTM(nn.Module):
    """4 x Conv(64,k5)-ReLU -> LSTM(128) x 2 -> last step -> FC."""

    def __init__(self, in_ch: int, d: int = D_DEFAULT, dropout: float = 0.5,
                 filters: int = 64, kernel: int = 5, lstm_hidden: int = 128):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(4):
            layers += [nn.Conv1d(c, filters, kernel), nn.ReLU()]        # valid
            c = filters
        self.conv = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(filters, lstm_hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(lstm_hidden, d)

    def forward(self, x):
        h, _ = self.lstm(self.drop(self.conv(x).transpose(1, 2)))
        return self.fc(self.drop(h[:, -1]))


# ================================================================= IDNet (Gadaleta & Rossi)
class IDNet(nn.Module):
    """Conv(20,1x10) -> Conv(40,4x10)-tanh -> MaxPool(1x2) -> FC(d)-tanh, d = 40 in the paper."""

    def __init__(self, in_ch: int, d: int = 40, dropout: float = 0.0, seq_len: int = 128):
        super().__init__()
        self.cl1 = nn.Conv2d(1, 20, (1, 10))                            # linear activation
        self.cl2 = nn.Conv2d(20, 40, (4, 10))
        self.pool = nn.MaxPool2d((1, 2))
        self.drop = nn.Dropout(dropout)
        self.fl1 = nn.Linear(40 * (in_ch - 3) * ((seq_len - 18) // 2), d)

    def forward(self, x):
        h = self.pool(torch.tanh(self.cl2(self.cl1(x.unsqueeze(1)))))
        return torch.tanh(self.fl1(self.drop(h.flatten(1))))


# ============================================================================ registry
ENCODERS = {"blstm": BiLSTMAuth, "hdl": HybridDL, "wisnet": WISNet,
            "amccnn": AMCCNN, "smodnn": SMODNN,
            "cnnlstm": CNNLSTM, "mccnngru": MCCNNGRU,
            "contrastive": ContrastiveCNN, "mada": MADACNN,
            "deepconvlstm": DeepConvLSTM, "idnet": IDNet,
            "mccnngru_fft": MCCNNGRUFFT, "mccnngru_vc": MCCNNGRUVC}
PRETTY = {"mccnngru_fft": "C2 (MC-CNN-GRU + Fourier stream + consistency)", "mccnngru_vc": "C3 (MC-CNN-GRU + view consistency)",
          "blstm": "BLSTM [8]", "hdl": "HDL [9]", "wisnet": "WISNet [10]",
          "amccnn": "AMC-CNN [12]", "smodnn": "SMO-DNN [14]",
          "cnnlstm": "CNN-LSTM [30]", "mccnngru": "MC-CNN-GRU [11]",
          "contrastive": "CL-GAN [20]", "mada": "MADA [7]",
          "deepconvlstm": "DeepConvLSTM", "idnet": "IDNet"}
TIER1 = "cnnlstm,mccnngru,contrastive,mada"

# ~0.7M-parameter WISNet variant, matching the second parameter count given in the paper.
WISNET_COMPACT = {"base": 32, "idbn2_channels": (32, 64, 128), "kernels": (3, 5)}

# Optimiser settings taken from each paper where they are stated.
TRAIN_DEFAULTS = {
    "blstm": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256, "dropout": 0.1},
    "hdl": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256, "dropout": 0.1},
    "wisnet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 1024, "dropout": 0.3},
    "amccnn": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "dropout": 0.1},
    "smodnn": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "dropout": 0.2},
    # cnnlstm (Table 3 of [30]) and mccnngru (Section IV-D of [11]) batch sizes and dropout
    # are the papers' values; weight decay is the shared default. contrastive / mada are
    # shared defaults, not values confirmed from their papers.
    "cnnlstm": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.5},
    "mccnngru": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 96, "dropout": 0.0},
    "contrastive": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256, "dropout": 0.35},
    "mada": {"lr": 1e-3, "weight_decay": 0.0, "batch_size": 0, "dropout": 0.0},
    "deepconvlstm": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 100, "dropout": 0.5},
    "idnet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256, "dropout": 0.0},
    # new method study: MC-CNN-GRU's settings
    "mccnngru_fft": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 96, "dropout": 0.0},
    "mccnngru_vc": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 96, "dropout": 0.0},
}

# Embedding widths fixed by the paper rather than the shared --dim.
FIXED_DIM = {"mada": 100, "idnet": 40}


class Classifier(nn.Module):
    """Encoder + linear head, used for the supervised training phase only."""

    def __init__(self, encoder: nn.Module, d: int, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), z


def build(name: str, in_ch: int, n_classes: int, d: int = D_DEFAULT, **kw) -> Classifier:
    dropout = kw.pop("dropout", None)
    if dropout is None:
        dropout = TRAIN_DEFAULTS[name]["dropout"]
    d = FIXED_DIM.get(name, d)
    return Classifier(ENCODERS[name](in_ch, d, dropout=dropout, **kw), d, n_classes)


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
