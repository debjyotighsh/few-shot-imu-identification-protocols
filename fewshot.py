"""Few-shot baselines on one shared backbone (models.MADACNN), so differences come from the method.

  ProtoNet          Snell et al., 2017: squared Euclidean distance to class means.
  MatchingNet       Vinyals et al., 2016: cosine attention over the support set.
  MatchingNetFCE    the same with the paper's full-context embeddings: a bidirectional LSTM over the support
                    embeddings and an attention LSTM over the query, read against the support.
  MAML              Finn et al., 2017: second-order, built on mada.MADA with the augmentation bank
                    reduced to identity and its weight frozen at 1, so nothing is learned but theta.

All three expose the interface run_baselines.train_mada expects: meta_step, predict, state, load.

NOTE, settings the source papers leave open or that are changed here:
  * MatchingNet omits full-context embeddings (LSTM over the support set); MatchingNetFCE has them, with
    5 attention steps, which the paper leaves open, and the support taken in episode order;
  * MAML uses 5 inner steps at lr 0.01, the same inner loop as ML-DSTA, and batch norm keeps running
    on batch statistics during adaptation, as mada.MADA does.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import mada as MD
import models as M


class _Metric:
    """Episodic metric learner: subclasses turn support and query embeddings into logits."""

    def __init__(self, in_ch, dev, lr=1e-3, seq_len=128):
        self.dev, self.lr, self.net_in_ch, self.seq_len = dev, lr, in_ch, seq_len
        self.net = M.build("mada", in_ch, 2, seq_len=seq_len).encoder.to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _logits(self, zs, ys, zq):
        raise NotImplementedError

    def meta_step(self, xs, ys, xq, yq):
        self.net.train()
        self.opt.zero_grad()
        z = self.net(torch.cat([xs, xq]))
        loss = F.cross_entropy(self._logits(z[:len(xs)], ys, z[len(xs):]), yq)
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    @torch.no_grad()
    def predict(self, xs, ys, xq):
        self.net.eval()
        return self._logits(self.net(xs), ys, self.net(xq)).argmax(1)

    def state(self):
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def load(self, state):
        self.net.load_state_dict(state)


class ProtoNet(_Metric):
    def _logits(self, zs, ys, zq):
        protos = torch.stack([zs[ys == c].mean(0) for c in range(int(ys.max()) + 1)])
        return -torch.cdist(zq, protos).pow(2)


class MatchingNet(_Metric):
    def __init__(self, *a, temperature=10.0, **kw):
        super().__init__(*a, **kw)
        self.t = temperature

    def _logits(self, zs, ys, zq):
        att = F.softmax(self.t * F.normalize(zq, dim=1) @ F.normalize(zs, dim=1).T, dim=1)
        # log class probabilities, so cross_entropy reduces to the paper's negative log-likelihood
        return (att @ F.one_hot(ys).float()).clamp_min(1e-8).log()


class MatchingNetFCE(MatchingNet):
    """Matching Networks with full-context embeddings (Vinyals et al., 2016, Appendix A.1-A.2).

    g(x_i, S) = g'(x_i) + forward and backward bidirectional-LSTM states over the support set.
    f(x, S): K steps of an LSTM whose state is read against g(S) by attention, h_k = h^_k + f'(x).
    """

    def __init__(self, *a, steps=5, **kw):
        super().__init__(*a, **kw)
        self.net.eval()      # the size probe must not touch batch-norm statistics
        with torch.no_grad():
            d = self.net(torch.zeros(2, self.net_in_ch, self.seq_len, device=self.dev)).shape[1]
        self.net.train()
        self.g_lstm = torch.nn.LSTM(d, d, batch_first=True, bidirectional=True).to(self.dev)
        self.f_cell = torch.nn.LSTMCell(d, d).to(self.dev)
        self.steps = steps
        self.opt = torch.optim.Adam(list(self.net.parameters()) + list(self.g_lstm.parameters())
                                    + list(self.f_cell.parameters()), lr=self.lr)

    def _context(self, zs, zq):
        out, _ = self.g_lstm(zs.unsqueeze(0))
        d = zs.shape[1]
        g = zs + out[0, :, :d] + out[0, :, d:]
        h, c = torch.zeros_like(zq), torch.zeros_like(zq)
        r = torch.zeros_like(zq)
        for _ in range(self.steps):
            h_hat, c = self.f_cell(zq, (h + r, c))
            h = h_hat + zq
            r = F.softmax(h @ g.T, dim=1) @ g
        return g, h

    def _logits(self, zs, ys, zq):
        g, f = self._context(zs, zq)
        return super()._logits(g, ys, f)

    @torch.no_grad()
    def predict(self, xs, ys, xq):
        self.net.eval()
        self.g_lstm.eval()
        self.f_cell.eval()
        out = self._logits(self.net(xs), ys, self.net(xq)).argmax(1)
        self.g_lstm.train()
        self.f_cell.train()
        return out

    def state(self):
        return {"net": super().state(), "g": {k: v.detach().clone() for k, v in self.g_lstm.state_dict().items()},
                "f": {k: v.detach().clone() for k, v in self.f_cell.state_dict().items()}}

    def load(self, state):
        super().load(state["net"])
        self.g_lstm.load_state_dict(state["g"])
        self.f_cell.load_state_dict(state["f"])


class MAML(MD.MADA):
    def __init__(self, in_ch, n_way, dev, inner_lr=0.01, inner_steps=5, lr=1e-3, seq_len=128):
        super().__init__(in_ch, n_way, dev, [("identity", lambda x: x)], inner_lr=inner_lr,
                         inner_steps=inner_steps, lr=lr, aug_sample=1, seq_len=seq_len)
        with torch.no_grad():
            self.w.fill_(20.0)          # sigmoid(20) = 1 to machine precision
        self.w.requires_grad_(False)
