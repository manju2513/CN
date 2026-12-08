"""Sequence models on the raw window: input preparation, GRU / LSTM, TCN, Transformer, training loop.

Input per time step (after average-pooling to `sequence.downsample` x 10 ms): 5 cells x [L1, L3, SINR]
in the order [serving, target, remaining neighbours by L3 rank] plus a target-present flag. Context
(mechanism one-hot, mechanism parameters, speed, sin/cos heading) joins after the sequence encoder.
Normalisation statistics are fitted on the training split only and stored with the model.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from phase2.features import target_position

N_FEAT = 3


# ----------------------------------------------------------------------------- inputs
def reorder_cells(W: np.ndarray, C: np.ndarray, target: np.ndarray, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Cells -> [serving, target, other neighbours]; returns (N, T, n_cells, F) and the target-present flag."""
    N, T, K, F = W.shape
    pos = target_position(C, target)
    order = np.empty((N, n_cells), int)
    for i, p in enumerate(pos):
        others = [c for c in range(1, K) if c != p]
        order[i] = [0, p if p >= 0 else -1] + others[: n_cells - 2]
    present = (pos >= 0)
    out = np.take_along_axis(W, np.maximum(order, 0)[:, None, :, None], axis=2)
    out = out.astype(np.float32)
    out[~present, :, 1, :] = np.nan
    return out, present


def pool(x: np.ndarray, k: int) -> np.ndarray:
    """Average-pool the time axis in blocks of k, keeping the block that ends at the decision step."""
    if k <= 1:
        return x
    T = x.shape[1] - x.shape[1] % k
    x = x[:, -T:]
    return x.reshape(x.shape[0], T // k, k, *x.shape[2:]).mean(axis=2)


@dataclass
class Normalizer:
    """Per-feature (L1, L3, SINR) mean/std over cells and time; context mean/std. Fitted on train only."""
    seq_mean: np.ndarray
    seq_std: np.ndarray
    ctx_cols: list
    ctx_mean: np.ndarray
    ctx_std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, ctx: pd.DataFrame) -> "Normalizer":
        m = np.nanmean(X, axis=(0, 1, 2))
        sd = np.nanstd(X, axis=(0, 1, 2))
        cm, cs = ctx.mean().to_numpy(), ctx.std().to_numpy()
        cs = np.where(cs > 0, cs, 1.0)
        return cls(m.astype(np.float32), sd.astype(np.float32), list(ctx.columns), cm.astype(np.float32),
                   cs.astype(np.float32))

    def seq(self, X: np.ndarray, present: np.ndarray) -> np.ndarray:
        Z = (X - self.seq_mean) / self.seq_std
        Z = np.nan_to_num(Z, nan=0.0)
        N, T, Cc, F = Z.shape
        flag = np.broadcast_to(present[:, None, None].astype(np.float32), (N, T, 1))
        return np.concatenate([Z.reshape(N, T, Cc * F), flag], axis=2).astype(np.float32)

    def ctx(self, ctx: pd.DataFrame) -> np.ndarray:
        c = ctx.reindex(columns=self.ctx_cols, fill_value=0.0).to_numpy(np.float32)
        return ((c - self.ctx_mean) / self.ctx_std).astype(np.float32)

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


def context_frame(s: pd.DataFrame) -> pd.DataFrame:
    f = pd.get_dummies(s.mechanism, prefix="mech").astype(float)
    for c in [c for c in s.columns if c.startswith("p_")]:
        f[c] = s[c].fillna(0.0).to_numpy()
    f["speed_kmh"] = s.speed_kmh.to_numpy()
    f["heading_sin"] = np.sin(s.heading_rad.to_numpy())
    f["heading_cos"] = np.cos(s.heading_rad.to_numpy())
    f.index = s.index
    return f


# ----------------------------------------------------------------------------- models
class RNNEncoder(nn.Module):
    def __init__(self, d_in: int, hidden: int, layers: int, kind: str = "gru"):
        super().__init__()
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(d_in, hidden, num_layers=layers, batch_first=True)
        self.out_dim = hidden

    def forward(self, x):
        y, _ = self.rnn(x)
        return y[:, -1]                                     # state at the decision instant


class CausalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                                   # x (N, C, T)
        y = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0)))))
        return torch.relu(y + self.res(x))


class TCNEncoder(nn.Module):
    def __init__(self, d_in: int, channels: int, levels: int, kernel: int, dropout: float):
        super().__init__()
        blocks, c = [], d_in
        for i in range(levels):
            blocks.append(CausalBlock(c, channels, kernel, 2 ** i, dropout))
            c = channels
        self.net = nn.Sequential(*blocks)
        self.out_dim = channels

    def forward(self, x):
        return self.net(x.transpose(1, 2))[:, :, -1]


class TransformerEncoderModel(nn.Module):
    def __init__(self, d_in: int, d_model: int, heads: int, layers: int, ff: int, dropout: float, max_len: int = 512):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out_dim = 2 * d_model

    def forward(self, x):
        h = self.proj(x) + self.pos[:, -x.shape[1]:]
        h = self.enc(h)
        return torch.cat([h.mean(1), h[:, -1]], dim=1)      # mean over the window + decision step


class SeqClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, d_ctx: int, n_classes: int, ctx_hidden: int, head_hidden: int,
                 dropout: float):
        super().__init__()
        self.encoder = encoder
        self.ctx = nn.Sequential(nn.Linear(d_ctx, ctx_hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(encoder.out_dim + ctx_hidden, head_hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden, n_classes))

    def forward(self, x, c):
        return self.head(torch.cat([self.encoder(x), self.ctx(c)], dim=1))


def build_model(arch: str, d_in: int, d_ctx: int, k: int, sc) -> SeqClassifier:
    a = sc.archs[arch]
    if arch in ("gru", "lstm"):
        enc = RNNEncoder(d_in, int(a.hidden), int(a.layers), arch)
    elif arch == "tcn":
        enc = TCNEncoder(d_in, int(a.channels), int(a.levels), int(a.kernel), float(sc.dropout))
    elif arch == "transformer":
        enc = TransformerEncoderModel(d_in, int(a.d_model), int(a.heads), int(a.layers), int(a.ff), float(sc.dropout))
    else:
        raise ValueError(arch)
    return SeqClassifier(enc, d_ctx, k, int(sc.context_hidden), int(sc.head_hidden), float(sc.dropout))


# ----------------------------------------------------------------------------- losses / training
class FocalLoss(nn.Module):
    def __init__(self, gamma: float, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        logp = torch.log_softmax(logits, 1).gather(1, y[:, None])[:, 0]
        loss = -((1 - logp.exp()) ** self.gamma) * logp
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()


def make_loss(kind: str, y_train: np.ndarray, k: int, gamma: float) -> nn.Module:
    n = np.bincount(y_train, minlength=k).astype(np.float32)
    w = torch.tensor(len(y_train) / (k * np.maximum(n, 1)), dtype=torch.float32)
    if kind == "weighted_ce":
        return nn.CrossEntropyLoss(weight=w)
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "focal":
        return FocalLoss(gamma)
    if kind == "weighted_focal":
        return FocalLoss(gamma, w)
    raise ValueError(kind)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, Cx: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch]), torch.from_numpy(Cx[i:i + batch])).numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out)


def train(model: nn.Module, Xtr, Ctr, ytr, Xva, Cva, yva, sc, loss_kind: str, seed: int, log=print):
    torch.manual_seed(seed)
    k = int(model.head[-1].out_features)
    loss_fn = make_loss(loss_kind, ytr, k, float(sc.focal_gamma))
    opt = torch.optim.AdamW(model.parameters(), lr=float(sc.lr), weight_decay=float(sc.weight_decay))
    g = torch.Generator().manual_seed(seed)
    Xt, Ct, yt = torch.from_numpy(Xtr), torch.from_numpy(Ctr), torch.from_numpy(ytr.astype(np.int64))
    bs = int(sc.batch_size)
    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(int(sc.max_epochs)):
        model.train()
        t = time.time()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx], Ct[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
        va = predict_logits(model, Xva, Cva)
        f1 = f1_score(yva, va.argmax(1), average="macro")
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1": f1, "s": time.time() - t})
        log(f"    epoch {ep:2d} loss {tot / len(perm):.4f} val macro-F1 {f1:.4f} ({time.time() - t:.0f} s)")
        if f1 > best + 1e-4:
            best, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= int(sc.patience):
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
