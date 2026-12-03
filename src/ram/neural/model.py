"""The network and the portfolio it is trained on (PyTorch).

E networks are trained side by side: every weight has a leading ensemble dimension, so twenty seeds cost about as much as
one. For each asset and week:

  features (standardized) + its class -> causal convolutions over the last 27 weeks, shared by all assets
  -> attention across the basket's assets -> three outputs:
     tilt  t in (-1, 1): the asset's share is base x (1 + t)   (starts at zero: the untrained network is the base)
     vol   ln of the annual volatility over the next 4 weeks, as a correction of the EWMA's
     ret   the return of the next 4 weeks in sigmas (only helps the training)

The portfolio: w = base (1 + t), scaled down when it sums over 1, the rest in the money market; weekly, `COST` a side on
the change from the drifted weights. The loss is the utility mean - RISK/2 x variance of each 52-week stretch over the
base's, half of it averaged and half through a soft minimum over the stretches (the worst ones weigh more).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

COST = 0.001  # per side
RISK = 6.0  # the aversion: the best constant volatility at a Sharpe ratio of 0.5 is 8%
SOFT = 0.05  # the soft minimum's temperature, in annual utility
HIDDEN, KERNEL, DILATIONS = 24, 3, (1, 3, 9)
FIELD = 1 + sum((KERNEL - 1) * d for d in DILATIONS)  # weeks of features a decision sees


@dataclass(frozen=True)
class Config:
    hidden: int = HIDDEN
    dropout: float = 0.3
    attention: bool = True
    lr: float = 2e-3
    decay: float = 1e-2
    aux: float = 0.1  # the weight of the volatility and return errors
    soft: float = 0.5  # the soft minimum's share of the main loss, the rest is the mean


class Ens(nn.Module):
    """A linear layer per network: (E, ..., i) -> (E, ..., o)."""

    def __init__(self, e: int, i: int, o: int, zero: bool = False):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(e, i, o) if zero else torch.randn(e, i, o) / math.sqrt(i))
        self.b = nn.Parameter(torch.zeros(e, 1, o))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        y = torch.baddbmm(self.b, x.reshape(shape[0], -1, shape[-1]), self.w)
        return y.reshape(*shape[:-1], -1)


class Net(nn.Module):
    def __init__(self, e: int, features: int, classes: int, c: Config):
        super().__init__()
        self.e, self.c, h = e, c, c.hidden
        self.inp = Ens(e, features, h)
        self.cls = nn.Parameter(torch.randn(e, classes, h) * 0.1)
        self.conv = nn.ModuleList(nn.Conv1d(e * h, e * h, KERNEL, dilation=d, groups=e) for d in DILATIONS)
        self.q, self.k, self.v = Ens(e, h, h), Ens(e, h, h), Ens(e, h, h)
        self.gate = nn.Parameter(torch.zeros(e, 1, 1, 1, 1))
        self.tilt, self.vol, self.ret = Ens(e, h, 1, zero=True), Ens(e, h, 1, zero=True), Ens(e, h, 1, zero=True)

    def forward(self, x: torch.Tensor, cls: torch.Tensor, on: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: B x T x n x F; cls: B x n; on: B x T x n the asset can be held -> three tensors E x B x T x n."""
        E, h, p = self.e, self.c.hidden, self.c.dropout
        B, T, n, _ = x.shape
        z = self.inp(x.unsqueeze(0).expand(E, -1, -1, -1, -1)) + self.cls[:, cls].unsqueeze(2)
        z = F.dropout(z, p, self.training)
        z = z.permute(1, 3, 0, 4, 2).reshape(B * n, E * h, T)
        for conv, d in zip(self.conv, DILATIONS):
            y = F.gelu(conv(F.pad(z, ((KERNEL - 1) * d, 0))))
            z = (z + F.dropout(y, p, self.training)) / math.sqrt(2)
        z = z.reshape(B, n, E, h, T).permute(2, 0, 4, 1, 3)  # E B T n h
        if self.c.attention:
            mask = torch.where(on, 0.0, -1e9)[None, :, :, None, :]
            a = torch.softmax(self.q(z) @ self.k(z).transpose(-1, -2) / math.sqrt(h) + mask, dim=-1)
            z = z + self.gate * F.dropout(a @ self.v(z), p, self.training)
        z = F.layer_norm(z, (h,))
        return torch.tanh(self.tilt(z).squeeze(-1)), self.vol(z).squeeze(-1), self.ret(z).squeeze(-1)


def erc(cov: torch.Tensor, target: float, sweeps: int = 25) -> torch.Tensor:
    """Equal risk contributions (cyclical coordinate descent, Griveau-Billion et al. 2013), scaled to the target volatility
    without borrowing; cov: ... x n x n."""
    n = cov.shape[-1]
    var = torch.diagonal(cov, dim1=-2, dim2=-1)
    y = 1 / (var.sqrt() * n)
    for _ in range(sweeps):
        for i in range(n):
            c = (cov[..., i, :] * y).sum(-1) - var[..., i] * y[..., i]
            y = y.clone()
            y[..., i] = (-c + (c * c + 4 * var[..., i] / n).sqrt()) / (2 * var[..., i])
    vol = torch.einsum("...i,...ij,...j->...", y, cov, y).sqrt()
    w = y * (target / vol).unsqueeze(-1)
    return w / w.sum(-1, keepdim=True).clamp(min=1)


def weights(base: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
    w = base * (1 + tilt)
    return w / w.sum(-1, keepdim=True).clamp(min=1)


def book(w: torch.Tensor, r: torch.Tensor, cost: float = COST) -> tuple[torch.Tensor, torch.Tensor]:
    """w[..., t, :] held over the week whose return is r[..., t, :]. Returns the net excess returns (... x T) and the
    weekly turnover; the first week's weights are already held."""
    gross = (w * r).sum(-1)
    drift = w * (1 + r) / (1 + gross).unsqueeze(-1)
    turn = torch.cat([torch.zeros_like(gross[..., :1]), (w[..., 1:, :] - drift[..., :-1, :]).abs().sum(-1)], dim=-1)
    return gross - cost * turn, turn


def utility(x: torch.Tensor, risk: float = RISK) -> torch.Tensor:
    """Annual mean - risk/2 x variance of the last dimension's weeks."""
    return 52 * (x.mean(-1) - risk / 2 * x.var(-1, unbiased=False))


def gain_loss(gain: torch.Tensor, share: float = 0.5) -> torch.Tensor:
    """gain: E x B utilities over the base -> the loss of each network (E)."""
    soft = SOFT * (torch.logsumexp(-gain / SOFT, dim=1) - math.log(gain.shape[1]))
    return 10 * (share * soft - (1 - share) * gain.mean(dim=1))
