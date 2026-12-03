"""Walk-forward training of the ensemble and its tilts on the test years.

A fold tests two years; the networks see only what ended before them: the weeks to three years before the test train the
weights, the last three years before it stop the training (each network keeps its best epoch there - the untrained one,
which is the base itself, included). Every step draws random stretches of 52 weeks of random baskets of six assets: a third
from the Russian sleeves, the rest from the world's funds, put together like the book (shares, bonds, metal or
commodities, a currency, the trend rule).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import model as M
from .panel import CLASSES, GROUPS, RUSSIA, RUSSIA_EXTRA, WEEKS, Panel

N_ASSETS, STRETCH = 6, 52
RUSSIAN = 0.35  # of the training stretches
VAL_YEARS = 3
BATCH, STEPS, EPOCHS, PATIENCE, VAL_BATCH = 96, 40, 40, 8, 192
ENSEMBLE = 20
CLIP = 5.0
VERSION = 1

DEV = [("2009", "2011"), ("2011", "2013"), ("2013", "2015"), ("2015", "2017"), ("2017", "2019")]
FINAL = [("2019", "2021"), ("2021", "2023"), ("2023", "2025"), ("2025", "2027")]


@dataclass(frozen=True)
class Fold:
    test: tuple[str, str]
    val: int  # week index: the first decision of the validation years
    start: int  # ... of the test
    end: int  # one past the last decision (the last week has no next return)


def fold(p: Panel, test: tuple[str, str]) -> Fold:
    w = np.array(p.weeks)
    start = int(np.searchsorted(w, test[0]))
    return Fold(test, int(np.searchsorted(w, str(int(test[0]) - VAL_YEARS))), start,
                min(int(np.searchsorted(w, test[1])), len(w) - 1))


def feature_index(p: Panel, groups: list[str]) -> list[int]:
    return [p.names.index(n) for g in groups for n in GROUPS[g]]


class Data:
    """The panel on the device, the features standardized by the weeks before `upto` only."""

    def __init__(self, p: Panel, groups: list[str], upto: int, device: str):
        self.p, self.device = p, device
        self.ready = p.ready
        X = p.X[:, :, feature_index(p, groups)].astype(float)
        cells = X[:upto][self.ready[:upto]]
        self.mean, self.sd = np.nanmean(cells, axis=0), np.nanstd(cells, axis=0)
        self.sd = np.where(self.sd > 1e-6, self.sd, 1.0)
        X = np.clip(np.nan_to_num((X - self.mean) / self.sd), -CLIP, CLIP)
        def put(a): return torch.tensor(np.nan_to_num(a), dtype=torch.float32, device=device)
        self.X, self.R, self.C = put(X), put(p.R), put(p.C)
        self.gap = put(p.V - p.E60)  # the volatility error of the EWMA: what the network corrects
        self.has_gap = torch.tensor(np.isfinite(p.V - p.E60), device=device)
        sig = np.exp(p.E60) / np.sqrt(WEEKS / 4)
        fwd = np.full(p.R.shape, np.nan)
        fwd[:-4] = p.R[1:-3] + p.R[2:-2] + p.R[3:-1] + p.R[4:]
        self.y = put(np.clip(fwd / sig, -4, 4))
        self.cls = torch.tensor(p.cls, device=device)
        held = self.ready & np.vstack([np.isfinite(p.R[1:]), np.zeros((1, p.R.shape[1]), bool)])
        c = np.vstack([np.zeros((1, held.shape[1])), np.cumsum(held, axis=0)])
        self.whole = np.zeros(held.shape, bool)  # held for the whole stretch that starts here
        self.whole[:len(held) - STRETCH + 1] = (c[STRETCH:] - c[:-STRETCH]) == STRETCH


SLOTS = [("equity", "equity_em", "sector", "realty"), ("bond", "credit"), ("gold", "commodity"), ("fx",), ("trend",),
         ("near_money", "equity", "equity_em", "bond", "credit", "commodity")]


class Sampler:
    def __init__(self, d: Data, lo: int, hi: int, russian: float, seed: int):
        """Stretches whose decisions and returns lie in the weeks [lo, hi]."""
        self.d, self.rng, self.russian = d, np.random.default_rng(seed), russian
        p = d.p
        ru = p.cols([i for i in RUSSIA + RUSSIA_EXTRA if i in p.ids])
        self.core = p.cols([i for i in RUSSIA if i in p.ids])
        self.extra = p.cols([i for i in RUSSIA_EXTRA if i in p.ids])
        self.world = np.array([j for j in range(len(p.ids)) if j not in set(ru)])
        self.slot = [np.array([j for j in self.world if CLASSES[p.cls[j]] in s]) for s in SLOTS]
        starts = np.arange(max(lo, M.FIELD), hi - STRETCH + 1)
        self.w_starts = [s for s in starts if d.whole[s, self.world].sum() >= N_ASSETS]
        self.r_starts = [s for s in starts if d.whole[s, ru].sum() >= N_ASSETS]
        if not self.w_starts:
            raise ValueError("нет мировых отрезков для обучения")

    def basket(self) -> tuple[int, list[int]]:
        rng, d = self.rng, self.d
        if self.r_starts and rng.random() < self.russian:
            s = int(rng.choice(self.r_starts))
            core = [j for j in self.core if d.whole[s, j]]
            extra = [j for j in self.extra if d.whole[s, j]]
            rng.shuffle(extra)
            if len(core) >= N_ASSETS and extra and rng.random() < 0.5:  # another currency or bonds instead of a sleeve
                core.pop(int(rng.integers(len(core))))
            return s, (core + extra)[:N_ASSETS]
        s = int(rng.choice(self.w_starts))
        chosen: list[int] = []
        for pool in self.slot:
            free = [j for j in pool if d.whole[s, j] and j not in chosen]
            if free:
                chosen.append(int(rng.choice(free)))
        rest = [j for j in self.world if d.whole[s, j] and j not in chosen]
        rng.shuffle(rest)
        return s, (chosen + rest)[:N_ASSETS]

    def batch(self, size: int) -> "Batch":
        got = [self.basket() for _ in range(size)]
        return Batch(self.d, np.array([s for s, _ in got]), np.array([b for _, b in got]))


class Batch:
    def __init__(self, d: Data, starts: np.ndarray, cols: np.ndarray, length: int = STRETCH):
        dev = d.device
        s = torch.tensor(starts, device=dev)[:, None]
        j = torch.tensor(cols, device=dev)
        back = s + torch.arange(-(M.FIELD - 1), length, device=dev)
        k = s + torch.arange(length, device=dev)
        self.x = d.X[back[:, :, None], j[:, None, :]]
        self.cls = d.cls[j]
        self.on = torch.ones(self.x.shape[:3], dtype=torch.bool, device=dev)
        self.r = d.R[(k + 1)[:, :, None], j[:, None, :]]
        self.cov = d.C[k[:, :, None, None], j[:, None, :, None], j[:, None, None, :]]
        self.gap, self.has_gap = d.gap[k[:, :, None], j[:, None, :]], d.has_gap[k[:, :, None], j[:, None, :]].clone()
        self.y = d.y[k[:, :, None], j[:, None, :]]
        self.has_gap[:, -4:] = False  # the next four weeks would run past the stretch
        with torch.no_grad():
            self.base = M.erc(self.cov.double(), 0.10).float()
            self.x0, _ = M.book(self.base, self.r)
            self.u0 = M.utility(self.x0)


def losses(net: M.Net, b: Batch, c: M.Config, boot: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(E losses to minimize, E x B gains of utility over the base)."""
    tilt, vol, ret = net(b.x, b.cls, b.on)
    cut = M.FIELD - 1
    tilt, vol, ret = tilt[:, :, cut:], vol[:, :, cut:], ret[:, :, cut:]
    x, _ = M.book(M.weights(b.base, tilt), b.r)
    gain = M.utility(x) - b.u0
    if boot is None:
        main = M.gain_loss(gain, c.soft)
    else:  # every network weighs the stretches its own way: a bootstrap keeps them different
        soft = M.SOFT * torch.logsumexp(-gain / M.SOFT + torch.log(boot / boot.sum(dim=1, keepdim=True)), dim=1)
        main = 10 * (c.soft * soft - (1 - c.soft) * (gain * boot).sum(dim=1) / boot.sum(dim=1))
    n = b.has_gap.sum().clamp(min=1)
    e_vol = (((vol - b.gap) ** 2) * b.has_gap).sum(dim=(1, 2, 3)) / n
    e_ret = (((ret - b.y) ** 2) * b.has_gap).sum(dim=(1, 2, 3)) / n
    return main + c.aux * (e_vol + 0.3 * e_ret), gain


def _clip(net: M.Net, most: float = 1.0) -> None:
    """Each network's gradient is clipped on its own."""
    g = [q.grad.reshape(net.e, -1) for q in net.parameters() if q.grad is not None]
    norm = torch.cat(g, dim=1).norm(dim=1)
    k = (most / (norm + 1e-9)).clamp(max=1)
    for q in net.parameters():
        if q.grad is not None:
            q.grad.copy_((q.grad.reshape(net.e, -1) * k[:, None]).reshape(q.grad.shape))


def fit(d: Data, f: Fold, c: M.Config, features: int, seed: int, ensemble: int = ENSEMBLE, say=None) -> M.Net:
    torch.manual_seed(seed)
    net = M.Net(ensemble, features, len(CLASSES), c).to(d.device)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.decay)
    tr = Sampler(d, 0, f.val, RUSSIAN, seed)
    val = Sampler(d, f.val, f.start, RUSSIAN, 10_000 + seed).batch(VAL_BATCH)
    best = torch.zeros(ensemble, device=d.device)  # the untrained network is the base: a gain of zero
    keep = [q.detach().clone() for q in net.parameters()]
    stale = 0
    history = []
    for epoch in range(EPOCHS):
        net.train()
        for _ in range(STEPS):
            b = tr.batch(BATCH)
            boot = torch.distributions.Exponential(1.0).sample((ensemble, BATCH)).to(d.device)
            loss, _ = losses(net, b, c, boot)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            _clip(net)
            opt.step()
        net.eval()
        with torch.no_grad():
            _, gain = losses(net, val, c)
            score = -M.gain_loss(gain, c.soft)
            up = score > best
            best = torch.where(up, score, best)
            for q, k in zip(net.parameters(), keep):
                mask = up.reshape(ensemble, 1)
                k.copy_(torch.where(mask, q.reshape(ensemble, -1), k.reshape(ensemble, -1)).reshape(q.shape))
        history.append(float(gain.mean()))
        stale = 0 if bool(up.any()) else stale + 1
        if stale >= PATIENCE:
            break
    with torch.no_grad():
        for q, k in zip(net.parameters(), keep):
            q.copy_(k)
    net.eval()
    net.info = {"epochs": len(history), "trained": int((best > 0).sum()), "val_gain": float((best / 10).mean())}
    if say:
        say(f"{f.test[0]}: эпох {len(history)}, сетей лучше основы на проверочных годах {net.info['trained']}/{ensemble}")
    return net


@torch.no_grad()
def tilts(net: M.Net, d: Data, cols: np.ndarray, on: np.ndarray, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ensemble on the decisions [start, end) of one basket: (mean tilt T x n, mean ln volatility T x n, the spread of
    the networks' tilts T x n). on: W x n."""
    lo = start - (M.FIELD - 1)
    x = d.X[lo:end][:, torch.tensor(cols, device=d.device)].unsqueeze(0)
    o = torch.tensor(on[lo:end], device=d.device)
    o = torch.where(o.any(dim=1, keepdim=True), o, torch.ones_like(o)).unsqueeze(0)  # before the first asset: any
    t, v, _ = net(x, d.cls[torch.tensor(cols, device=d.device)].unsqueeze(0), o)
    cut = M.FIELD - 1
    e60 = d.p.E60[start:end][:, cols]
    t, v = t[:, 0, cut:], v[:, 0, cut:]
    return t.mean(0).cpu().numpy(), v.mean(0).cpu().numpy() + e60, t.std(0).cpu().numpy()


def key(p: Panel, groups: list[str], c: M.Config, test: tuple[str, str], seed: int, ensemble: int) -> str:
    cfg = {k: v for k, v in asdict(c).items() if k != "soft" or v != 0.5}  # added later: the nets kept before it stay valid
    blob = json.dumps([VERSION, p.weeks[-1], len(p.ids), p.names, groups, cfg, test, seed, ensemble, BATCH, STEPS,
                       EPOCHS, PATIENCE, VAL_YEARS, RUSSIAN, M.RISK, M.SOFT, M.COST])
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def trained(p: Panel, groups: list[str], c: M.Config, test: tuple[str, str], seed: int = 1, ensemble: int = ENSEMBLE,
            device: str | None = None, say=None) -> tuple[M.Net, Data, Fold]:
    """The fold's ensemble, from the disk when the same one was trained before."""
    from ..store import data_dir
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    f = fold(p, test)
    d = Data(p, groups, f.val, device)
    nf = d.X.shape[2]
    path = data_dir() / "neural" / f"net-{key(p, groups, c, test, seed, ensemble)}.pt"
    if path.exists():
        net = M.Net(ensemble, nf, len(CLASSES), c).to(device)
        blob = torch.load(path, map_location=device, weights_only=True)
        net.load_state_dict(blob["state"])
        net.info = blob["info"]
        net.eval()
        return net, d, f
    t0 = time.time()
    net = fit(d, f, c, nf, seed, ensemble, say)
    net.info["seconds"] = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "info": net.info}, path)
    return net, d, f
