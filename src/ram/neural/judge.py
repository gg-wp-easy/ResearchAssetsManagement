"""The network's book against its rivals on the Russian sleeves and on random world baskets (research/neural_protocol.md)."""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch

from . import model as M
from . import train as T
from .panel import CLASSES, RUSSIA, WEEKS, Panel, base_weights

CURRENT = ["ru:equity", "ru:ofz", "ru:trend"]  # the book's sleeves today
WORLD_BASKETS = 200
ML_SEED = 7


def book(w: np.ndarray, r: np.ndarray, cost: float = M.COST) -> tuple[np.ndarray, np.ndarray]:
    """Weekly excess returns and turnover of the weights w[t] held over r[t] (the first week's are already held)."""
    x, turn = M.book(torch.tensor(w, dtype=torch.float64), torch.tensor(r, dtype=torch.float64), cost)
    return x.numpy(), turn.numpy()


def tilted(base: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    w = base * (1 + tilt)
    return w / np.maximum(1.0, w.sum(axis=1, keepdims=True))


class Russia:
    """The sleeves on the decisions [start, end): base shares, returns, what can be held."""

    def __init__(self, p: Panel, start: int, end: int, ids: list[str] = RUSSIA):
        self.p, self.start, self.end = p, start, end
        self.ids = [i for i in ids if i in p.ids]
        self.cols = p.cols(self.ids)
        self.on = p.ready[:, self.cols]
        self.days = p.weeks[start + 1:end + 1]
        self.r = np.nan_to_num(p.R[start + 1:end + 1][:, self.cols])
        self.cash = p.cash[start + 1:end + 1]
        self.base = np.zeros((end - start, len(self.cols)))
        for k in range(start, end):
            i = np.flatnonzero(self.on[k])
            if len(i):
                self.base[k - start, i] = base_weights(p.C[k][np.ix_(self.cols[i], self.cols[i])].astype(float))

    def run(self, tilt: np.ndarray | None = None) -> np.ndarray:
        w = self.base if tilt is None else tilted(self.base, tilt)
        return book(w, self.r)[0]


# ---------------------------------------------------------------------------- the rivals


def momentum(p: Panel, cols: np.ndarray, start: int, end: int) -> np.ndarray:
    return np.clip(np.nan_to_num(p.X[start:end][:, cols, p.names.index("r126")]), -1, 1)


def ml_tilts(p: Panel, groups: list[str], f: T.Fold, kind: str) -> np.ndarray:
    """Ridge or boosted trees on the same features, pooled over all the assets before the test: the forecast of the next 4
    weeks' return in sigmas over its spread on the training cells is the tilt. W x N, filled on the test weeks."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    d = T.Data(p, groups, f.start, "cpu")
    X, y = d.X.numpy(), d.y.numpy()
    W, N, F = X.shape
    one = np.eye(len(CLASSES))[p.cls]
    Z = np.concatenate([X, np.broadcast_to(one, (W, N, one.shape[1]))], axis=2)
    ok = d.ready.copy()
    ok[f.start - 4:] = False  # their four weeks run into the test
    ok[4:-4] &= np.isfinite(p.R[8:]) & np.isfinite(p.R[4:-4])
    m = Ridge(alpha=1000.0) if kind == "ridge" else HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=1000, l2_regularization=1.0, random_state=ML_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Z[ok], y[ok])
        sd = float(m.predict(Z[ok]).std()) or 1.0
        out = np.zeros((W, N))
        out[f.start:f.end] = np.tanh(m.predict(Z[f.start:f.end].reshape(-1, Z.shape[2])) / sd).reshape(-1, N)
    return out


# ---------------------------------------------------------------------------- measures


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * math.sqrt(WEEKS)) if x.std() > 0 else 0.0


def stats(x: np.ndarray, cash: np.ndarray) -> dict:
    """x: weekly returns over the money market."""
    total = x + cash
    eq = np.cumprod(1 + total)
    dd = 1 - eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return {"cagr": float(eq[-1] ** (WEEKS / len(x)) - 1), "excess": float(x.mean() * WEEKS),
            "vol": float(x.std() * math.sqrt(WEEKS)), "sharpe": sharpe(x), "dd": float(dd.max()),
            "worst": float(total.min())}


def years(days: list[str], x: np.ndarray, cash: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for d, v in zip(days, x + cash):
        out[d[:4]] = out.get(d[:4], 1.0) * (1 + v)
    return {y: v - 1 for y, v in out.items()}


def bootstrap(a: np.ndarray, b: np.ndarray, block: int = 13, n: int = 5000, seed: int = 3) -> float:
    """The probability that a's Sharpe ratio is above b's: circular blocks of weeks drawn for both at once."""
    rng = np.random.default_rng(seed)
    L = len(a)
    k = math.ceil(L / block)
    idx = (rng.integers(0, L, (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :L] % L
    sa = a[idx].mean(1) / a[idx].std(1)
    sb = b[idx].mean(1) / b[idx].std(1)
    return float((sa > sb).mean())


def qlike(lnvol: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The loss of a variance forecast h against the realized v: v/h - ln(v/h) - 1 (0 is the best)."""
    u = 2 * (target - lnvol)
    return np.exp(np.clip(u, -20, 20)) - u - 1


# ---------------------------------------------------------------------------- a run over the test folds


def run(p: Panel, tests: list[tuple[str, str]], groups: list[str], c: M.Config = M.Config(), seed: int = 1,
        ensemble: int = T.ENSEMBLE, rivals: bool = False, say=print) -> dict:
    """Every fold's ensemble trained and its tilts on the Russian sleeves and the world baskets."""
    folds = [T.fold(p, t) for t in tests]
    ru = Russia(p, folds[0].start, folds[-1].end)
    tilt = np.zeros(ru.base.shape)
    spread, lnvol = np.zeros(ru.base.shape), np.zeros(ru.base.shape)
    world, info = [], []
    ml = {k: np.zeros(ru.base.shape) for k in ("ridge", "gbm")} if rivals else {}
    for f in folds:
        net, d, _ = T.trained(p, groups, c, f.test, seed, ensemble, say=say)
        a, b = f.start - ru.start, f.end - ru.start
        tilt[a:b], lnvol[a:b], spread[a:b] = T.tilts(net, d, ru.cols, ru.on, f.start, f.end)
        world.append(world_gain(net, d, f))
        info.append({"test": f.test, **net.info})
        for k in ml:
            ml[k][a:b] = ml_tilts(p, groups, f, k)[f.start:f.end][:, ru.cols]
        del net, d
        torch.cuda.empty_cache()
    on = ru.on[ru.start:ru.end]
    tilt = np.where(on, tilt, 0.0)
    books = {"net": ru.run(tilt), "base": ru.run(), "mom": ru.run(np.where(on, momentum(p, ru.cols, ru.start, ru.end), 0.0)),
             "current": Russia(p, ru.start, ru.end, CURRENT).run()}
    for k, t in ml.items():
        books[k] = ru.run(np.where(on, t, 0.0))
    w = np.array(world)
    return {"groups": groups, "ru": ru, "tilt": tilt, "spread": spread, "lnvol": lnvol, "books": books, "info": info,
            "world_dsr": float(w[:, 0].mean()), "world_gain": float(w[:, 1].mean()), "world_folds": w.tolist(),
            "ru_dsr": sharpe(books["net"]) - sharpe(books["base"]),
            "score": 0.5 * (float(w[:, 0].mean()) + sharpe(books["net"]) - sharpe(books["base"]))}


@torch.no_grad()
def world_gain(net: M.Net, d: T.Data, f: T.Fold, n: int = WORLD_BASKETS) -> tuple[float, float, float]:
    """The ensemble's mean tilt on random world baskets of the test years: (mean gain of the Sharpe ratio over 52 weeks,
    mean gain of utility, the share of stretches with a better Sharpe ratio)."""
    b = T.Sampler(d, f.start, f.end, 0.0, 99).batch(n)
    tilt, _, _ = net(b.x, b.cls, b.on)
    x, _ = M.book(M.weights(b.base, tilt[:, :, M.FIELD - 1:].mean(0)), b.r)
    s = x.mean(-1) / x.std(-1) * math.sqrt(WEEKS)
    s0 = b.x0.mean(-1) / b.x0.std(-1) * math.sqrt(WEEKS)
    return float((s - s0).mean()), float((M.utility(x) - b.u0).mean()), float((s > s0).float().mean())


def volatility(p: Panel, res: dict) -> dict:
    """The network's volatility forecast against the EWMA on the Russian sleeves: mean QLIKE, per sleeve and all."""
    ru = res["ru"]
    k = slice(ru.start, ru.end)
    target, ewma = p.V[k][:, ru.cols], p.E60[k][:, ru.cols]
    ok = np.isfinite(target) & ru.on[k] & np.isfinite(ewma) & (target > -4.55)  # a flat month (a closed exchange) has no volatility
    a, b = qlike(res["lnvol"], target), qlike(ewma, target)
    rows = {i: (float(a[:, j][ok[:, j]].mean()), float(b[:, j][ok[:, j]].mean())) for j, i in enumerate(ru.ids) if ok[:, j].any()}
    return {"all": (float(a[ok].mean()), float(b[ok].mean())), **rows}
