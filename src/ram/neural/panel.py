"""The weekly panel the network learns on: funds of the world since 1996 and the book's Russian sleeves.

- The calendar is business days; a week runs from one Friday's close to the next. A decision is taken with what was known
  on Thursday (`LAG` days before the Friday it is traded at), so no price of the decision's own day is used.
- Returns are over the money market of the asset's currency: the T-bill for dollars, RUONIA for roubles (cash is the rest
  of the book).
- Rates of the Bank of Russia are moved back to the market day they were set on (a rate dated D is D-1's market: on the
  same date its correlation with the market is 0.02, a day earlier 0.46); from 2015 the yuan is the exchange's close.
- Funds whose price lags the market (high-yield and emerging-bond mutual funds) are not in the panel: their momentum cannot be traded.

Features are per asset and week, in groups added one by one: `price`, `macro`, `geo`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .. import sources
from ..assets import RATE_BEFORE_2010, AssetSpec, Basket, despike, excess_index
from ..book import budget_weights
from ..presets import PRESETS
from ..rule import CONTROLS, Params, simulate
from . import macro

START = "1994-01-03"
LAG = 1  # business days between what is known and the trade
WINDOW, MIN_WEEKS, WEEKS = 156, 52, 52
CORR_SHRINK = 0.2
TARGET_VOL = 0.10
HORIZON = 4  # weeks of the volatility forecast

CLASSES = ["equity", "equity_em", "sector", "realty", "bond", "credit", "near_money", "gold", "commodity", "fx", "trend"]
WORLD = [  # (Yahoo code, class, country of the geopolitical index)
    ("SPY", "equity", "USA"), ("QQQ", "equity", "USA"), ("IWM", "equity", "USA"), ("MDY", "equity", "USA"),
    ("EWA", "equity", "AUS"), ("EWC", "equity", "CAN"), ("EWQ", "equity", "FRA"), ("EWG", "equity", "DEU"),
    ("EWH", "equity", "HKG"), ("EWI", "equity", "ITA"), ("EWJ", "equity", "JPN"), ("EWN", "equity", "NLD"),
    ("EWS", "equity", "ALL"), ("EWP", "equity", "ESP"), ("EWD", "equity", "SWE"), ("EWL", "equity", "CHE"),
    ("EWU", "equity", "GBR"), ("EWM", "equity_em", "MYS"), ("EWW", "equity_em", "MEX"), ("EWZ", "equity_em", "BRA"),
    ("EWT", "equity_em", "TWN"), ("EWY", "equity_em", "KOR"), ("EZA", "equity_em", "ZAF"), ("TUR", "equity_em", "TUR"),
    ("EPOL", "equity_em", "POL"), ("INDA", "equity_em", "IND"), ("FXI", "equity_em", "CHN"), ("EEM", "equity_em", "ALL"),
    ("XLE", "sector", "USA"), ("XLF", "sector", "USA"), ("XLK", "sector", "USA"), ("XLV", "sector", "USA"),
    ("XLP", "sector", "USA"), ("XLU", "sector", "USA"), ("XLI", "sector", "USA"), ("XLB", "sector", "USA"),
    ("XLY", "sector", "USA"), ("VGSIX", "realty", "USA"),
    ("VUSTX", "bond", "USA"), ("VFITX", "bond", "USA"), ("TIP", "bond", "USA"), ("BWX", "bond", "ALL"),
    ("LQD", "credit", "USA"), ("HYG", "credit", "USA"), ("EMB", "credit", "ALL"), ("VFISX", "near_money", "USA"),
    ("GLD", "gold", "ALL"), ("SLV", "commodity", "ALL"), ("USO", "commodity", "ALL"), ("UNG", "commodity", "USA"),
    ("DBC", "commodity", "ALL"), ("DBA", "commodity", "ALL"), ("DBB", "commodity", "ALL"), ("PPLT", "commodity", "ALL"),
    ("PALL", "commodity", "RUS"),
    ("FXE", "fx", "DEU"), ("FXY", "fx", "JPN"), ("FXB", "fx", "GBR"), ("FXA", "fx", "AUS"), ("FXC", "fx", "CAN"),
    ("FXF", "fx", "CHE"),
]
WORLD_TRENDS = [  # the bot's rule on baskets like its own: shares, bonds, a metal or oil, a currency
    ("trend:usa", ["SPY", "VUSTX", "GLD", "FXE"]), ("trend:japan", ["EWJ", "VFITX", "SLV", "FXY"]),
    ("trend:europe", ["EWG", "TIP", "USO", "FXB"]), ("trend:em", ["EWZ", "LQD", "DBC", "FXA"]),
]
RUSSIA = ["ru:equity", "ru:ofz", "ru:float", "ru:gold", "ru:cny", "ru:trend"]  # the book the network is judged on
RUSSIA_EXTRA = ["ru:usd", "ru:corp"]  # only to learn on
TITLES = {"ru:equity": "акции (MCFTR)", "ru:ofz": "ОФЗ (RGBITR)", "ru:float": "флоатеры ОФЗ-ПК", "ru:gold": "золото в рублях",
          "ru:cny": "юань", "ru:trend": "тренд бота", "ru:usd": "доллар", "ru:corp": "корпоративные облигации"}
RU_CLASS = {"ru:equity": "equity_em", "ru:ofz": "bond", "ru:float": "near_money", "ru:gold": "gold", "ru:cny": "fx",
            "ru:trend": "trend", "ru:usd": "fx", "ru:corp": "credit"}

PRICE = ["r5", "r21", "r63", "r126", "r252", "r750", "dd", "vol_ratio", "vol_long", "vol", "beta", "rub"]
MACRO = ["rate", "rate_13w", "rate_52w", "real_rate", "cpi_26w", "us_slope", "us10_13w", "vix", "vix_4w", "dxy_13w",
         "oil_13w", "credit_13w"]
GEO = ["gpr_week", "gpr_month", "gpr_acts", "gpr_country", "epu"]
GROUPS = {"price": PRICE, "macro": MACRO, "geo": GEO}


@dataclass
class Panel:
    ids: list[str]
    cls: np.ndarray  # N index in CLASSES
    weeks: list[str]  # W Fridays
    R: np.ndarray  # W x N return over the money market in the week that ends on the Friday
    X: np.ndarray  # W x N x F features known LAG days before the Friday, NaN where unknown
    names: list[str]  # F feature names
    C: np.ndarray  # W x N x N annual covariance of the last WINDOW weeks (NaN until MIN_WEEKS of both)
    V: np.ndarray  # W x N ln of the annual volatility over the next HORIZON weeks (the target; NaN at the end)
    E60: np.ndarray  # W x N ln of the EWMA_60 annual volatility known at the decision (the volatility baseline)
    cash: np.ndarray  # W RUONIA's return in the week (to turn the book's excess return into roubles)
    notes: list[str] = field(default_factory=list)

    def col(self, i: str) -> int:
        return self.ids.index(i)

    def cols(self, ids: list[str]) -> np.ndarray:
        return np.array([self.col(i) for i in ids])

    @property
    def ready(self) -> np.ndarray:
        """W x N the asset can be held: a year of weekly history and the features known."""
        k = self.names.index("r252")
        return np.isfinite(np.einsum("wnn->wn", self.C)) & np.isfinite(self.X[:, :, k])


# ---------------------------------------------------------------------------- prices


def business_days(first: str, last: str) -> list[str]:
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return [d.isoformat() for d in (a + timedelta(days=k) for k in range((b - a).days + 1)) if d.weekday() < 5]


def set_day(s) -> tuple[list[str], np.ndarray]:
    """The Bank of Russia's rates on the market days they were set: the value dated D belongs to the previous date."""
    return s.dates[:-1], s.values[1:]


def splice(a: tuple[list[str], np.ndarray], b: tuple[list[str], np.ndarray], day: str) -> tuple[list[str], np.ndarray]:
    """Series a before `day`, b from it on, a scaled to b's level on the first common day."""
    k = next(i for i, d in enumerate(b[0]) if d >= day)
    j = int(np.searchsorted(np.array(a[0]), b[0][k], side="right")) - 1
    scale = b[1][k] / a[1][j]
    keep = [i for i, d in enumerate(a[0]) if d < b[0][k]]
    return [a[0][i] for i in keep] + list(b[0][k:]), np.r_[a[1][keep] * scale, b[1][k:]]


def on_days(s: tuple[list[str], np.ndarray], days: list[str]) -> np.ndarray:
    """The price on business days: the last one known (a weekend session's is Monday's), NaN outside its life."""
    idx = np.searchsorted(np.array(s[0]), np.array(days), side="right") - 1
    v = np.where(idx >= 0, np.asarray(s[1], float)[np.clip(idx, 0, None)], np.nan)
    late = (date.fromisoformat(s[0][-1]) + timedelta(days=10)).isoformat()
    return np.where(np.array(days) <= late, v, np.nan)


def usd_rate(days: list[str]) -> np.ndarray:
    s = sources.load("yahoo:^IRX")
    return on_days((s.dates, s.values), days)


def rub_rate(days: list[str]) -> np.ndarray:
    s = sources.load("cbr:RUONIA")
    v = on_days((s.dates, s.values), days)
    return np.where(np.isfinite(v), v, RATE_BEFORE_2010)


def excess(days: list[str], price: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """The daily index of the return over the money market, NaN outside the asset's life."""
    out = np.full(len(days), np.nan)
    ok = np.flatnonzero(np.isfinite(price))
    a, b = ok[0], ok[-1] + 1
    out[a:b] = excess_index(days[a:b], price[a:b], rate[a:b])
    return out


def gold_usd() -> tuple[list[str], np.ndarray]:
    """GLD, before it the front gold futures (the basis is near the T-bill: taken for the spot price)."""
    f, g = sources.load("yahoo:GC=F"), sources.load("yahoo:GLD")
    days, px, _ = despike(f.dates, f.values)
    return splice((days, px), (g.dates, g.values), g.dates[0])


def dollar_rub() -> tuple[list[str], np.ndarray]:
    """The exchange's dollar to June 2024 (the trading stopped), then the Bank of Russia's rate by the day it was set."""
    m, c = sources.load("moex:currency:USD000UTSTOM"), sources.load("cbr:USD")
    cd, cv = set_day(c)
    keep = [i for i, d in enumerate(m.dates) if d < "2024-06-13"]
    early = [i for i, d in enumerate(cd) if d < m.dates[0]]
    late = [i for i, d in enumerate(cd) if d >= "2024-06-13"]
    return ([cd[i] for i in early] + [m.dates[i] for i in keep] + [cd[i] for i in late],
            np.r_[cv[early], m.values[keep], cv[late]])


def yuan_rub() -> tuple[list[str], np.ndarray]:
    m = sources.load("moex:currency:CNYRUB_TOM")
    cd, cv = set_day(sources.load("cbr:CNY"))
    early = [i for i, d in enumerate(cd) if d < "2015-01-05"]
    keep = [i for i, d in enumerate(m.dates) if d >= "2015-01-05"]
    return [cd[i] for i in early] + [m.dates[i] for i in keep], np.r_[cv[early], m.values[keep]]


def trend_index(days: list[str], E: np.ndarray, specs: list[AssetSpec], params: Params, control: int) -> np.ndarray:
    """The index of the bot's rule on the excess indices E (T x n), on capital in the money market: its excess return."""
    first = int(np.argmax(np.isfinite(E).any(axis=1)))
    d, e = days[first:], E[first:]
    R = np.full(e.shape, np.nan)
    R[1:] = e[1:] / e[:-1] - 1
    alive = np.isfinite(e)
    b = Basket(specs=specs, labels=[s.id for s in specs], names=[s.id for s in specs], dates=d, E=e, R=R, P=e,
               alive=alive, ppy=261.0)
    run = simulate(b, params, CONTROLS[control])
    started = int(np.argmax(np.abs(run.pos).sum(axis=1) > 0))
    out = np.full(len(days), np.nan)
    out[first + started - 1:] = np.cumprod(1 + np.r_[0.0, run.x[started:]])
    return out


# ---------------------------------------------------------------------------- features


def ewma_vol(r: np.ndarray, span: int) -> np.ndarray:
    """Annual volatility of daily returns (T x N, NaN outside the life), known at each day's end."""
    a = 2 / (span + 1)
    out = np.full(r.shape, np.nan)
    for j in range(r.shape[1]):
        ok = np.flatnonzero(np.isfinite(r[:, j]))
        if len(ok) < span:
            continue
        x = r[ok, j] ** 2
        v, acc = np.empty(len(x)), float(x[:span].mean())
        for i, q in enumerate(x):
            acc += a * (q - acc)
            v[i] = acc
        v[: span - 1] = np.nan
        out[ok, j] = np.sqrt(v * 261)
    return out


def price_features(E: np.ndarray, market: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Features of each day (T x N) from the excess indices E; `market`: the column of each asset's local share index."""
    T, N = E.shape
    lnE = np.log(E)
    r = np.full((T, N), np.nan)
    r[1:] = lnE[1:] - lnE[:-1]
    v20, v60, v750 = (np.maximum(ewma_vol(r, s), 0.002) for s in (20, 60, 750))
    f: dict[str, np.ndarray] = {}
    for h in (5, 21, 63, 126, 252, 750):
        z = np.full((T, N), np.nan)
        z[h:] = (lnE[h:] - lnE[:-h]) / (v60[h:] * math.sqrt(h / 261))
        f[f"r{h}"] = np.clip(z, -4, 4)
    top = np.full((T, N), np.nan)
    for t in range(252, T):
        top[t] = lnE[t - 252:t + 1].max(axis=0)  # NaN until a full year
    f["dd"] = np.clip((lnE - top) / v60, -4, 0)
    f["vol_ratio"] = np.log(v20 / v60)
    f["vol_long"] = np.log(v60 / v750)
    f["vol"] = np.log(v60 / 0.15)
    beta = np.full((T, N), np.nan)
    rz, win = np.nan_to_num(r), 126
    c = np.cumsum(rz, axis=0)
    c2 = np.cumsum(rz ** 2, axis=0)
    cx = np.cumsum(rz * rz[:, market], axis=0)
    i = np.arange(win, T)
    cov = (cx[i] - cx[i - win]) / win - (c[i] - c[i - win]) * (c[i] - c[i - win])[:, market] / win ** 2
    var = (c2[i] - c2[i - win]) / win - ((c[i] - c[i - win]) / win) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.sqrt(var * var[:, market])
    alive = np.isfinite(r[i]) & np.isfinite(r[i - win])
    beta[i] = np.where(alive & alive[:, market], corr, np.nan)  # the correlation: a beta free of the volatility
    f["beta"] = beta
    return f, np.log(v60)


def macro_features(days: list[str], rates: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """{currency: {feature: T}}: the local money market and prices, then the world's markets - the same for both."""
    def back(x: np.ndarray, h: int) -> np.ndarray:
        out = np.full(len(x), np.nan)
        out[h:] = x[h:] - x[:-h]
        return out

    def yahoo(code: str) -> np.ndarray:
        s = sources.load(f"yahoo:{code}")
        return on_days((s.dates, s.values), days)
    irx, tnx = yahoo("^IRX"), yahoo("^TNX")
    vix, dxy = np.log(yahoo("^VIX")), np.log(yahoo("DX-Y.NYB"))
    oil_s = sources.load("yahoo:CL=F")
    od, ov, _ = despike(oil_s.dates, oil_s.values)
    oil = np.log(np.clip(on_days((od, ov), days), 5, None))  # 2020-04-20 closed below zero
    hy, tr = np.log(yahoo("VWEHX")), np.log(yahoo("VFITX"))
    world = {"us_slope": (tnx - irx) * 50, "us10_13w": back(tnx, 65) * 100, "vix": (vix - math.log(19)) * 2,
             "vix_4w": back(vix, 21) * 2, "dxy_13w": back(dxy, 65) * 20, "oil_13w": np.clip(back(oil, 65) * 4, -4, 4),
             "credit_13w": np.clip((back(hy, 65) - back(tr, 65)) * 20, -4, 4)}
    out = {}
    for cur, country in (("USD", "USA"), ("RUB", "RUS")):
        cpi = macro.monthly(macro.inflation(country), days, macro.CPI_DAY)
        rate = rates[cur]
        k = 1.0 if cur == "USD" else 0.5  # the rouble's rate and prices move several times more than the dollar's
        out[cur] = {"rate": rate * 20 * k, "rate_13w": np.clip(back(rate, 65) * 100 * k, -4, 4),
                    "rate_52w": np.clip(back(rate, 261) * 50 * k, -4, 4),
                    "real_rate": np.clip((rate - cpi) * 30 * k, -4, 4),
                    "cpi_26w": np.clip(back(cpi, 130) * 50 * k, -4, 4), **world}
    return out


# ---------------------------------------------------------------------------- the panel


def covariances(R: np.ndarray) -> np.ndarray:
    """Annual covariance of the last WINDOW weeks for each week, over the weeks both assets have; the correlations are
    shrunk to zero by CORR_SHRINK; NaN until MIN_WEEKS."""
    W, N = R.shape
    ok = np.isfinite(R)
    z = np.where(ok, R, 0.0)
    out = np.full((W, N, N), np.nan, np.float32)
    for t in range(MIN_WEEKS, W):
        a = max(0, t - WINDOW + 1)
        m, x = ok[a:t + 1].astype(float), z[a:t + 1]
        n = m.T @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            sxy, sx = (x.T @ x) / n, (x.T @ m) / n  # sx[i, j]: the mean of i over the weeks of both
            cov = sxy - sx * sx.T
            sd = np.sqrt(np.diag(cov))
            corr = np.clip(cov / np.sqrt((x.T ** 2 @ m) / n - sx ** 2) / np.sqrt((x.T ** 2 @ m) / n - sx ** 2).T, -1, 1)
        corr = np.where(n >= MIN_WEEKS, corr, np.nan)
        corr = corr * (1 - CORR_SHRINK)
        np.fill_diagonal(corr, np.where(np.diag(n) >= MIN_WEEKS, 1.0, np.nan))
        out[t] = corr * sd[:, None] * sd[None, :] * WEEKS
    return out


def base_weights(cov: np.ndarray, target: float = TARGET_VOL) -> np.ndarray:
    """Equal risk contributions, scaled to the target volatility without borrowing."""
    w = budget_weights(cov, np.ones(len(cov)))
    w = w * target / math.sqrt(float(w @ cov @ w))
    return w / max(1.0, w.sum())


def floaters() -> tuple[list[str], np.ndarray] | None:
    """The index of ОФЗ-ПК before the coupon tax (bonds.py), on its weekly sessions."""
    from .. import bonds
    s = bonds.build()
    r = s.returns["ofz_float"]
    ok = np.flatnonzero(np.isfinite(r))
    if not len(ok):
        return None
    a = ok[0]
    return s.dates[a - 1:], np.cumprod(1 + np.r_[0.0, np.nan_to_num(r[a:])])


def build(progress=None) -> Panel:
    say = progress or (lambda *_: None)
    today = date.today()
    last = today - timedelta(days=(today.weekday() - 4) % 7 or 7)  # the last Friday behind us
    days = business_days(START, last.isoformat())
    notes: list[str] = []
    rates = {"USD": usd_rate(days), "RUB": rub_rate(days)}
    ids, cls, cur, country, E = [], [], [], [], []

    def add(i: str, c: str, currency: str, where: str, e: np.ndarray) -> None:
        ids.append(i), cls.append(CLASSES.index(c)), cur.append(currency), country.append(where), E.append(e)

    say("мировые фонды")
    for code, c, where in WORLD:
        if code == "GLD":
            s = gold_usd()
        else:
            x = sources.load(f"yahoo:{code}")
            s = (x.dates, x.values)
        add(code, c, "USD", where, excess(days, on_days(s, days), rates["USD"]))
    by = dict(zip(ids, E))
    for key, members in WORLD_TRENDS:
        add(key, "trend", "USD", "ALL", trend_index(days, np.column_stack([by[m] for m in members]),
                                                    [AssetSpec(id=m, go=0.10) for m in members], Params(), 1))
    say("российские блоки")
    usd, cny = on_days(dollar_rub(), days), on_days(yuan_rub(), days)
    ru = {"ru:usd": usd, "ru:cny": cny, "ru:gold": on_days(gold_usd(), days) * usd}
    for key, sid in (("ru:equity", "MCFTR"), ("ru:ofz", "RGBITR")):
        x = sources.load(f"moex:index:{sid}")
        ru[key] = on_days((x.dates, x.values), days)
    a, b = sources.load("moex:index:RUCBITR"), sources.load("moex:index:RUCBTRNS")
    ru["ru:corp"] = on_days(splice((a.dates, a.values), (b.dates, b.values), "2019-01-03"), days)
    try:
        fl = floaters()
        if fl:
            ru["ru:float"] = on_days(fl, days)
    except Exception as e:  # noqa: BLE001 - the bond market did not load: the book without the floaters
        notes.append(f"флоатеры не построены ({e})")
    # the trend book holds futures: the yuan's long pays RUONIA - 2.5% (presets.MAIN_BOOK)
    main = next(p for p in PRESETS if p["key"] == "main")
    specs = [AssetSpec.from_dict(x) for x in main["assets"]]
    legs = []
    for key, sp in zip(("ru:cny", "ru:gold", "ru:equity", "ru:ofz"), specs):
        e = excess(days, ru[key], rates["RUB"] + sp.carry_offset)
        legs.append(np.where(np.array(days) >= main["history_from"], e, np.nan))
    tr = trend_index(days, np.column_stack(legs), specs, Params.from_dict(main["params"]), main["control"])
    for key in RUSSIA + RUSSIA_EXTRA:
        if key == "ru:trend":
            add(key, RU_CLASS[key], "RUB", "RUS", tr)
        elif key in ru:
            add(key, RU_CLASS[key], "RUB", "RUS", excess(days, ru[key], rates["RUB"]))
    M = np.column_stack(E)
    say("признаки")
    market = np.array([ids.index("ru:equity" if c == "RUB" else "SPY") for c in cur])
    pf, ln60 = price_features(M, market)
    mf = macro_features(days, rates)
    gf = {c: macro.geopolitics(days, c) for c in set(country)}
    T, N = M.shape
    pf["rub"] = np.broadcast_to(np.array([c == "RUB" for c in cur], float), M.shape)
    daily = []
    for name in PRICE:
        daily.append(pf[name])
    for name in MACRO:
        daily.append(np.column_stack([mf[c][name] for c in cur]))
    for name in GEO:
        daily.append(np.column_stack([gf[c][name] for c in country]))
    fridays = np.array([i for i, d in enumerate(days) if date.fromisoformat(d).weekday() == 4])
    fridays = fridays[fridays >= LAG]
    X = np.stack([f[fridays - LAG] for f in daily], axis=2).astype(np.float32)
    P = M[fridays]
    W = len(fridays)
    R = np.full((W, N), np.nan)
    R[1:] = P[1:] / P[:-1] - 1
    lnM = np.log(M)
    dr = np.full((T, N), np.nan)
    dr[1:] = lnM[1:] - lnM[:-1]
    V = np.full((W, N), np.nan)
    for k in range(W - HORIZON):
        V[k] = 0.5 * np.log(np.mean(dr[fridays[k] + 1:fridays[k + HORIZON] + 1] ** 2, axis=0) * 261 + 1e-8)
    say("ковариации")
    C = covariances(R)
    ords = np.array([date.fromisoformat(days[i]).toordinal() for i in fridays])
    rr = rates["RUB"]
    cash = np.zeros(W)
    for k in range(1, W):
        seg = slice(fridays[k - 1], fridays[k])
        gap = np.diff([date.fromisoformat(days[i]).toordinal() for i in range(fridays[k - 1], fridays[k] + 1)])
        cash[k] = float(np.prod(1 + rr[seg] * gap / 365) - 1)
    assert (np.diff(ords) == 7).all()
    return Panel(ids=ids, cls=np.array(cls), weeks=[days[i] for i in fridays], R=R, X=X, names=PRICE + MACRO + GEO, C=C,
                 V=V, E60=ln60[fridays - LAG], cash=cash, notes=notes)


# ---------------------------------------------------------------------------- the disk copy


def _path():
    from ..store import data_dir
    return data_dir() / "neural-panel-v1.npz"


def load(rebuild: bool = False, progress=None) -> Panel:
    """The panel from disk; built when there is none or on request (the tests compare like with like on one copy)."""
    path = _path()
    if path.exists() and not rebuild:
        z = np.load(path, allow_pickle=False)
        return Panel(ids=z["ids"].tolist(), cls=z["cls"], weeks=z["weeks"].tolist(), R=z["R"], X=z["X"],
                     names=z["names"].tolist(), C=z["C"], V=z["V"], E60=z["E60"], cash=z["cash"], notes=z["notes"].tolist())
    p = build(progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.array(p.ids), cls=p.cls, weeks=np.array(p.weeks), R=p.R, X=p.X, names=np.array(p.names),
                        C=p.C, V=p.V, E60=p.E60, cash=p.cash, notes=np.array(p.notes or [""]))
    return p
