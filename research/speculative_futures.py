"""Speculative futures (2026-11-28): can a leveraged book of MOEX futures the trade bot does not trade make 5 000 -
10 000 roubles a month on 100 000? Four rules, their parameters set before any test (the bot's, the turtles'):

* always    - the bot's trend rule (rule.py, window 20 days): always in the market by the trend's strength;
* strong    - only a strong trend: in when the 20- and 60-day trends agree and their mean strength is at least ENTER,
              out when it falls below EXIT or turns; a full position meanwhile;
* turtle55  - the turtles' system 2: in on a 55-day high (low), out on a 20-day low (high);
* turtle20  - system 1: 20-day breakout, 10-day exit.

Every position is sized by volatility like the bot's (a full position: annual volatility = RISK of the capital), costs
0.06% of the notional a side, no drawdown control and no margin cap - leverage is a scale applied afterwards. For each
rule: the returns at that scale, how much leverage a mean of 5% and 10% a month needs, and what that leverage does - the
drawdowns, the share of losing months, the exchange's margin (GO) it takes, the chance of losing half (bootstrap of
months). Then today's contract values against 100 000 roubles.

    .venv/bin/python research/speculative_futures.py
"""
from __future__ import annotations

import math
import sys
from datetime import date

import numpy as np

from ram.assets import AssetSpec, build
from ram.net import fetch_json
from ram.rule import CONTROLS, Params, Signal, signal, simulate

FROM = "2010-01-01"
RISK = 0.10  # per asset at scale 1
ENTER, EXIT = 0.8, 0.3
CAPITAL = 100_000.0
TARGETS = (0.05, 0.10)  # a month's mean, share of the capital
GO_LIMIT = 0.8  # a broker asks for more money when the margin passes the capital; keep a fifth spare
UNIVERSE = [  # code, title, GO (share of the notional, roughly today's)
    ("BR", "нефть Brent", 0.15), ("NG", "газ Henry Hub", 0.25), ("GOLD", "золото ($)", 0.10), ("SILV", "серебро", 0.12),
    ("PLD", "палладий", 0.15), ("PLT", "платина", 0.15), ("SUGR", "сахар", 0.10), ("WHEAT", "пшеница", 0.10),
    ("ED", "евро/доллар", 0.05), ("Si", "доллар/рубль", 0.08), ("RTS", "индекс РТС", 0.15),
    ("SPYF", "S&P 500", 0.15), ("NASD", "Nasdaq 100", 0.15),
]  # no single-stock futures: their stitches jump where MOEX changed the quotation unit (SNGR x17 on 2022-01-03, VTBR
# and LKOH on 2021-03-15), and they move with the index the bot already trades


VOL_FLOOR = 0.08  # a stale stretch of a thin contract has near zero volatility: the size never comes from less


def basket():
    return build([AssetSpec.from_dict({"id": f"moex:cont:{c}", "label": t, "go": go, "vol_floor": VOL_FLOOR})
                  for c, t, go in UNIVERSE], FROM)


def strengths(b, lookbacks) -> tuple[np.ndarray, Signal]:
    s = signal(b, Params(risk=RISK, lookbacks=tuple(lookbacks)))
    return s.strength, s


def held_signal(base: Signal, direction: np.ndarray) -> Signal:
    """A full position in `direction` (-1, 0, 1) on the bot's size."""
    target = np.where(base.ok, direction * base.size, 0.0)
    return Signal(ok=base.ok, size=base.size, strength=direction.astype(float), target=target, scale=base.scale, vol=base.vol)


def strong(b) -> Signal:
    s20, base = strengths(b, [20])
    s60, _ = strengths(b, [60])
    T, N = s20.shape
    pos = np.zeros((T, N))
    cur = np.zeros(N)
    for i in range(T):
        a, c = np.nan_to_num(s20[i]), np.nan_to_num(s60[i])
        m = (a + c) / 2
        enter = (np.sign(a) == np.sign(c)) & (np.abs(m) >= ENTER)
        out = (np.abs(m) < EXIT) | (np.sign(m) != cur)
        cur = np.where(cur == 0, np.where(enter, np.sign(m), 0), np.where(out, np.where(enter, np.sign(m), 0), cur))
        pos[i] = cur
    return held_signal(base, pos)


def turtle(b, entry: int, exit_: int) -> Signal:
    _, base = strengths(b, [20])
    E = b.E
    T, N = E.shape
    pos = np.zeros((T, N))
    cur = np.zeros(N)
    for i in range(entry, T):
        hi_e, lo_e = np.nanmax(E[i - entry:i], axis=0), np.nanmin(E[i - entry:i], axis=0)
        hi_x, lo_x = np.nanmax(E[i - exit_:i], axis=0), np.nanmin(E[i - exit_:i], axis=0)
        x = E[i]
        ok = np.isfinite(x) & np.isfinite(hi_e)
        long_in, short_in = ok & (x > hi_e), ok & (x < lo_e)
        cur = np.where((cur > 0) & ok & (x < lo_x), 0, cur)
        cur = np.where((cur < 0) & ok & (x > hi_x), 0, cur)
        cur = np.where(long_in, 1, np.where(short_in, -1, cur))
        cur = np.where(np.isfinite(x), cur, 0)
        pos[i] = cur
    return held_signal(base, pos)


def run(b, sig: Signal, band: float) -> dict:
    """The bot's band for its own rule; a held full position moves only on the rule's in and out (band 0)."""
    p = Params(risk=RISK, lookbacks=(20,), band=band, margin_cap=0.0, cbr_scale=1.0)
    r = simulate(b, p, CONTROLS[0], sig, margin=False)
    go = np.array([s.go for s in b.specs])
    return {"x": r.x, "pos": r.pos, "go": np.abs(r.pos) @ go, "gross": np.abs(r.pos).sum(axis=1),
            "trades": float((np.abs(np.diff(np.sign(r.pos), axis=0)) > 0).sum())}


def months(dates: list[str], x: np.ndarray) -> tuple[list[str], np.ndarray]:
    keys = [d[:7] for d in dates]
    out: dict[str, float] = {}
    for k, v in zip(keys, x):
        out[k] = (1 + out.get(k, 0.0)) * (1 + v) - 1
    ks = sorted(out)
    return ks, np.array([out[k] for k in ks])


def scaled(x: np.ndarray, k: float) -> dict:
    eq = np.cumprod(1 + k * x)
    dd = 1 - eq / np.maximum.accumulate(eq)
    return {"cagr": float(eq[-1] ** (252 / len(x)) - 1), "dd": float(dd.max())}


def bootstrap_half(m: np.ndarray, k: float, years: int = 5, n: int = 4000, seed: int = 7) -> tuple[float, float]:
    """(the chance the capital halves at some point within `years`, the median of the end capital) - months drawn
    with replacement in blocks of three."""
    rng = np.random.default_rng(seed)
    H = 12 * years
    half, ends = 0, []
    for _ in range(n):
        path = []
        while len(path) < H:
            s = rng.integers(0, len(m) - 3)
            path.extend(m[s:s + 3])
        eq = np.cumprod(1 + k * np.array(path[:H]))
        half += bool((eq <= 0.5).any() or (eq <= 0).any())
        ends.append(max(eq[-1], 0.0))
    return half / n, float(np.median(ends))


def specs_today() -> dict[str, dict]:
    """Today's nearest contract of every code: its value in roubles and the exchange's margin (ISS FORTS)."""
    j = fetch_json("https://iss.moex.com/iss/engines/futures/markets/forts/securities.json?iss.meta=off&iss.only=securities"
                   "&securities.columns=SECID,ASSETCODE,LASTTRADEDATE,MINSTEP,STEPPRICE,PREVSETTLEPRICE,INITIALMARGIN")
    rows = [dict(zip(j["securities"]["columns"], r)) for r in j["securities"]["data"]]
    today = date.today().isoformat()
    out = {}
    for code, _, _ in UNIVERSE:
        live = [r for r in rows if r["ASSETCODE"] == code and (r["LASTTRADEDATE"] or "") > today and r["PREVSETTLEPRICE"]]
        if not live:
            continue
        r = min(live, key=lambda x: x["LASTTRADEDATE"])
        value = r["PREVSETTLEPRICE"] / r["MINSTEP"] * r["STEPPRICE"]
        out[code] = {"secid": r["SECID"], "value": value, "go": r["INITIALMARGIN"]}
    return out


def integer_book(b, sig: Signal, specs: dict[str, dict], scale: float, i0: int, capital: float = CAPITAL) -> dict:
    """The rule on a fixed `capital` (the month's profit taken out, a loss topped up) in whole contracts: today's
    contract value and margin scaled back by the market's price, a position changed only when the target is half a
    contract away, all positions cut when the margin would pass GO_LIMIT of the capital. Roubles a day."""
    codes = [c for c, _, _ in UNIVERSE]
    T, N = b.E.shape
    last = np.array([b.E[np.flatnonzero(np.isfinite(b.E[:, j]))[-1], j] if np.isfinite(b.E[:, j]).any() else np.nan
                     for j in range(N)])
    v0 = np.array([specs.get(c, {}).get("value", np.nan) for c in codes])
    g0 = np.array([specs.get(c, {}).get("go", np.nan) for c in codes])
    held = np.zeros(N)
    pnl = np.zeros(T)
    go_used = np.zeros(T)
    traded = np.zeros(N, bool)
    R = np.nan_to_num(b.R)
    for i in range(i0, T - 1):
        ratio = b.E[i] / last
        value = v0 * ratio
        margin = g0 * ratio
        ok = np.isfinite(value) & sig.ok[i]
        want_rub = np.where(ok, sig.target[i] * scale * capital, 0.0)
        want = np.where(ok & (value > 0), want_rub / np.where(value > 0, value, 1), 0.0)
        new = np.where(np.abs(want - held) >= 0.5, np.round(want), held)
        new = np.where(ok, new, 0.0)
        used = float(np.nansum(np.abs(new) * margin))
        if used > GO_LIMIT * capital:  # cut the largest ones first by a contract until it fits
            order = np.argsort(-np.nan_to_num(np.abs(new) * margin))
            for j in order:
                while used > GO_LIMIT * capital and abs(new[j]) > 0:
                    new[j] -= np.sign(new[j])
                    used -= margin[j]
        cost = float(np.nansum(np.abs(new - held) * value)) * 0.0006
        pnl[i + 1] = float(np.nansum(new * value * R[i + 1])) - cost
        go_used[i + 1] = used / capital
        traded |= new != 0
        held = new
    return {"pnl": pnl[i0:], "go": go_used[i0:], "markets": [c for c, t in zip(codes, traded) if t]}


def main() -> int:
    b = basket()
    print(f"Рынков: {b.n}, с {b.dates[0]} по {b.dates[-1]}; дней в году {b.ppy:.0f}")
    for w in b.warnings:
        print("  !", w)
    rules = {"always": ("всегда в рынке (правило бота, окно 20)", signal(b, Params(risk=RISK, lookbacks=(20,)))),
             "strong": (f"только сильный тренд (вход ≥{ENTER}, выход <{EXIT})", strong(b)),
             "turtle55": ("пробой 55 дней, выход 20", turtle(b, 55, 20)),
             "turtle20": ("пробой 20 дней, выход 10", turtle(b, 20, 10))}
    res = {k: run(b, s, 0.25 if k == "always" else 0.0) for k, (_, s) in rules.items()}
    i0 = next(i for i, d in enumerate(b.dates) if d >= "2011-01-01")
    days = b.dates[i0:]
    yrs = len(days) / b.ppy
    print(f"\nНа масштабе 1 (риск {RISK:.0%} на рынок), {days[0]}..{days[-1]}:")
    print(f"  {'правило':46}{'в год':>7}{'вол.':>7}{'Шарп':>6}{'просадка':>9}{'мес. ср.':>9}{'в рынке':>8}{'сделок/г':>9}{'брутто':>7}")
    table = {}
    for k, (title, _) in rules.items():
        x = res[k]["x"][i0:]
        mk, m = months(days, x)
        mean_d, sd_d = x.mean(), x.std()
        sharpe = mean_d / sd_d * math.sqrt(b.ppy)
        sc = scaled(x, 1.0)
        inmkt = float((res[k]["gross"][i0:] > 0).mean())
        table[k] = {"x": x, "m": m, "mk": mk, "mean_m": float(m.mean()), "sharpe": sharpe, "mu": mean_d, "var": sd_d ** 2}
        print(f"  {title:46}{sc['cagr']:7.1%}{sd_d * math.sqrt(b.ppy):7.1%}{sharpe:6.2f}{sc['dd']:9.1%}{m.mean():9.2%}"
              f"{inmkt:8.0%}{res[k]['trades'] / yrs / b.n:9.1f}{res[k]['gross'][i0:].mean():7.2f}")
    print("  (сделок/г — входов и разворотов на один рынок в год; брутто — средняя сумма |позиций| в долях капитала)")

    print("\nСколько нужно плеча для 5 000 и 10 000 ₽ в месяц со 100 000 ₽ (средний месяц) и что оно делает:")
    for k, (title, _) in rules.items():
        t = table[k]
        kelly = t["mu"] / t["var"]
        print(f"\n  {title}: Келли — масштаб {kelly:.1f}")
        for target in TARGETS:
            lev = target / t["mean_m"] if t["mean_m"] > 0 else math.inf
            if not math.isfinite(lev) or lev <= 0:
                print(f"    {target:.0%} в месяц: недостижимо (средний месяц не положительный)")
                continue
            sc = scaled(t["x"], lev)
            mm = lev * t["m"]
            go = res[k]["go"][i0:] * lev
            gross = res[k]["gross"][i0:] * lev
            half, med = bootstrap_half(t["m"], lev)
            print(f"    {target:.0%} в месяц: масштаб {lev:.1f} (риск {RISK * lev:.0%} на рынок; {lev / kelly:.1f} Келли); "
                  f"в год {sc['cagr']:+.0%}, просадка {sc['dd']:.0%}; месяцев в минусе {(mm < 0).mean():.0%}, "
                  f"не меньше цели {(mm >= target).mean():.0%}; худший месяц {mm.min():+.0%}; "
                  f"ГО в среднем {go.mean():.0%}, максимум {go.max():.0%} капитала (позиции до {gross.max():.1f} капитала); "
                  f"за 5 лет половина капитала теряется в {half:.0%} путей, медиана конца ×{med:.1f}")
        # the scale the margin allows
        go_max = np.percentile(res[k]["go"][i0:], 99)
        lim = GO_LIMIT / go_max if go_max > 0 else math.inf
        print(f"    ГО ограничивает масштаб ~{lim:.1f} (99% дней ГО ≤ {GO_LIMIT:.0%} капитала): тогда в среднем "
              f"{lim * t['mean_m']:.1%} в месяц ≈ {lim * t['mean_m'] * CAPITAL:,.0f} ₽")

    print("\nПо годам на масштабе 1:")
    years = sorted({d[:4] for d in days})
    print("  год  " + "".join(f"{k:>10}" for k in rules))
    for y in years:
        row = []
        for k in rules:
            x = table[k]["x"][[d[:4] == y for d in days]]
            row.append(float(np.prod(1 + x) - 1))
        print(f"  {y} " + "".join(f"{v:+10.1%}" for v in row))

    print("\nКаждый рынок отдельно, правило «только сильный тренд», масштаб 1 (вклад в год, доля капитала):")
    r = simulate(b, Params(risk=RISK, band=0.0, margin_cap=0.0, cbr_scale=1.0), CONTROLS[0], rules["strong"][1], margin=False)
    for j, (c, t, _) in enumerate(UNIVERSE):
        pj = r.pnl[i0:, j]
        live = np.isfinite(b.R[i0:, j]).sum() / b.ppy
        print(f"  {c:6}{t:18}{pj.sum() / max(live, 0.5):+8.1%} в год (торгуется {live:4.1f} г.)")

    try:
        sp = specs_today()
    except Exception as e:  # noqa: BLE001
        print(f"\nКонтракты сегодня не загрузились: {e}")
        return 0
    print(f"\nСчёт {CAPITAL:,.0f} ₽ целыми контрактами, прибыль месяца снимается (убыток докладывается), ГО ≤ {GO_LIMIT:.0%}:")
    print(f"  {'правило':46}{'масштаб':>8}{'₽ в мес.':>10}{'мес. ≥5000':>11}{'мес. в минусе':>14}{'худший мес.':>12}"
          f"{'худшая серия':>13}{'лучший год':>11}{'худший год':>11}  рынки")
    for k, (title, sg) in rules.items():
        for scale in (1.0, 1.5, 2.0):
            ib = integer_book(b, sg, sp, scale, i0)
            mk, _ = months(days, np.zeros(len(days)))
            by_m: dict[str, float] = {}
            for d, v in zip(days, ib["pnl"]):
                by_m[d[:7]] = by_m.get(d[:7], 0.0) + v
            mv = np.array([by_m[m_] for m_ in sorted(by_m)])
            cum = np.cumsum(ib["pnl"])
            dd = float((np.maximum.accumulate(cum) - cum).max())
            by_y: dict[str, float] = {}
            for d, v in zip(days, ib["pnl"]):
                by_y[d[:4]] = by_y.get(d[:4], 0.0) + v
            print(f"  {title[:46]:46}{scale:8.1f}{mv.mean():10,.0f}{(mv >= 5000).mean():11.0%}{(mv < 0).mean():14.0%}"
                  f"{mv.min():12,.0f}{-dd:13,.0f}{max(by_y.values()):11,.0f}{min(by_y.values()):11,.0f}  "
                  f"{len(ib['markets'])}: {','.join(ib['markets'])}")
            if k == "turtle20" and scale == 1.0:
                print("    по годам: " + ", ".join(f"{y} {v:+,.0f}" for y, v in sorted(by_y.items())))
    print(f"\nКонтракты сегодня против {CAPITAL:,.0f} ₽: полная позиция при риске 10% на рынок = 10% / волатильность рынка")
    s_today = signal(b, Params(risk=0.10))
    for j, (c, t, _) in enumerate(UNIVERSE):
        if c not in sp:
            continue
        full = float(np.nan_to_num(s_today.size[-1, j])) * CAPITAL
        v = sp[c]["value"]
        print(f"  {c:6}{t:18}контракт {sp[c]['secid']:8}{v:>12,.0f} ₽, ГО {sp[c]['go']:>9,.0f} ₽; полная позиция {full:>10,.0f} ₽ "
              f"= {full / v:4.1f} контракта")
    return 0


if __name__ == "__main__":
    sys.exit(main())
