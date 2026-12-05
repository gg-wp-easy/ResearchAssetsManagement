"""More markets in the trade bot's trend book (2026-11-28): which of the MOEX futures of research/speculative_futures.py
improve the bot's own book (yuan, gold in roubles, the MOEX index, OFZ: «Основной с защитой», main_guard) rather than
just add risk, and from what amount each fits in whole contracts (MOEX's mini contracts: BRM, NGM, SILVM, PLTM, PLDM).

Fixed before the test:
* the bot's rule as it trades (window 20, size by the trend's strength, shorts of the yuan and gold at most half,
  drawdown control from 10% to 35%, GO at most half the capital, 0.06% a side);
* the groups by what moves them, not by their results: energy (BR, NG), metals (SILV, PLT, PLD), grain and sugar
  (WHEAT, SUGR), US indices (SPYF, NASD), euro/dollar (ED), and the doubles of the bot's markets (Si, RTS, GOLD);
* a larger book is compared at the base book's volatility (the risk of a market cut so the whole book swings alike):
  a market helps only when the same risk earns more; t of the daily difference by weeks.

    .venv/bin/python research/trend_extension.py
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
from nk_research.metrics import perf, weekly_t

from ram.assets import AssetSpec, Basket, build
from ram.net import fetch_json
from ram.presets import PRESETS
from ram.rule import CONTROLS, Params, simulate

START = "2011-01-03"
RISK = 0.10  # per market in the base book (the lab's main_guard; the bot's /risk is 7.5% today)
CONTROL = CONTROLS[7]  # from 10%: linear to 35%, floor 0.25 (main_guard)
VOL_FLOOR = 0.08
BOT_RISK = 0.075
CAPITALS = (100_000, 200_000, 300_000, 500_000)
BASE_CODES = ["CNYRUBTOM", "GLDRUBTOM", "IMOEX", "RGBI"]  # ISS asset codes of CNYRUBF, GLDRUBF, IMOEXF, RB
CANDIDATES = [  # FORTS code (the history), title, GO share, the asset code the bot would trade (a mini when there is
    #             one), the bot's root or ticker, group
    ("BR", "нефть Brent", 0.15, "BRM", "BM", "энергия"),
    ("NG", "газ Henry Hub", 0.25, "NGM", "NR", "энергия"),
    ("SILV", "серебро", 0.12, "SILVM", "S1", "металлы"),
    ("PLT", "платина", 0.15, "PLTM", "LT", "металлы"),
    ("PLD", "палладий", 0.15, "PLDM", "LD", "металлы"),
    ("WHEAT", "пшеница", 0.10, "WHEAT", "W4", "зерно и сахар"),
    ("SUGR", "сахар", 0.10, "SUGR", "SA", "зерно и сахар"),
    ("SPYF", "S&P 500", 0.15, "SPYF", "SF", "индексы США"),
    ("NASD", "Nasdaq 100", 0.15, "NASD", "NA", "индексы США"),
    ("ED", "евро/доллар", 0.05, "ED", "ED", "евро/доллар"),
    ("Si", "доллар/рубль", 0.08, "USDM", "UM", "дубли"),
    ("RTS", "индекс РТС", 0.15, "RTSM", "RM", "дубли"),
    ("GOLD", "золото ($)", 0.10, "GOLDM", "GN", "дубли"),
]
GROUPS = ["энергия", "металлы", "зерно и сахар", "индексы США", "евро/доллар", "дубли"]
NOT_DOUBLES = [g for g in GROUPS if g != "дубли"]


def basket() -> Basket:
    base = next(p for p in PRESETS if p["key"] == "main_guard")["assets"]
    cands = [{"id": f"moex:cont:{c}", "label": t, "go": go, "vol_floor": VOL_FLOOR} for c, t, go, *_ in CANDIDATES]
    return build([AssetSpec.from_dict(a) for a in base + cands], "2004-12-01")


def sub(b: Basket, cols: list[int]) -> Basket:
    return replace(b, specs=[b.specs[j] for j in cols], labels=[b.labels[j] for j in cols],
                   names=[b.names[j] for j in cols], E=b.E[:, cols], R=b.R[:, cols], P=b.P[:, cols],
                   alive=b.alive[:, cols], info=[b.info[j] for j in cols] if b.info else [])


def book(b: Basket, risk: float, control=CONTROL, margin: bool = True):
    return simulate(b, Params(risk=risk, lookbacks=(20,)), control, margin=margin)


def at_base_vol(b: Basket, s0: int, vol: float) -> tuple[float, object]:
    """The per-market risk that makes the book (no drawdown control) swing like the base book, and its run with it."""
    risk = RISK
    for _ in range(3):  # the GO cap makes the volatility not quite linear in the risk
        x = book(b, risk, CONTROLS[0]).x[s0:]
        risk *= vol / (x.std() * np.sqrt(b.ppy))
    return risk, book(b, risk)


def row(name: str, x: np.ndarray, days: list[str], ppy: float, base: np.ndarray | None = None, extra: str = "") -> str:
    s = perf(x, days, ppy)
    out = f"  {name:34}{s['cagr']:+7.1%}{s['vol']:7.1%}{s['sharpe']:7.2f}{s['dd']:8.1%}{s['worst_year']:+9.1%}"
    if base is not None:
        out += f"   {(x - base).mean() * ppy:+5.1%} в год, t {weekly_t(days, x - base):+.1f}"
    return out + extra


HEAD = f"  {'':34}{'в год':>7}{'волат.':>7}{'Шарп':>7}{'просад.':>8}{'худш.год':>9}"


def specs_today(codes: list[str]) -> dict[str, dict]:
    j = fetch_json("https://iss.moex.com/iss/engines/futures/markets/forts/securities.json?iss.meta=off&iss.only=securities"
                   "&securities.columns=SECID,ASSETCODE,LASTTRADEDATE,MINSTEP,STEPPRICE,PREVSETTLEPRICE,INITIALMARGIN")
    rows = [dict(zip(j["securities"]["columns"], r)) for r in j["securities"]["data"]]
    today = date.today().isoformat()
    out = {}
    for code in codes:
        live = [r for r in rows if r["ASSETCODE"] == code and (r["LASTTRADEDATE"] or "") > today and r["PREVSETTLEPRICE"]]
        if live:
            r = min(live, key=lambda x: x["LASTTRADEDATE"])
            out[code] = {"secid": r["SECID"], "value": r["PREVSETTLEPRICE"] / r["MINSTEP"] * r["STEPPRICE"],
                         "go": r["INITIALMARGIN"]}
    return out


def whole(b: Basket, pos: np.ndarray, values: np.ndarray, margins: np.ndarray, s0: int, capital: float) -> dict:
    """The run's positions (share of the capital) on a fixed `capital` in whole contracts: today's value of a contract
    scaled back by the market's price, a position changed only when it is half a contract off. Roubles a day."""
    T, N = pos.shape
    last = np.array([b.P[np.flatnonzero(np.isfinite(b.P[:, j]))[-1], j] for j in range(N)])
    R = np.nan_to_num(b.R)
    held = np.zeros(N)
    pnl = np.zeros(T)
    days_in = np.zeros(N)
    go = np.zeros(T)
    for i in range(s0, T - 1):
        value = values * b.P[i] / last
        ok = np.isfinite(value) & (value > 0)
        want = np.where(ok, pos[i + 1] * capital / np.where(ok, value, 1.0), 0.0)
        new = np.where(np.abs(want - held) >= 0.5, np.round(want), held)
        new = np.where(ok, new, 0.0)
        cost = float(np.nansum(np.abs(new - held) * np.where(ok, value, 0.0))) * 0.0006
        pnl[i + 1] = float(np.nansum(new * np.where(ok, value, 0.0) * R[i + 1])) - cost
        days_in += new != 0
        go[i + 1] = float(np.nansum(np.abs(new) * margins * b.P[i] / last))
        held = new
    return {"pnl": pnl[s0:], "share_in": days_in / max(T - 1 - s0, 1), "go": go[s0:]}


INT_HEAD = (f"  {'сумма':>9} {'счёт':22}{'₽/мес':>8}{'Шарп':>6}{'мес.<0':>7}{'мес.≥5000':>10}{'худший год':>12}"
            f"{'худшая полоса':>15}{'ГО ср.':>8}  новые рынки в позиции (доля дней)")


def contract_values(b: Basket, sp: dict[str, dict]) -> np.ndarray:
    codes = BASE_CODES + [next(cd[3] for cd in CANDIDATES if f"moex:cont:{cd[0]}" == s.id) for s in b.specs[4:]]
    return np.array([sp.get(c, {}).get("value", np.nan) for c in codes]), np.array([sp.get(c, {}).get("go", np.nan) for c in codes])


def integer_row(cap: str, label: str, b: Basket, run, sp: dict, s0: int, days: list[str], ppy: float, C: float,
                show: bool = False) -> str:
    values, margins = contract_values(b, sp)
    w = whole(b, run.pos, values, margins, s0, C)
    m = monthly(days, w["pnl"])
    sh = w["pnl"].mean() / w["pnl"].std() * np.sqrt(ppy) if w["pnl"].std() > 0 else 0.0
    cum = np.cumsum(m)
    streak = float((cum - np.maximum.accumulate(cum)).min())
    ys: dict[str, float] = {}
    for d, v in zip(days, w["pnl"]):
        ys[d[:4]] = ys.get(d[:4], 0.0) + v
    share = ", ".join(f"{b.labels[j]} {w['share_in'][j]:.0%}" for j in range(4, b.n)) if show else ""
    return (f"  {cap:>9} {label:22}{m.mean():8,.0f}{sh:6.2f}{(m < 0).mean():7.0%}{(m >= 5000).mean():10.0%}"
            f"{min(ys.values()):12,.0f}{streak:15,.0f}{w['go'].mean() / C:8.0%}  {share}")


def monthly(days: list[str], pnl: np.ndarray) -> np.ndarray:
    out: dict[str, float] = {}
    for d, v in zip(days, pnl):
        out[d[:7]] = out.get(d[:7], 0.0) + v
    return np.array([out[k] for k in sorted(out)])


def main() -> int:
    b = basket()
    nb = 4
    s0 = b.index_of(START)
    days, ppy = b.dates[s0:], b.ppy
    for w in b.warnings:
        print("  !", w)
    base_b = sub(b, list(range(nb)))
    base = book(base_b, RISK)
    xb = base.x[s0:]
    vol_b = book(base_b, RISK, CONTROLS[0]).x[s0:].std() * np.sqrt(ppy)
    print(f"Основной счёт бота и рынки-кандидаты: {days[0]}..{days[-1]}, {len(days) / ppy:.1f} лет; правило бота, "
          f"риск {RISK:.0%} на рынок, контроль просадки с 10% до 35%, ГО до 50%")

    print("\n1. Каждый рынок отдельно (правило бота, риск 10%, без контроля и предела ГО) и связь с основным счётом")
    alone = simulate(b, Params(risk=RISK, lookbacks=(20,)), CONTROLS[0], margin=False).pnl
    print(f"  {'рынок':24}{'с':>12}{'лет':>5}{'Шарп':>7}{'в год':>7}{'корр. с основным':>18}")
    for j, (c, t, *_rest) in enumerate(CANDIDATES):
        k = nb + j
        first = int(np.flatnonzero(b.alive[:, k])[0])
        i0 = max(first + 60, s0)
        x = alone[i0:, k]
        sh = x.mean() / x.std() * np.sqrt(ppy) if x.std() > 0 else 0.0
        corr = np.corrcoef(x, base.x[i0:])[0, 1]
        print(f"  {t + ' (' + c + ')':24}{b.dates[first]:>12}{(len(x)) / ppy:5.1f}{sh:7.2f}{x.mean() * ppy:+7.1%}{corr:18.2f}")

    print(f"\n2. Основной счёт плюс один рынок, при той же волатильности, что у основного ({vol_b:.1%} без контроля)")
    print(HEAD + "   прибавка")
    print(row("основной (4 рынка)", xb, days, ppy))
    for j, (c, t, *_rest) in enumerate(CANDIDATES):
        risk, r = at_base_vol(sub(b, list(range(nb)) + [nb + j]), s0, vol_b)
        print(row(f"+ {t}", r.x[s0:], days, ppy, xb, f"   риск {risk:.1%}"))

    print("\n3. Группы рынков (заданы заранее по тому, что их двигает), при той же волатильности")
    print(HEAD + "   прибавка")
    print(row("основной (4 рынка)", xb, days, ppy))
    runs = {}
    for name, groups in [*((g, [g]) for g in GROUPS), ("все, кроме дублей", NOT_DOUBLES), ("все 13", GROUPS)]:
        cols = list(range(nb)) + [nb + j for j, cd in enumerate(CANDIDATES) if cd[5] in groups]
        risk, r = at_base_vol(sub(b, cols), s0, vol_b)
        runs[name] = (cols, risk, r)
        print(row(f"+ {name}", r.x[s0:], days, ppy, xb, f"   риск {risk:.1%}, рынков {len(cols)}"))

    print("\n   По годам: основной и «все, кроме дублей» при той же волатильности")
    cols, risk, r = runs["все, кроме дублей"]
    years = sorted({d[:4] for d in days})
    for y in years:
        idx = [i for i, d in enumerate(days) if d[:4] == y]
        a, e = np.prod(1 + xb[idx]) - 1, np.prod(1 + r.x[s0:][idx]) - 1
        print(f"  {y}  основной {a:+7.1%}   с рынками {e:+7.1%}   {e - a:+6.1%}")

    print(f"\n4. Целые контракты: сумма тренда бота, риск {BOT_RISK:.1%} на рынок как у бота сейчас (для расширенного "
          f"- урезанный до той же волатильности), прибыль снимается каждый месяц")
    codes_all = BASE_CODES + [cd[3] for cd in CANDIDATES]
    sp = specs_today(codes_all)
    for code in codes_all:
        if code not in sp:
            print(f"  ! нет контракта {code} на ISS сегодня")
    print("  стоимость контракта сегодня, ₽: " + ", ".join(f"{sp[c]['secid']} {sp[c]['value']:,.0f}" for c in codes_all if c in sp))
    scale = BOT_RISK / RISK
    print(INT_HEAD)
    for C in CAPITALS:
        print(integer_row(f"{C:,}", "основной", base_b, book(base_b, BOT_RISK), sp, s0, days, ppy, C))
        for name in ("энергия", "все, кроме дублей"):
            cols, risk, _ = runs[name]
            bb = sub(b, cols)
            print(integer_row("", "+ " + name, bb, book(bb, risk * scale), sp, s0, days, ppy, C, show=True))

    print("\n5. Основной счёт с бóльшим риском на рынок, целые контракты (ГО до 50% суммы: позиции урезаются)")
    print(INT_HEAD)
    for C in (100_000, 200_000, 300_000):
        for r in (0.075, 0.10, 0.15, 0.20, 0.30):
            print(integer_row(f"{C:,}" if r == 0.075 else "", f"риск {r:.1%}", base_b, book(base_b, r), sp, s0, days, ppy, C))

    bb = sub(b, runs["все, кроме дублей"][0])
    last_vol = np.array([np.nanstd(bb.R[-60:, j]) * np.sqrt(ppy) for j in range(bb.n)])
    risk = runs["все, кроме дублей"][1]
    values = contract_values(bb, sp)[0]
    print("\n  Полный размер позиции сегодня, в контрактах (риск бота; у новых рынков - урезанный для «все, кроме дублей»):")
    for C in CAPITALS:
        full = []
        for j in range(bb.n):
            rk = (RISK if j < nb else risk) * scale
            v = max(last_vol[j], VOL_FLOOR if j >= nb else 0.0)
            full.append(C * rk / v / values[j] if values[j] > 0 else np.nan)
        print(f"  {C:>9,}: " + ", ".join(f"{bb.labels[j]} {full[j]:.1f}" for j in range(bb.n)))
    print("\n  Бот торгует мини-контракты по корню: " + ", ".join(f"{t} - {cd} ({root})" for c, t, _, cd, root, g in CANDIDATES
                                                               if g != "дубли"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
