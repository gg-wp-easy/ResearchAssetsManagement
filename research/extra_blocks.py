"""Нужны ли портфелю из блоков отдельные золото, юань и флоатеры?

    .venv/Scripts/python research/extra_blocks.py

Повод: при проверке нейросети (neural_protocol.md) «риск поровну» на шести блоках просел в 2022 году на 4%, а акции, ОФЗ и
тренд — на 15%. Но то сравнение шло с индексом ОФЗ и без сценарного предела, а в плане «Мой счёт» облигации — свои выпуски
(флоатеры и короткие), тренд «с защитой», предел 25%.

Правила записаны 2026-12-03, до первого расчёта.

Варианты. К трём блокам добавляется: золото; юань наличный; юань облигациями (с октября 2022 года, раньше наличный; только на
счёте); золото и юань; флоатеры ОФЗ-ПК (только к индексу ОФЗ: в своих выпусках они уже есть); всё вместе. Каждая добавка
получает 15% бюджета риска, остальные блоки делят остаток в прежних пропорциях. Дальше всё как в book.py: ковариация за 156
недель, цель 10% в год, без плеча, сценарный предел 25% (золото и юань в сценариях движутся сами, флоатеры — с бетой к ОФЗ),
сделки между блоками 0,1% за сторону.

Соперник — тот же портфель без добавки, разбавленный деньгами. Снизить просадку можно и так, поэтому сравнивается доход при
равной «плохой просадке»: 95-й процентиль наибольшей просадки за три года по блочному бутстрепу (блоки 13 недель). Вариант с
большей просадкой разбавляется деньгами до меньшей; прибавка — разница годовой доходности.

Добавка принимается, если прибавка не меньше +0,3 п. п. в год в каждой из четырёх проверок:
 1. длинная история (MCFTR, ОФЗ, тренд с защитой), 2008–2015;
 2. она же, 2016–2026;
 3. план счёта (MCFTR, свои облигации, тренд с защитой, бюджет 45/10/45), 2016–2026;
 4. он же без 2022 года: чтобы вывод не держался на одном событии.
Флоатеры (история с 2015 года) проверяются только по пункту 2 целиком и без 2022 года. Отбор акций вместо индекса и портфель
без предела — для справки, на решение не влияют.

Дополнение после первого расчёта (2026-12-03): раздел 7 — на чём держится результат золота. На решение не влияет.
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from datetime import date

import numpy as np

from ram import book, sources
from ram.allocation import shrunk_cov
from ram.assets import carry_rate
from ram.neural import panel
from ram.rule import CONTROLS

SHARE, NEED = 0.15, 0.003
DD_Q, DD_WEEKS, BLOCK, DRAWS = 0.95, 156, 13, 3000
TITLES = {"gold": "золото", "cny": "юань наличный", "cnyb": "юань облигациями", "float": "флоатеры ОФЗ-ПК"}


def run(d: book.Data, o: book.Opts, extra: dict[str, np.ndarray], t0: int | None = None) -> dict:
    """book.run (no drawdown control of its own) with the sleeves `extra` (weekly returns) after shares, bonds and trend."""
    bk = book.assemble(d, o)
    if CONTROLS[o.control].kind != CONTROLS[0].kind:
        raise ValueError("здесь портфель без контроля просадки")
    keys, n = list(extra), 3 + len(extra)
    R = np.column_stack([bk.R[:, :3], *extra.values(), bk.R[:, 3]])
    b3 = np.array(o.budget, float) / sum(o.budget)
    budget = np.r_[b3 * (1 - SHARE * len(keys)), np.full(len(keys), SHARE)]
    t0 = book.first_week(d, bk) if t0 is None else t0
    W, ends = len(d.dates), set(d.ends)
    x, held = np.full(W, np.nan), np.zeros((W, n + 1))
    h = np.r_[np.zeros(n), 1.0]
    pending, worst = 0.0, np.zeros(W)
    for t in range(t0, W):
        if t > t0:
            r = np.nan_to_num(R[t])
            x[t] = float(h @ r) - pending
            h = h * (1 + r)
            h = h / h.sum()
        pending, decided = 0.0, t in ends or t == t0
        lo = max(1, t - book.WINDOW + 1)
        if decided:
            scen = book.Scenarios(d, d.dates[t])
            base, prio = np.zeros(n), np.full(n, 1e-6)
            idx = np.flatnonzero((np.isfinite(R[lo:t + 1, :n]).sum(axis=0) >= book.MIN_WEEKS) & (budget > 0))
            X = R[lo:t + 1][:, idx] - R[lo:t + 1, n:]
            X = X[np.isfinite(X).all(axis=1)]
            cov = shrunk_cov(X)[0] * book.WEEKS + np.eye(len(idx)) * 1e-10
            w = book.budget_weights(cov, budget[idx])
            w = w * o.target_vol / math.sqrt(float(w @ cov @ w))
            base[idx] = w / max(1.0, w.sum())
            prio[idx] += np.maximum(book.contributions(cov, base[idx]), 0.0)
            b_eq = max(1.0, book.beta(R[lo:t + 1, 0], d.mkt[lo:t + 1, 0])) if o.equity != "mcftr" else 1.0
            b_bd = min(1.5, max(0.1, book.beta(R[lo:t + 1, 1], d.mkt[lo:t + 1, 1]))) if o.bonds == "own" else 1.0
            b_fl = min(1.5, max(0.1, book.beta(R[lo:t + 1, 3 + keys.index("float")], d.mkt[lo:t + 1, 1]))) if "float" in keys else 0.0
        own = {"gold": scen.V[:, 1], "cny": scen.V[:, 0], "cnyb": scen.V[:, 0], "float": b_fl * scen.V[:, 3]}
        moves = np.column_stack([scen.sleeve_moves(bk.pos[t], b_eq, b_bd), *[own[k] for k in keys]])
        want = base
        if o.limit > 0 and scen.losses(base, moves).max() > o.limit + 1e-9:
            want = base * book.cap(base, moves, prio, o.limit * book.CAP_BUFFER)
        broken = o.limit > 0 and scen.losses(h[:n], moves).max() > o.limit + 1e-9
        new = want if decided or broken or np.abs(want - h[:n]).max() > book.BAND else h[:n]
        pending = book.REBALANCE_COST * float(np.abs(new - h[:n]).sum())
        h = np.r_[new, 1 - new.sum()]
        held[t], worst[t] = h, scen.losses(new, moves).max()
    return {"t0": t0, "x": x, "held": held, "worst": worst}


# ---------------------------------------------------------------------------- the measures


def drawdowns(x: np.ndarray) -> np.ndarray:
    """The largest drawdown of each row of weekly returns."""
    eq = np.cumprod(1 + x, axis=-1)
    return (1 - eq / np.maximum.accumulate(np.maximum(eq, 1.0), axis=-1)).max(axis=-1)


def samples(n: int) -> np.ndarray:
    rng = np.random.default_rng(11)
    k = math.ceil(DD_WEEKS / BLOCK)
    return ((rng.integers(0, n, (DRAWS, k))[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :DD_WEEKS]) % n


def bad_dd(x: np.ndarray, idx: np.ndarray) -> float:
    return float(np.quantile(drawdowns(x[idx]), DD_Q))


def cagr(x: np.ndarray) -> float:
    return float(np.prod(1 + x) ** (book.WEEKS / len(x)) - 1)


def dilute(x: np.ndarray, cash: np.ndarray, dd: float, measure) -> np.ndarray:
    """x mixed with the money market until its drawdown is `dd`."""
    lo, hi = 0.0, 1.0
    for _ in range(30):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if measure(cash + k * (x - cash)) < dd else (lo, k)
    return cash + lo * (x - cash)


def gain(v: np.ndarray, b: np.ndarray, cash: np.ndarray, measure) -> float:
    """The annual return of the variant v over the book b at the same drawdown."""
    dv, db = measure(v), measure(b)
    if dv < db:
        return cagr(v) - cagr(dilute(b, cash, dv, measure))
    return cagr(dilute(v, cash, db, measure)) - cagr(b)


def table(title: str, books: dict[str, np.ndarray], cash: np.ndarray, weights: dict[str, np.ndarray]) -> dict[str, float]:
    """Prints the variants on the given weeks; returns each one's gain at the same bad drawdown."""
    idx = samples(len(cash))
    print(f"\n{title}")
    print(f"  {'':34}{'в год':>7}{'вол.':>7}{'Шарп':>6}{'просадка':>10}{'плохая':>8}{'прибавка':>10}{'по факту':>10}   доли в среднем")
    out = {}
    for k, x in books.items():
        ex = x - cash
        g = gain(x, books["book"], cash, lambda y: bad_dd(y, idx)) if k != "book" else math.nan
        g2 = gain(x, books["book"], cash, lambda y: float(drawdowns(y))) if k != "book" else math.nan
        out[k] = g
        name = "без добавок" if k == "book" else "+ " + " + ".join(TITLES[i] for i in k.split("+"))
        print(f"  {name:34}{cagr(x):>7.1%}{x.std() * math.sqrt(52):>7.1%}{ex.mean() / ex.std() * math.sqrt(52):>6.2f}"
              f"{float(drawdowns(x)):>10.1%}{bad_dd(x, idx):>8.1%}"
              + (f"{g:>+10.2%}{g2:>+10.2%}" if k != "book" else f"{'':20}")
              + "   " + " ".join(f"{v:.0%}" for v in weights[k]))
    return out


# ---------------------------------------------------------------------------- the data


def long_data() -> tuple[book.Data, dict[str, np.ndarray]]:
    """The sleeves on index series from 2004: MCFTR, RGBITR, the bot's trend, RUONIA; gold, the yuan, floaters."""
    today = date.today()
    last = date.fromordinal(today.toordinal() - ((today.weekday() - 4) % 7 or 7))
    days = [date.fromordinal(k).isoformat() for k in range(date(2004, 1, 2).toordinal(), last.toordinal() + 1, 7)]
    notes: list[str] = []
    ret = {"equity:mcftr": book.index_weekly(days, "moex:index:MCFTR"), "bonds:ofz": book.index_weekly(days, "moex:index:RGBITR")}
    rate = carry_rate("rub", days, notes)
    ret["cash"] = np.r_[np.nan, rate[:-1] * 7 / 365]
    pos = {}
    for key in ("main", "main_guard"):
        ret[f"trend:{key}"], pos[key], b = book.trend_sleeve(key, days, notes)
    d = book.Data(dates=days, ends=[t for t in book.factors.month_ends(days) if t < len(days) - 1], returns=ret, picks={},
                  pos=pos, mkt=np.column_stack([ret["equity:mcftr"], ret["bonds:ofz"]]), scenarios=book.scenario_set(b),
                  names={}, notes=notes, panel_to=days[-1])
    return d, hard_assets(days)


def hard_assets(days: list[str]) -> dict[str, np.ndarray]:
    """Weekly rouble returns: gold (GLDRUB_TOM from October 2013, before it the dollar price at the rouble's rate), the
    yuan's cash, the index of floaters."""
    def weekly(s, start: str = "") -> np.ndarray:
        v = panel.on_days(s, days)
        return np.r_[np.nan, v[1:] / v[:-1] - 1]
    g = sources.load("moex:currency:GLDRUB_TOM")
    usd = panel.on_days(panel.dollar_rub(), days)
    v = panel.on_days(panel.gold_usd(), days) * usd
    old, new = np.r_[np.nan, v[1:] / v[:-1] - 1], weekly((g.dates, g.values))
    return {"gold": np.where(np.array(days) >= "2013-11-15", new, old), "cny": weekly(panel.yuan_rub()),
            "float": weekly(panel.floaters())}


def account_data() -> tuple[book.Data, dict[str, np.ndarray]]:
    """The book's own data (book.data) with the own bonds' sleeve."""
    d = book.data(0.002)
    book.bond_sleeve(d)
    ex = hard_assets(d.dates)
    bonds = d.returns["fx:fx_cny"]
    ex["cnyb"] = np.where((np.array(d.dates) >= "2022-10-01") & np.isfinite(bonds), bonds, ex["cny"])
    return d, ex


def books(d: book.Data, o: book.Opts, extras: dict[str, np.ndarray], variants: list[str], first: str):
    t0 = next(t for t in d.ends if d.dates[t] >= first)
    runs = {"book": run(d, o, {}, t0)}
    for v in variants:
        runs[v] = run(d, o, {k: extras[k] for k in v.split("+")}, t0)
    return runs, t0


def section(title: str, d: book.Data, runs: dict, t0: int, a: str, z: str, skip: str = "") -> dict[str, float]:
    day = np.array(d.dates)
    on = (np.arange(len(day)) > t0) & (day >= a) & (day < z) & (np.array([s[:4] for s in day]) != skip)
    cash = d.returns["cash"][on]
    return table(title, {k: r["x"][on] for k, r in runs.items()}, cash, {k: r["held"][on].mean(axis=0) for k, r in runs.items()})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ld, le = long_data()
    ad, ae = account_data()
    own = book.Opts(equity="mcftr", bonds="own", trend="main_guard", budget=book.OWN_BUDGET)
    for d, o in ((ld, book.Opts(equity="mcftr", trend="main_guard", start="2008-01-01")), (ad, own),
                 (ad, replace(own, equity="composite"))):
        a, b = book.run(d, o), run(d, o, {})
        assert a["t0"] == b["t0"] and np.allclose(a["x"], b["x"][b["t0"] + 1:], atol=1e-9), "расхождение с book.py"
    print("без добавок расчёт совпадает с book.py до 1e-9; доли в среднем: акции, облигации, тренд, добавки, деньги")

    V = ["gold", "cny", "gold+cny"]
    lo = book.Opts(equity="mcftr", trend="main_guard", start="2008-01-01")
    runs, t0 = books(ld, lo, le, V + ["float", "gold+cny+float"], "2008-01-01")
    c1 = section("1. Длинная история, 2008–2015 (флоатеров ещё не было)", ld, {k: runs[k] for k in ["book"] + V}, t0, "2008", "2016")
    c2 = section("2. Длинная история, 2016–2026", ld, runs, t0, "2016", "2027")
    c2x = section("2а. То же без 2022 года", ld, runs, t0, "2016", "2027", "2022")
    A = ["gold", "cny", "cnyb", "gold+cny", "gold+cnyb"]
    runs, t0 = books(ad, own, ae, A, "2016-01-01")
    c3 = section("3. План счёта: MCFTR, свои облигации, тренд с защитой, 2016–2026", ad, runs, t0, "2016", "2027")
    c4 = section("4. То же без 2022 года", ad, runs, t0, "2016", "2027", "2022")

    print(f"\nРешение (прибавка не меньше {NEED:+.1%} в каждой проверке):")
    rows = [("золото", [c1["gold"], c2["gold"], c3["gold"], c4["gold"]]),
            ("юань наличный", [c1["cny"], c2["cny"], c3["cny"], c4["cny"]]),
            ("юань облигациями (1 и 2 — наличный)", [c1["cny"], c2["cny"], c3["cnyb"], c4["cnyb"]]),
            ("золото и юань", [c1["gold+cny"], c2["gold+cny"], c3["gold+cny"], c4["gold+cny"]]),
            ("золото и юань облигациями", [c1["gold+cny"], c2["gold+cny"], c3["gold+cnyb"], c4["gold+cnyb"]]),
            ("флоатеры к индексу ОФЗ (2 и 2а)", [c2["float"], c2x["float"]])]
    for name, g in rows:
        print(f"  {'ДА ' if min(g) >= NEED else 'НЕТ'} {name:38}" + "  ".join(f"{v:+.2%}" for v in g))

    print("\nДля справки, на решение не влияет:")
    runs, t0 = books(ad, replace(own, equity="composite"), ae, A, "2016-01-01")
    section("5. План счёта с отбором акций вместо индекса, 2016–2026", ad, runs, t0, "2016", "2027")
    nc = replace(lo, trend="main", limit=0.0)
    runs, t0 = books(ld, nc, le, V + ["float", "gold+cny+float"], "2008-01-01")
    section("6. Как в проверке нейросети: индекс ОФЗ, тренд без защиты, без предела, 2019–2026", ld, runs, t0, "2019", "2027")
    print("\n7. Золото: на чём держится прибавка (в год при равной плохой просадке; «Шарп» — портфеля с добавкой)")
    gold_checks([("длинная, 2008–2015", ld, lo, le, "2008", "2016"), ("длинная, 2016–2026", ld, lo, le, "2016", "2027"),
                 ("план счёта, 2016–2026", ad, own, ae, "2016", "2027"),
                 ("план счёта, отбор акций", ad, replace(own, equity="composite"), ae, "2016", "2027")])


def gold_checks(cases: list) -> None:
    global SHARE
    names = ["как в проверке (15% риска)", "10% риска", "20% риска", "фонд с комиссией 1% в год", "цена GLD × доллар",
             "без роста золота: средний доход как у денег", "просто 10% капитала в золоте, 90% в плане"]
    print(f"  {'':48}" + "".join(f"{c[0]:>26}" for c in cases))
    cells = {n: [] for n in ["без добавок"] + names}
    for _, d, o, ex, a, z in cases:
        day = np.array(d.dates)
        t0 = next(t for t in d.ends if d.dates[t] >= ("2008-01-01" if a == "2008" or d.dates[0] < "2010" else "2016-01-01"))
        on = (np.arange(len(day)) > t0) & (day >= a) & (day < z)
        cash, g = d.returns["cash"], ex["gold"]
        idx = samples(int(on.sum()))
        base = run(d, o, {}, t0)["x"]
        v = panel.on_days(panel.gold_usd(), d.dates) * panel.on_days(panel.dollar_rub(), d.dates)
        flat = g - np.nanmean((g - cash)[on])
        series = [(0.15, g), (0.10, g), (0.20, g), (0.15, g - 0.01 / 52), (0.15, np.r_[np.nan, v[1:] / v[:-1] - 1]), (0.15, flat)]
        xs = []
        for share, r in series:
            SHARE = share
            xs.append(run(d, o, {"gold": r}, t0)["x"])
        SHARE = 0.15
        w, mix, ends = 0.10, np.full(len(day), np.nan), set(d.ends)
        for t in range(t0 + 1, len(day)):  # back to a tenth at each month-end, 0.1% a side on both legs
            mix[t] = w * np.nan_to_num(g[t]) + (1 - w) * base[t]
            w = w * (1 + np.nan_to_num(g[t])) / (1 + mix[t])
            if t in ends:
                mix[t] -= 2 * book.REBALANCE_COST * abs(w - 0.10)
                w = 0.10
        xs.append(mix)
        b = base[on]
        def sh(x): return (x - cash[on]).mean() / (x - cash[on]).std() * math.sqrt(52)
        cells["без добавок"].append(f"{cagr(b):.1%}, Шарп {sh(b):.2f}")
        for n, x in zip(names, xs):
            cells[n].append(f"{gain(x[on], b, cash[on], lambda y: bad_dd(y, idx)):+.2%}, Шарп {sh(x[on]):.2f}")
    for n, row in cells.items():
        print(f"  {n:48}" + "".join(f"{c:>26}" for c in row))


if __name__ == "__main__":
    main()
