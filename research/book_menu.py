"""Every variant of the book of sleeves on the user's account (2026-11-28): to choose one. The account of «Мой счёт»
(data/user/account.json: the capital, the commissions, the tariff, the 13% tax, whole lots and contracts) from the book's
first decision to the last week, for the choices the lab offers - the equity sleeve, the bonds, the scenario limit, the
trend book - and the references: everything in the money-market fund, the index fund alone, the trade bot's trend alone.

Each row changes one thing against «как сейчас»; a row that combines the best ones is picked on the same history and is
marked so. Then the plans of the whole capital (capital.py) on the chosen book.

    .venv/bin/python research/book_menu.py
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from ram import account, book, capital

BASE = {"equity": "composite", "bonds": "own", "trend": "main_guard", "limit": 0.25}  # «Мой счёт» and the bot's plan
NOW = book.Opts.from_dict(BASE)
VARIANTS = [  # key, title, book options, account settings over the user's
    ("now", "как сейчас: отбор акций, свои облигации, тренд с защитой, предел 25%", {}, {}),
    ("gbm", "акции: ML-отбор вместо факторного", {"equity": "gbm"}, {}),
    ("ew", "акции: все 100 бумаг поровну", {"equity": "ew"}, {}),
    ("index", "акции: индексный фонд SBMX", {"equity": "mcftr"}, {}),
    ("ofz_fund", "облигации: фонд ОФЗ SBGB вместо выпусков", {"bonds": "ofz"}, {"bonds": "fund"}),
    ("ofz_fut", "облигации: фьючерс RB поверх денег", {"bonds": "ofz"}, {"bonds": "futures"}),
    ("corp", "облигации: фонд корпоративных SBRB", {"bonds": "corp"}, {}),
    ("limit40", "сценарный предел 40%", {"limit": 0.40}, {}),
    ("nolimit", "без сценарного предела", {"limit": 0.0}, {}),
    ("main", "тренд без защиты (как бот до 2026-11-27)", {"trend": "main"}, {}),
    ("weekly", "тренд руками раз в неделю, без бота", {}, {"trend_exec": "weekly"}),
]
LADDER = [  # more of the capital in the trend, fixed shares (stocks, bonds, trend), the scenario limit kept
    ("w30", "доли: акции 20%, облигации 50%, тренд 30%", (0.20, 0.50, 0.30)),
    ("w50", "доли: акции 20%, облигации 30%, тренд 50%", (0.20, 0.30, 0.50)),
    ("w70", "доли: акции 15%, облигации 15%, тренд 70%", (0.15, 0.15, 0.70)),
]
REFS = [  # fixed shares of the capital, no risk budget
    ("only_index", "только индексный фонд SBMX", {"equity": "mcftr", "method": "weights", "budget": (1.0, 0.0, 0.0),
                                                 "limit": 0.0}),
    ("only_trend", "только тренд бота (остальное в LQDT)", {"method": "weights", "budget": (0.0, 0.0, 1.0), "limit": 0.0}),
    ("only_bonds", "только свои облигации", {"method": "weights", "budget": (0.0, 1.0, 0.0), "limit": 0.0}),
]


def years_of(days: list[str], nav: np.ndarray) -> dict[str, float]:
    """Calendar years' returns from the weekly NAV (the first year from the start)."""
    out, prev, cur = {}, nav[0], days[0][:4]
    for i in range(1, len(nav)):
        y = days[i][:4]
        if y != cur:
            out[cur] = nav[i - 1] / prev - 1
            prev, cur = nav[i - 1], y
    out[cur] = nav[-1] / prev - 1
    return out


def line(title: str, sim: dict, days: list[str], t0: int) -> tuple[str, dict]:
    nav = sim["nav"]
    ys = years_of(days[t0:t0 + len(nav)], nav)
    last3 = (nav[-1] / nav[-1 - 3 * 52]) ** (1 / 3) - 1 if len(nav) > 3 * 52 else float("nan")
    worst = min(ys, key=ys.get)
    txt = (f"  {title:58}{sim['cagr']:+7.1%}{sim['after_tax_cagr']:+8.1%}{sim['vol']:7.1%}{sim['dd']:8.1%}"
           f"{ys[worst]:+8.1%} ({worst}){last3:+8.1%}{sim.get('trades_year', 0):7.0f}")
    return txt, ys


HEAD = (f"  {'':58}{'до нал.':>7}{'после':>8}{'вол.':>7}{'просад.':>8}{'худший год':>15}{'3 года':>8}{'сделок':>7}")


def main() -> int:
    s = account.load_settings()
    d = book.data(NOW.cost)
    mk = account.market(d)
    print(f"Счёт {s.capital:,.0f} ₽ ({s.money:,.0f} на бумаги, {s.futures_money:,.0f} под фьючерсы), комиссии "
          f"{s.fee:.3%} / {s.fee_fut:.3%}, тариф {s.fee_month:,.0f} ₽/мес, налог {s.tax:.0%}; целые лоты и контракты")
    print("\n1. Портфель из блоков: каждый вариант меняет одно против «как сейчас»; в год, после налога — при продаже всего "
          "в конце; «3 года» — после уплаченных налогов, до налога с продажи")
    print(HEAD)
    table: dict[str, dict] = {}
    days = None
    ladder = [(k, t, {"method": "weights", "budget": w}, {}) for k, t, w in LADDER]
    for key, title, ov, sv in VARIANTS + ladder + [(k, t, ov, {}) for k, t, ov in REFS]:
        o = book.Opts.from_dict({**BASE, **ov})
        st = replace(s, **sv)
        res = book.run(d, o)
        sim = account.simulate(d, o, mk, st, st.capital, res, account.drags(o, st))
        days = d.dates
        if key == LADDER[0][0]:
            print("  — больше капитала в тренде (доли капитала, предел 25% сохраняется):")
        if key == REFS[0][0]:
            print("  — для сравнения, доли капитала без бюджета риска:")
        txt, ys = line(title, sim, days, res["t0"])
        table[key] = {"sim": sim, "years": ys}
        print(txt, flush=True)
    t0 = book.run(d, NOW)["t0"]
    money = account.money_only(d, t0, s, s.capital, account.drags(NOW, s)["mmf"]["drag"])
    print(line(f"всё в фонде денежного рынка {s.mmf}", money, days, t0)[0])

    print("\n   По годам, после уплаченных налогов:")
    keys = ["now", "gbm", "w50", "w70", "only_trend", "only_index"]
    years = sorted(table["now"]["years"])
    print("  " + f"{'':6}" + "".join(f"{k:>12}" for k in keys))
    for y in years:
        print(f"  {y:6}" + "".join(f"{table[k]['years'].get(y, float('nan')):+12.1%}" for k in keys))

    print("\n2. Весь капитал (capital.py) на портфеле «как сейчас», до налогов, без лотов")
    rep = capital.report({"opts": NOW.as_dict(), "settings": asdict(s)})
    print(f"  {'':40}{'в год':>7}{'вол.':>7}{'Шарп':>6}{'просад.':>8}  худший сценарий сегодня")
    for r in rep["plans"]:
        st = r["stats"]
        print(f"  {r['title']:40}{st['cagr']:+7.1%}{st['vol']:7.1%}{st['sharpe']:6.2f}{st['dd']:8.1%}  {r['worst_loss']:.1%}"
              f"   доли сегодня: " + ", ".join(f"{k} {v:.0%}" for k, v in r["today"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
