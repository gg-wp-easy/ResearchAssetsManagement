"""Нейросеть против соперников по правилам из neural_protocol.md.

    .venv/Scripts/python research/neural_book.py panel        # собрать набор данных (первый раз — с загрузкой)
    .venv/Scripts/python research/neural_book.py dev          # группы признаков по очереди, тесты 2009–2018
    .venv/Scripts/python research/neural_book.py variants     # варианты обучения на тех же годах (дополнение протокола)
    .venv/Scripts/python research/neural_book.py final base price macro   # итоговая проверка 2019–2026 варианта и групп — один раз
"""
import json
import sys
import time
from datetime import datetime

from ram.neural import judge, panel, train
from ram.neural.model import Config
from ram.store import data_dir

TITLES = {"net": "нейросеть", "base": "основа: риск поровну, 6 блоков", "mom": "основа + простой моментум",
          "current": "нынешний: акции, ОФЗ, тренд", "ridge": "основа + гребневая регрессия", "gbm": "основа + бустинг"}

VARIANTS = {"base": (Config(), 1), "again": (Config(), 2), "calm": (Config(lr=5e-4, dropout=0.5, decay=0.1), 1),
            "mean": (Config(soft=0.0), 1), "forecast": (Config(aux=1.0), 1), "alone": (Config(attention=False), 1)}


def table(res: dict) -> None:
    ru = res["ru"]
    print(f"{'':34}{'в год':>8}{'сверх RUONIA':>14}{'вол.':>7}{'Шарп':>7}{'просадка':>10}{'худш. нед.':>11}")
    for k, x in res["books"].items():
        s = judge.stats(x, ru.cash)
        print(f"{TITLES[k]:34}{s['cagr']:>8.1%}{s['excess']:>+14.1%}{s['vol']:>7.1%}{s['sharpe']:>7.2f}{s['dd']:>10.1%}{s['worst']:>11.1%}")


def by_year(res: dict) -> None:
    ru = res["ru"]
    y = {k: judge.years(ru.days, x, ru.cash) for k, x in res["books"].items()}
    print("по годам: " + "  ".join(f"{k}" for k in y["net"]))
    for k, row in y.items():
        print(f"{TITLES[k]:34}" + " ".join(f"{v:>+6.1%}" for v in row.values()))


def current_book(first: str) -> None:
    """The site's own book (book.py: its weeks, its trend sleeve) over the same years, with the scenario cap and without."""
    from ram import book
    from ram.metrics import drawdown
    d = book.data(0.002)
    for title, limit in (("book.py: нынешний с пределом 25%", 0.25), ("book.py: нынешний без предела", 0.0)):
        res = book.run(d, book.Opts(equity="mcftr", limit=limit))
        k = [i for i, day in enumerate(res["days"]) if day >= first]
        x, cash = res["x"][k], d.returns["cash"][res["t0"] + 1:][k]
        s = judge.stats(x - cash, cash)
        print(f"{title:34}{s['cagr']:>8.1%}{s['excess']:>+14.1%}{s['vol']:>7.1%}{s['sharpe']:>7.2f}{drawdown(x).max():>10.1%}{s['worst']:>11.1%}")


def verdict(res: dict) -> dict:
    """The four conditions of neural_protocol.md."""
    ru, books = res["ru"], res["books"]
    st = {k: judge.stats(x, ru.cash) for k, x in books.items()}
    y = {k: judge.years(ru.days, books[k], ru.cash) for k in ("net", "base")}
    wins = [k for k in y["net"] if y["net"][k] > y["base"][k]]
    prob = judge.bootstrap(books["net"], books["base"])
    rivals = {k: st[k]["sharpe"] for k in books if k != "net"}
    rows = [("Шарп выше каждого соперника", st["net"]["sharpe"] > max(rivals.values()),
             f"{st['net']['sharpe']:.2f} против лучшего {max(rivals.values()):.2f} ({TITLES[max(rivals, key=rivals.get)]})"),
            ("просадка не больше основы + 2 п. п.", st["net"]["dd"] <= st["base"]["dd"] + 0.02,
             f"{st['net']['dd']:.1%} против {st['base']['dd']:.1%}"),
            ("лучше основы не меньше чем в 5 годах из 8", len(wins) >= 5, f"{len(wins)} из {len(y['net'])}: {', '.join(wins)}"),
            ("вероятность, что Шарп выше основы, не меньше 80%", prob >= 0.8, f"{prob:.0%}")]
    print("\nУсловия протокола:")
    for title, ok, text in rows:
        print(f"  {'ДА ' if ok else 'НЕТ'} {title}: {text}")
    v = judge.volatility(ru.p, res)
    risk = v["all"][0] < v["all"][1]
    print("волатильность на 4 недели, QLIKE сети / EWMA (меньше — лучше): " + "; ".join(f"{k} {a:.3f}/{b:.3f}" for k, (a, b) in v.items()))
    done = all(ok for _, ok, _ in rows)
    print(f"\nИтог: {'все условия выполнены' if done else 'условия не выполнены — тексты новостей не добавляем'}; "
          f"прогноз риска {'точнее' if risk else 'не точнее'} EWMA")
    return {"pass": done, "risk": risk, "stats": st, "wins": wins, "prob": prob, "qlike": v}


def variants(p) -> None:
    got = {}
    for name, (c, seed) in VARIANTS.items():
        res = judge.run(p, train.DEV, ["price", "macro"], c, seed)
        s = judge.stats(res["books"]["net"], res["ru"].cash)
        v = judge.volatility(p, res)["all"]
        got[name] = res["score"]
        print(f"\n=== {name:9} российские блоки {res['ru_dsr']:+.3f} (Шарп {s['sharpe']:.2f}, просадка {s['dd']:.1%}), мировые "
              f"корзины {res['world_dsr']:+.3f} (полезность {res['world_gain']:+.2%}), оценка {res['score']:+.3f}; "
              f"сетей {[i['trained'] for i in res['info']]}; QLIKE {v[0]:.3f}/{v[1]:.3f}")
    floor = max(got["base"], got["again"])
    better = {k: x for k, x in got.items() if x > floor}
    print("\nвыбрано:", max(better, key=better.get) if better else "base")


def final(p, variant: str, groups: list[str]) -> None:
    path = data_dir().parent / "neural_runs" / "final.json"
    if path.exists():
        print(f"итоговая проверка уже была ({path}): второй раз на тех же годах это подбор, а не проверка")
        return
    c, seed = VARIANTS[variant]
    res = judge.run(p, train.FINAL, groups, c, seed, rivals=True)
    print(f"\n=== ИТОГ 2019–2026, {variant}, {' + '.join(groups)}: прирост Шарпа к основе — российские блоки {res['ru_dsr']:+.3f}, "
          f"мировые корзины {res['world_dsr']:+.3f}")
    print("мировые корзины по отрезкам (прирост Шарпа, полезность, доля лучше): "
          + "; ".join(f"{f[0]}: {a:+.2f} {b:+.2%} {c:.0%}" for f, (a, b, c) in zip(train.FINAL, res["world_folds"])))
    print("обучение: " + "; ".join(f"{i['test'][0]}: {i['trained']} сетей из {train.ENSEMBLE}" for i in res["info"]))
    table(res)
    current_book(res["ru"].days[0])
    by_year(res)
    out = verdict(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"at": datetime.now().isoformat(timespec="minutes"), "variant": variant, "groups": groups, "days": res["ru"].days,
                                "books": {k: x.tolist() for k, x in res["books"].items()}, "cash": res["ru"].cash.tolist(),
                                "ids": res["ru"].ids, "tilt": res["tilt"].tolist(), "base": res["ru"].base.tolist(), **out},
                               ensure_ascii=False), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1] if len(sys.argv) > 1 else "dev"
    t0 = time.time()
    p = panel.load(rebuild=what == "panel", progress=print)
    print(f"панель: {len(p.ids)} активов, {p.weeks[0]}..{p.weeks[-1]}; {'; '.join(n for n in p.notes if n)}")
    if what == "panel":
        return
    if what == "final":
        final(p, sys.argv[2], sys.argv[3:])
        return
    if what == "variants":
        variants(p)
        return
    if what == "dev":
        sets, best = ["price", "macro", "geo"], None
        chosen: list[str] = []
        for g in sets:
            res = judge.run(p, train.DEV, chosen + [g], rivals=True)
            keep = best is None or res["score"] > best
            print(f"\n=== {' + '.join(chosen + [g])}: прирост Шарпа к основе — российские блоки {res['ru_dsr']:+.3f}, "
                  f"мировые корзины {res['world_dsr']:+.3f}, оценка {res['score']:+.3f} -> {'остаётся' if keep else 'убираем'} "
                  f"({time.time() - t0:.0f} с)")
            print("мировые корзины по отрезкам (прирост Шарпа, полезность, доля лучше): "
                  + "; ".join(f"{f[0]}: {a:+.2f} {b:+.2%} {c:.0%}" for f, (a, b, c) in zip(train.DEV, res["world_folds"])))
            print("обучение: " + "; ".join(f"{i['test'][0]}: {i['trained']} сетей из {train.ENSEMBLE}, эпох {i['epochs']}"
                                          for i in res["info"]))
            table(res)
            by_year(res)
            v = judge.volatility(p, res)
            print("волатильность на 4 недели, QLIKE сети / EWMA: " + "; ".join(f"{k} {a:.3f}/{b:.3f}" for k, (a, b) in v.items()))
            if keep:
                best, chosen = res["score"], chosen + [g]
        print("\nвыбрано:", " + ".join(chosen))


if __name__ == "__main__":
    main()
