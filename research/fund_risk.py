"""Offline main_guard comparison. Pass amounts in RUB, including the trend collateral only once.

The fixed weights are reset daily. MCFTR and RGBITR stand in for securities, RUONIA
for the money fund. Cash and unmodelled holdings have zero return. Trend P&L is an
overlay net of financing and model trading costs, with its own sizing budget.
"""
import argparse
import json
from datetime import date
from unittest.mock import patch

import numpy as np
from nk_research.metrics import perf, weekly_t

from ram import sources, store
from ram.assets import AssetSpec, build, carry_rate
from ram.presets import PRESETS
from ram.rule import CONTROLS, Params, simulate


def cached(key):
    path = store._path(key)
    series = store.Series.from_dict(json.loads(path.read_text())["series"])
    if series.id != key or not series.dates:
        raise ValueError(f"Bad series: {key}")
    return series


def combine(capital, shares, bonds, mmf, trend, market, cash, overlay):
    values = np.array([capital, shares, bonds, mmf, trend])
    if not np.isfinite(values).all() or capital <= 0 or min(values) < 0:
        raise ValueError("Invalid amounts")
    if shares + bonds + mmf > capital + 1e-6 or trend > capital:
        raise ValueError("Holdings or trend budget exceed capital")
    return (market @ np.array([shares, bonds]) + mmf * cash + trend * overlay) / capital


def compare(capital, shares, bonds, mmf, trend, start="2016-01-01"):
    preset = next(item for item in PRESETS if item["key"] == "main_guard")
    specs = [AssetSpec.from_dict(item) for item in preset["assets"]]
    keys = {spec.id for spec in specs} | {"cbr:USD", "cbr:RUONIA"}
    data = {key: cached(key) for key in keys}
    end = min(series.dates[-1] for series in data.values())
    with patch.object(sources, "load", data.__getitem__):
        basket = build(specs, preset["history_from"], end)
        rates = carry_rate("rub", basket.dates, [])
    i = int(np.searchsorted(basket.dates, start))
    days = basket.dates[i:]
    if i < 260 or len(days) < 252:
        raise ValueError("Need a warm-up and a full year of observations")
    ordinals = np.array([date.fromisoformat(d).toordinal() for d in basket.dates])
    ppy = len(days) * 365.25 / (ordinals[-1] - ordinals[i-1])
    cash = rates[i-1:-1] * np.diff(ordinals)[i-1:] / 365
    ids = [spec.id for spec in specs]
    prices = basket.P[:, [ids.index(key) for key in ("moex:index:MCFTR", "moex:index:RGBITR")]]
    market = prices[i:] / prices[i-1:-1] - 1
    if not np.isfinite(market).all():
        raise ValueError("Incomplete market history")
    result = {"from": days[0], "to": days[-1], "days": len(days)}
    runs = []
    for risk in (0.10, 0.15):
        params = Params.from_dict({**preset["params"], "risk": risk})
        run = simulate(basket, params, CONTROLS[preset["control"]])
        overlay = run.x[i:]
        fund = combine(capital, shares, bonds, mmf, trend, market, cash, overlay)
        runs.append(fund)
        result[str(risk)] = {"fund": perf(fund, days, ppy), "overlay": perf(overlay, days, ppy)}
    diff = runs[1] - runs[0]
    result["weekly_t"] = weekly_t(days, diff)
    result["years"] = {
        year: [float(np.prod(1 + r[np.array([d.startswith(year) for d in days])]) - 1) for r in runs]
        for year in sorted({d[:4] for d in days})
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capital", "shares", "bonds", "mmf", "trend"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--start", default="2016-01-01")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
