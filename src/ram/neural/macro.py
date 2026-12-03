"""What was known about the economy and geopolitics on a date.

- geopolitical risk (Caldara, Iacoviello): the share of newspaper articles on threats and acts of war, daily since 1985,
  and monthly per country (`GPRC_RUS` ...);
- economic policy uncertainty (Baker, Bloom, Davis): US daily since 1985, Russia monthly since 1994;
- consumer prices: the US (BLS, not seasonally adjusted - never revised) and Russia (IMF's index to 2016, the Bank of
  Russia's annual inflation from 2017).

Every value carries the day it could be read, not the day it is about: a daily news index a week later, a monthly one from
the 10th of the next month, inflation from the 15th of the next month.
"""
from __future__ import annotations

import csv
import io
import math
import re
from datetime import date, timedelta

import numpy as np

from ..net import fetch, fetch_json
from ..store import cached_json

GPR_DAILY = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_MONTHLY = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
EPU_US = "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv"
EPU_RU = "https://www.policyuncertainty.com/media/Russia_Policy_Uncertainty_Data.xlsx"
DBNOMICS = "https://api.db.nomics.world/v22/series/{}?observations=1"
BLS = "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0?startyear={}&endyear={}"
CBR_INFLATION = "https://www.cbr.ru/hd_base/infl/?UniDbQuery.Posted=True&UniDbQuery.From=17.09.2013&UniDbQuery.To={:%d.%m.%Y}"
NEWS_LAG = 7  # days
MONTH_DAY, CPI_DAY = 10, 15  # of the next month
WEEK = 24 * 7


def _next_month(month: str, day: int) -> str:
    y, m = int(month[:4]), int(month[5:7])
    return f"{y + m // 12:04d}-{m % 12 + 1:02d}-{day:02d}"


def _sheet(url: str):
    import xlrd
    return xlrd.open_workbook(file_contents=fetch(url, timeout=120)).sheet_by_index(0)


def gpr_daily() -> dict[str, list]:
    """{"date": [...], "all" | "act" | "threat": [...]}."""
    def get() -> dict:
        s = _sheet(GPR_DAILY)
        h = s.row_values(0)
        ix = {"all": h.index("GPRD"), "act": h.index("GPRD_ACT"), "threat": h.index("GPRD_THREAT")}
        day = h.index("DAY")
        out: dict[str, list] = {"date": [], "all": [], "act": [], "threat": []}
        for r in range(1, s.nrows):
            d = str(int(float(s.cell_value(r, day))))
            out["date"].append(f"{d[:4]}-{d[4:6]}-{d[6:]}")
            for k, i in ix.items():
                v = s.cell_value(r, i)
                out[k].append(float(v) if v != "" else None)
        return out
    return cached_json("neural-gpr-daily", get, WEEK)  # type: ignore[return-value]


def gpr_countries() -> dict[str, dict[str, float]]:
    """Country (ISO3; "ALL" - the world) -> {month: index}, from 1985."""
    def get() -> dict:
        import xlrd
        s = _sheet(GPR_MONTHLY)
        h = s.row_values(0)
        cols = {c[5:]: i for i, c in enumerate(h) if str(c).startswith("GPRC_")}
        cols["ALL"] = h.index("GPR")
        out: dict[str, dict] = {k: {} for k in cols}
        for r in range(1, s.nrows):
            month = xlrd.xldate_as_datetime(s.cell_value(r, 0), 0).date().isoformat()[:7]
            for k, i in cols.items():
                v = s.cell_value(r, i)
                if v != "":
                    out[k][month] = float(v)
        return out
    return cached_json("neural-gpr-countries", get, WEEK)  # type: ignore[return-value]


def epu_us() -> list[list]:
    def get() -> list:
        rows = csv.DictReader(io.StringIO(fetch(EPU_US, timeout=60).decode("utf-8", "replace")))
        return [[f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}", float(r["daily_policy_index"])]
                for r in rows if (r.get("year") or "").strip().isdigit() and r.get("daily_policy_index")]
    return cached_json("neural-epu-us", get, WEEK)  # type: ignore[return-value]


def epu_ru() -> dict[str, float]:
    def get() -> dict:
        import openpyxl
        ws = openpyxl.load_workbook(io.BytesIO(fetch(EPU_RU, timeout=60)), read_only=True).active
        return {f"{int(r[0]):04d}-{int(r[1]):02d}": float(r[2]) for r in ws.iter_rows(min_row=2, values_only=True)
                if r[1] is not None and r[2] is not None and str(r[0]).strip().isdigit()}
    return cached_json("neural-epu-ru", get, WEEK)  # type: ignore[return-value]


def _dbnomics(code: str) -> dict[str, float]:
    doc = fetch_json(DBNOMICS.format(code), timeout=60)["series"]["docs"][0]
    return {p: float(v) for p, v in zip(doc["period"], doc["value"]) if isinstance(v, (int, float)) and math.isfinite(v)}


def _yoy(index: dict[str, float]) -> dict[str, float]:
    return {m: v / index[f"{int(m[:4]) - 1}{m[4:]}"] - 1 for m, v in index.items() if f"{int(m[:4]) - 1}{m[4:]}" in index}


def inflation(country: str) -> dict[str, float]:
    """Month -> consumer prices over the year (0.05 = 5%); country: USA | RUS."""
    def usa() -> dict:
        idx = _dbnomics("BLS/cu/CUUR0000SA0")
        year = date.today().year
        rows = fetch_json(BLS.format(year - 9, year), timeout=60)["Results"]["series"][0]["data"]
        idx.update({f"{r['year']}-{r['period'][1:]}": float(r["value"]) for r in rows
                    if r["period"] != "M13" and re.fullmatch(r"[\d.]+", r["value"])})
        return {m: v for m, v in _yoy(idx).items() if m >= "1985"}

    def rus() -> dict:
        out = {m: v for m, v in _yoy(_dbnomics("IMF/CPI/M.RU.PCPI_IX")).items() if "1994" <= m < "2017"}
        html = fetch(CBR_INFLATION.format(date.today()), timeout=60).decode("utf-8", "replace")
        rows = re.findall(r"<tr>\s*<td>(\d\d)\.(\d{4})</td>\s*<td>[\d,]*</td>\s*<td>([\d,]+)</td>", html)
        out.update({f"{y}-{m}": float(v.replace(",", ".")) / 100 for m, y, v in rows})
        return out
    return cached_json(f"neural-cpi-{country}", usa if country == "USA" else rus, WEEK)  # type: ignore[return-value]


# ---------------------------------------------------------------------------- as known on a day


def asof(read: list[str], values, days: list[str]) -> np.ndarray:
    """The last value readable on or before each day (`read`: the days the values could be read, ascending)."""
    v = np.asarray(values, float)
    idx = np.searchsorted(np.array(read), np.array(days), side="right") - 1
    return np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)


def monthly(by_month: dict[str, float], days: list[str], day_of_next: int) -> np.ndarray:
    months = sorted(by_month)
    return asof([_next_month(m, day_of_next) for m in months], [by_month[m] for m in months], days)


def _log_ratio(x: np.ndarray, short: int, long: int) -> np.ndarray:
    """ln(mean of the last `short` values / mean of the last `long`), NaN until `long` values are there."""
    x = np.asarray(x, float)
    c = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    out = np.full(len(x), np.nan)
    i = np.arange(long, len(x) + 1)
    out[i - 1] = np.log(((c[i] - c[i - short]) / short + 1) / ((c[i] - c[i - long]) / long + 1))
    return out


def _lagged(days: list[str], lag: int) -> list[str]:
    return [(date.fromisoformat(d) + timedelta(days=lag)).isoformat() for d in days]


def geopolitics(days: list[str], country: str) -> dict[str, np.ndarray]:
    """The news indices on `days`, as logs of the recent level over the usual one."""
    g = gpr_daily()
    read = _lagged(g["date"], NEWS_LAG)
    allg, act, threat = (np.array([np.nan if v is None else v for v in g[k]], float) for k in ("all", "act", "threat"))
    by_country = gpr_countries()
    cm = by_country.get(country) or by_country["ALL"]
    months = sorted(m for m in cm if m >= "1985")
    local = _log_ratio(np.array([cm[m] for m in months]) * 100, 1, 60)  # shares of articles in percent: x 100
    out = {"gpr_week": asof(read, _log_ratio(allg, 7, 730), days),
           "gpr_month": asof(read, _log_ratio(allg, 30, 730), days),
           "gpr_acts": asof(read, _log_ratio(act, 30, 730) - _log_ratio(threat, 30, 730), days),
           "gpr_country": asof([_next_month(m, MONTH_DAY) for m in months], local, days)}
    if country == "RUS":
        e = epu_ru()
        ms = sorted(e)
        out["epu"] = asof([_next_month(m, MONTH_DAY) for m in ms], _log_ratio(np.array([e[m] for m in ms]), 1, 60), days)
    else:
        rows = epu_us()
        out["epu"] = asof(_lagged([r[0] for r in rows], NEWS_LAG), _log_ratio(np.array([r[1] for r in rows]), 30, 730), days)
    return out
