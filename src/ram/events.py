"""Events that take a security out of a portfolio: default, bankruptcy, delisting, suspension, the high-risk sector -
from the Moscow Exchange's own decisions (ISS news, `iss/sitenews`), parsed item by item; market alarms (a discrete
auction: a 20% move in five minutes); and the user's stop list.

The exchange's decisions are structured: each item names the issuer, the security, its trading code and ISIN and the
reason ("Основание принятия решения"), so a bond's redemption (benign) is told from a bankruptcy. Two levels:

- exclude: default ("в связи с допущенным ... дефолтом", the "Облигации Д" regime), bankruptcy procedures, a squeeze-out
  (требование о выкупе), delisting or suspension for a reason other than a redemption, maturity or conversion,
  inclusion in the high-risk sector (Сектор компаний
  повышенного инвестиционного риска), the stop list. The portfolio sells the security on the first trading day after
  the news and spreads its weight over the rest; it stays out EXCLUDE_DAYS unless new events come;
- warn: a lower listing level, staying listed after an uncured breach, extra trading restrictions, a discrete auction
  (down: a crash; up: often a buyout offer before a delisting) - shown, not acted on.

Issuer-wide events (default, bankruptcy, the high-risk sector, a breach) flag every security of the issuer: a default
on a bond takes the shares out too. The issuer of a code comes from ISS's securities search (emitent_title).

The parsing and the check of a code moved to nk-research (nk_research.events); the news cache, the issuers' lookup, the
stop list and the point-in-time exits stay here.
"""
from __future__ import annotations

import html
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

# the parsing and the check of a code moved to nk-research; the names stay importable from here
from nk_research.events import (  # noqa: F401
    EXCLUDE_DAYS,
    KINDS,
    RELEVANT,
    WARN_DAYS,
    Event,
    alive,
    classify,
    core_name,
    issuer_key,
    matches,
    parse,
)
from nk_research.events import clean as _clean

from .net import fetch_json
from .store import data_dir

NEWS = "https://iss.moex.com/iss/sitenews.json?iss.meta=off&start={start}"
BODY = "https://iss.moex.com/iss/sitenews/{id}.json?iss.meta=off"
SEARCH = "https://iss.moex.com/iss/securities.json?iss.meta=off&limit=100&q={q}"
PAGE = 50
DEPTH_DAYS = 730  # how far back the first update reads the news (`ram events --since` reads further)
CHECK_EVERY = 3600  # seconds between looks at the news feed
VERSION = 1


# ---------------------------------------------------------------------------- the news cache


def _path() -> Path:
    return data_dir() / f"moex-news-v{VERSION}.json"


def _load() -> dict:
    p = _path()
    if p.exists():
        try:
            return json.loads(p.read_text())
        except ValueError:
            pass
    return {"titles": {}, "bodies": {}, "checked": 0.0}


def _page(i: int) -> list[list]:
    return fetch_json(NEWS.format(start=i * PAGE))["sitenews"]["data"]


def _body(nid: int) -> str:
    d = fetch_json(BODY.format(id=nid))["content"]
    row = dict(zip(d["columns"], d["data"][0])) if d["data"] else {}
    return _clean(row.get("body", ""))[:30000]


def update(since: str | None = None, force: bool = False, progress=None) -> dict:
    """Read the news feed down to `since` (default: DEPTH_DAYS back) and the bodies of the relevant ones; a second
    call within CHECK_EVERY seconds reads nothing. Returns the cache."""
    blob = _load()
    titles: dict[str, list] = blob["titles"]
    since = since or (date.today() - timedelta(days=DEPTH_DAYS)).isoformat()
    oldest = min((v[1][:10] for v in titles.values()), default="9999")
    fresh = time.time() - blob.get("checked", 0) < CHECK_EVERY
    if fresh and not force and oldest <= since:
        return blob
    with ThreadPoolExecutor(6) as pool:
        # 1) the new end of the feed down to the cached block; 2) past the cache down to `since`
        mode, i = ("new" if titles else "deep"), 0
        while i < 3000:
            rows = [r for p in pool.map(_page, range(i, i + 6)) for r in p]
            i += 6
            if not rows:
                break
            seen = any(str(r[0]) in titles for r in rows)
            for r in rows:
                titles[str(r[0])] = [r[2], r[3]]
            last = min(r[3][:10] for r in rows)
            if progress:
                progress(f"новости до {last}: {len(titles)}")
            if mode == "new":
                if seen:
                    if oldest <= since:
                        break
                    mode, i = "deep", max(i, len(titles) // PAGE - 6)
            elif last < since:
                break
        want = [int(k) for k, v in titles.items() if any(x in html.unescape(v[0]) for x in RELEVANT)
                and str(k) not in blob["bodies"] and not html.unescape(v[0]).startswith("О регистрации")]
        for nid, text in zip(want, pool.map(_body, want)):
            blob["bodies"][str(nid)] = text
    blob["checked"] = time.time()
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(blob, ensure_ascii=False))
    _parsed.clear()
    return blob


_parsed: dict[int, list[Event]] = {}


def all_events(refresh: bool = True) -> tuple[list[Event], dict]:
    """Every event of the cached news and the stop list, newest first; (events, coverage)."""
    try:
        blob = update() if refresh else _load()
    except Exception:  # the exchange did not answer: what the cache has
        blob = _load()
    key = len(blob["bodies"]) * 100003 + len(blob["titles"])
    if key not in _parsed:
        _parsed.clear()
        evs: list[Event] = []
        for nid, body in blob["bodies"].items():
            t = blob["titles"].get(nid)
            if t:
                evs.extend(parse(int(nid), t[0], t[1], body))
        _parsed[key] = evs
    evs = list(_parsed[key]) + stop_events()
    evs.sort(key=lambda e: (e.date, e.id), reverse=True)
    dates = [v[1][:10] for v in blob["titles"].values()]
    cov = {"from": min(dates) if dates else None, "to": max(dates) if dates else None, "news": len(dates),
           "read": len(blob["bodies"]), "checked": blob.get("checked", 0.0)}
    return evs, cov


# ---------------------------------------------------------------------------- issuers


def _issuers_path() -> Path:
    return data_dir() / "moex-issuers.json"


_issuers: dict | None = None
_lock = threading.Lock()


def _issuers_cache() -> dict:
    global _issuers
    if _issuers is None:
        p = _issuers_path()
        try:
            _issuers = json.loads(p.read_text()) if p.exists() else {}
        except ValueError:
            _issuers = {}
        _issuers.setdefault("codes", {})
        _issuers.setdefault("names", {})
    return _issuers


def _save_issuers() -> None:
    with _lock:
        p = _issuers_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_issuers_cache(), ensure_ascii=False))


def _search(q: str) -> list[dict]:
    r = fetch_json(SEARCH.format(q=quote(q)))["securities"]
    return [dict(zip(r["columns"], row)) for row in r["data"]]


def security(code: str, save: bool = True) -> dict:
    """{secid, isin, shortname, issuer, issuer_key, is_traded, type} of a trading code or ISIN (ISS search, cached)."""
    c = _issuers_cache()["codes"]
    if code not in c:
        try:
            rows = _search(code)
        except Exception:
            return {"secid": code, "issuer": "", "issuer_key": "", "is_traded": None}
        hit = next((r for r in rows if code in (r.get("secid"), r.get("isin"))), None)
        info = {"secid": hit["secid"], "isin": hit.get("isin") or "", "shortname": hit.get("shortname") or "",
                   "issuer": hit.get("emitent_title") or "", "issuer_key": issuer_key(hit.get("emitent_title") or ""),
                   "is_traded": hit.get("is_traded"), "type": hit.get("type") or "", "checked": time.time()} if hit else \
            {"secid": code, "isin": "", "shortname": "", "issuer": "", "issuer_key": "", "is_traded": None, "type": "",
             "checked": time.time()}
        with _lock:
            c[code] = info
        if save:
            _save_issuers()
    return c[code]


def prefetch(codes: list[str]) -> None:
    """Look the codes' issuers up side by side (ISS search), then save the cache once."""
    todo = [x for x in dict.fromkeys(codes) if x not in _issuers_cache()["codes"]]
    if todo:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda x: security(x, save=False), todo))
        _save_issuers()


def issuer_securities(issuer: str, save: bool = True) -> list[dict]:
    """Every security of an issuer named in the news: ISS search by its quoted name, kept when the issuer matches."""
    key = issuer_key(issuer)
    n = _issuers_cache()["names"]
    if key and key not in n:
        found: list[dict] = []
        for q in dict.fromkeys([core_name(issuer), key.split()[-1] if key else ""]):
            if len(q) < 3:
                continue
            try:
                rows = _search(q)
            except Exception:
                continue
            found = [{"secid": r["secid"], "isin": r.get("isin") or "", "type": r.get("type") or "",
                      "is_traded": r.get("is_traded")} for r in rows if issuer_key(r.get("emitent_title") or "") == key]
            if found:
                break
        with _lock:
            n[key] = found
        if save:
            _save_issuers()
    return n.get(key, [])


# ---------------------------------------------------------------------------- the stop list


def _user_dir() -> Path:
    if folder := os.environ.get("RAM_USER_DATA"):
        return Path(folder)
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "user" if (root / "pyproject.toml").exists() else Path.home() / ".config" / "ram"


def stoplist() -> list[dict]:
    p = _user_dir() / "stoplist.json"
    try:
        return json.loads(p.read_text()) if p.exists() else []
    except ValueError:
        return []


def save_stoplist(items: list[dict]) -> list[dict]:
    clean = []
    for it in items:
        code = str(it.get("code", "")).strip().upper()
        if not re.fullmatch(r"[A-Z0-9\-.]{2,20}", code):
            raise ValueError(f"код бумаги {code!r}: тикер или ISIN")
        day = str(it.get("date") or date.today().isoformat())[:10]
        date.fromisoformat(day)
        clean.append({"code": code, "reason": str(it.get("reason", ""))[:300], "date": day})
    p = _user_dir() / "stoplist.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean, ensure_ascii=False, indent=1))
    return clean


def stop_events() -> list[Event]:
    return [Event(id=0, date=s["date"], kind="stoplist", level="exclude", scope="security", title="стоп-лист",
                  codes=[s["code"]], reason=s.get("reason") or "добавлено вручную") for s in stoplist()]


# ---------------------------------------------------------------------------- checks


def check(codes: list[str], events: list[Event] | None = None, today: str | None = None) -> dict[str, dict]:
    """For each code (ticker or ISIN): status exclude / warn / ok, the events behind it (newest first), the issuer."""
    today = today or date.today().isoformat()
    events = events if events is not None else all_events()[0]
    prefetch(codes)
    return {code: classify(code, security(code), events, today) for code in codes}


def exits(events: list[Event] | None = None, shares_only: bool = True) -> dict[str, list[tuple[str, str, Event]]]:
    """Point in time: code -> [(from, to, event)] - the security is out of the portfolio after `from` (the news day:
    sold on the next trading day) until `to`. Issuer-wide events reach every security of the issuer."""
    events = events if events is not None else all_events()[0]
    names = {e.issuer for e in events if e.level == "exclude" and e.scope == "issuer" and e.issuer}
    todo = [x for x in names if issuer_key(x) not in _issuers_cache()["names"]]
    if todo:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda x: issuer_securities(x, save=False), todo))
        _save_issuers()
    out: dict[str, list[tuple[str, str, Event]]] = {}
    for e in events:
        if e.level != "exclude" or e.kind == "not_traded":
            continue
        codes = set(e.codes)
        if e.scope == "issuer" and e.issuer:
            for s in issuer_securities(e.issuer):
                if not shares_only or s.get("type") in ("common_share", "preferred_share", "depositary_receipt"):
                    codes.add(s["secid"])
        end = (date.fromisoformat(e.date) + timedelta(days=EXCLUDE_DAYS)).isoformat()
        for c in codes:
            out.setdefault(c, []).append((e.date, end, e))
    for c in out:
        out[c].sort(key=lambda x: x[0])
    return out


def excluded(spans: list[tuple[str, str, Event]] | None, day: str) -> Event | None:
    """The event keeping a security out on `day` (news strictly before it), or None."""
    for a, b, e in spans or []:
        if a < day <= b:
            return e
    return None


def feed(days: int = 90, level: str | None = None) -> dict:
    evs, cov = all_events()
    lo = (date.today() - timedelta(days=days)).isoformat()
    rows = [e.as_dict() for e in evs if e.date >= lo and (level is None or e.level == level)]
    return {"coverage": cov, "events": rows}
