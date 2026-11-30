"""Forward test (2026-11-30, ROADMAP.md): the lab's monthly decisions frozen the day they are made and scored only on the
weeks after - the one check no fitting to the history can reach.

* record(): every new month-end decision of each VARIANTS sleeve - the four-factor picks the plan holds, the ML boosting's,
  all 100 names, the index - goes into the journal with the time it was recorded. An entry is never rewritten and an old
  decision is never added afterwards: the journal starts the day it is first written. The server's daily plan records
  (`ram account --export ПЛАН --forward ЖУРНАЛ`, scripts/vps/install.sh), so do `ram forward --record`.
* report(): each variant's weekly return from its own entries - equal weights drifting until the next entry, 2 x cost on
  the names replaced, the index less its fund's lag - counted from the week after the one in which the entry was recorded
  (that week was half known). The HYPOTHESES compare a candidate with the base month by month on rules fixed in advance:
  the months it needs, the t of the mean monthly difference to switch, the months after which it is dropped unproven.
* revisions(): a recorded decision the lab computes differently today - a data revision or a look-ahead bug - is named.

Not here: a share sold on an exchange event inside the month (the plan does it; the picks were made without such shares).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import book, universe

JOURNAL_VERSION = 1
VARIANTS = {"composite": "4 фактора (сейчас в плане)", "gbm": "ML-бустинг", "ew": "все 100 поровну",
            "mcftr": "индекс MCFTR фондом"}
PICKED = ("composite", "gbm", "ew")  # the variants that hold names; mcftr is the index series
INDEX_FUND_DRAG = 0.013  # a year: SBMX behind MCFTR over 4 years of its unit prices (README «Мой счёт»)
STATUS = {"collecting": "копим данные", "continue": "неясно, продолжаем", "adopt": "кандидат лучше",
          "reject": "остаёмся на базе"}


@dataclass(frozen=True)
class Hypothesis:
    """A candidate against the base (what the plan does now), with the verdict's rules fixed on `since`: the candidate
    replaces the base only when it proves itself (t >= adopt_t after min_months); t <= drop_t after min_months or no
    proof by max_months keeps the base."""

    key: str
    title: str
    base: str
    candidate: str
    since: str
    min_months: int
    max_months: int
    adopt_t: float
    drop_t: float
    if_adopt: str
    if_reject: str


HYPOTHESES = (
    Hypothesis("stocks_ml", "Отбор акций: ML-бустинг вместо четырёх факторов", "composite", "gbm", "2026-11-30",
               12, 24, 2.0, -2.0, "перейти на ML-отбор (equity=gbm в плане)", "оставить четыре фактора"),
    Hypothesis("stocks_index", "Индексный фонд вместо отбора акций", "composite", "mcftr", "2026-11-30",
               12, 36, 2.0, -2.0, "держать акции индексным фондом (equity=mcftr)", "оставить отбор"),
)


def default_path() -> Path:
    """RAM_FORWARD, else data/forward/journal.json of the repository (outside git; scripts/vps/push.sh does not touch it)."""
    env = os.environ.get("RAM_FORWARD")
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    base = root / "data" if (root / "pyproject.toml").exists() else Path.home() / ".config" / "ram"
    return base / "forward" / "journal.json"


def load(path: Path | str) -> dict:
    p = Path(path)
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": JOURNAL_VERSION, "started": None, "entries": []}
    if not isinstance(j, dict) or not isinstance(j.get("entries"), list):
        raise ValueError(f"{p}: не журнал проверки вперёд")
    return j


def _save(path: Path | str, j: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def _commit() -> str | None:
    """The code that made the decision: REMOTE_DIR/COMMIT on the server (push.sh), else git."""
    root = Path(__file__).resolve().parents[2]
    try:
        return (root / "COMMIT").read_text().strip()[:12] or None
    except OSError:
        pass
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def latest_formed(d: book.Data) -> int | None:
    """The week of the latest month-end decision of the plan's selection."""
    return max(d.picks.get("composite", {}), default=None)


def record(d: book.Data, path: Path | str, now: datetime | None = None) -> dict:
    """Appends the latest decision of every variant not in the journal yet. Returns {"added": [...], "missing": [...]}."""
    j = load(path)
    t = latest_formed(d)
    if t is None:
        return {"added": [], "missing": list(VARIANTS), "formed": None}
    formed = d.dates[t]
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    have = {(e["variant"], e["formed"]) for e in j["entries"]}
    commit = _commit()
    added, missing = [], []
    for v in VARIANTS:
        if (v, formed) in have:
            continue
        if v in PICKED:
            picks = d.picks.get(v, {}).get(t)
            if not picks:
                missing.append(v)
                continue
        else:
            picks = []
        j["entries"].append({"variant": v, "formed": formed, "recorded": stamp, "panel_to": d.panel_to,
                             "picks": sorted(picks), "commit": commit})
        added.append(v)
    if added:
        j["started"] = j.get("started") or stamp[:10]
        j["version"] = JOURNAL_VERSION
        _save(path, j)
    return {"added": added, "missing": missing, "formed": formed}


def _start(dates: list[str], recorded: str) -> int | None:
    """The week in which an entry was recorded: its returns count from the next week on."""
    day = recorded[:10]
    return next((i for i, x in enumerate(dates) if x > day), None)


def series(j: dict, variant: str, p: universe.Panel, index: np.ndarray, cost: float) -> np.ndarray:
    """W weekly returns of `variant` from its journal entries; NaN where it was not live."""
    W = len(p.dates)
    r = np.full(W, np.nan)
    live: dict[int, dict] = {}
    for e in sorted((e for e in j["entries"] if e["variant"] == variant), key=lambda e: (e["formed"], e["recorded"])):
        s = _start(p.dates, e["recorded"])
        if s is not None:
            live[s] = e  # two entries recorded in one week: the later decision
    starts = sorted(live)
    col = {tk: i for i, tk in enumerate(p.tickers)}
    prev: set[str] | None = None
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else W - 1
        if end <= s:
            continue
        e = live[s]
        if variant not in PICKED:
            x = index[s + 1:end + 1]
            r[s + 1:end + 1] = (1 + x) * (1 - INDEX_FUND_DRAG) ** (1 / book.WEEKS) - 1
            continue
        names = [tk for tk in e["picks"] if tk in col]
        if not names:
            continue
        cols = np.array([col[tk] for tk in names])
        v = np.full(len(cols), 1 / len(cols))
        for w in range(s + 1, end + 1):
            rw = np.nan_to_num(p.R[w, cols])  # a share off the board: held at its last price, as the lab does
            r[w] = float(v @ (1 + rw) / v.sum() - 1)
            v = v * (1 + rw)
        held = set(names)
        if prev:  # the first entry is what the account holds already: no entry cost
            r[s + 1] -= 2 * cost * (1 - len(held & prev) / len(held))
        prev = held
    return r


def _months(dates: list[str], a: np.ndarray, b: np.ndarray, today_month: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Monthly compounded returns of the weeks both series were live; the month in progress left out."""
    by: dict[str, list[int]] = {}
    for w in np.flatnonzero(np.isfinite(a) & np.isfinite(b)):
        by.setdefault(dates[w][:7], []).append(int(w))
    months = [m for m in sorted(by) if m < today_month]
    ma = np.array([np.prod(1 + a[by[m]]) - 1 for m in months])
    mb = np.array([np.prod(1 + b[by[m]]) - 1 for m in months])
    return months, ma, mb


def verdict(h: Hypothesis, months: list[str], base: np.ndarray, cand: np.ndarray) -> dict:
    """The rules of `h` on the monthly returns: status (collecting, continue, adopt, reject) and the numbers behind it."""
    n = len(months)
    diff = cand - base
    t = None
    if n >= 3 and diff.std(ddof=1) > 0:
        t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(n)))
    if n < h.min_months:
        status, text = "collecting", f"копим данные: {n} из {h.min_months} мес."
    elif t is not None and t >= h.adopt_t:
        status, text = "adopt", f"кандидат лучше (t = {t:.1f} ≥ {h.adopt_t:g}): {h.if_adopt}"
    elif t is not None and t <= h.drop_t:
        status, text = "reject", f"кандидат хуже (t = {t:.1f}): {h.if_reject}"
    elif n >= h.max_months:
        status, text = "reject", f"за {h.max_months} мес. преимущество не доказано: {h.if_reject}"
    else:
        status, text = "continue", (f"неясно (t = {t:.1f}), продолжаем до {h.max_months} мес." if t is not None
                                    else f"неясно, продолжаем до {h.max_months} мес.")
    return {"months": n, "from": months[0] if months else None, "to": months[-1] if months else None,
            "base_return": float(np.prod(1 + base) - 1) if n else None,
            "candidate_return": float(np.prod(1 + cand) - 1) if n else None,
            "diff_month": float(diff.mean()) if n else None, "t": t, "status": status, "text": text}


def revisions(j: dict, d: book.Data) -> list[dict]:
    """Recorded decisions the lab computes differently today (the same formation week, other names)."""
    at = {x: i for i, x in enumerate(d.dates)}
    out = []
    for e in j["entries"]:
        if e["variant"] not in PICKED or e["formed"] not in at:
            continue
        now = d.picks.get(e["variant"], {}).get(at[e["formed"]])
        if now is None:
            continue
        was, cur = set(e["picks"]), set(now)
        if was != cur:
            out.append({"variant": e["variant"], "formed": e["formed"], "added": sorted(cur - was),
                        "removed": sorted(was - cur)})
    return out


def report(path: Path | str | None = None, d: book.Data | None = None, cost: float | None = None) -> dict:
    """The journal scored on the panel's weeks: the variants, the hypotheses' verdicts, the revisions."""
    path = Path(path) if path else default_path()
    j = load(path)
    cost = book.Opts().cost if cost is None else cost
    d = d or book.data(cost)
    p = universe.panel()
    if p.dates != d.dates:
        raise ValueError("панель недель и блоки собраны на разные даты: перезапустите расчёт")
    index = d.returns["equity:mcftr"]
    runs = {v: series(j, v, p, index, cost) for v in VARIANTS}
    today_month = p.dates[-1][:7]
    variants = []
    for v, title in VARIANTS.items():
        x = runs[v]
        ok = np.flatnonzero(np.isfinite(x))
        variants.append({"key": v, "title": title, "weeks": int(len(ok)),
                         "from": p.dates[int(ok[0]) - 1] if len(ok) else None,
                         "return": float(np.prod(1 + x[ok]) - 1) if len(ok) else None,
                         "entries": sum(1 for e in j["entries"] if e["variant"] == v)})
    hyps = []
    for h in HYPOTHESES:
        months, b, c = _months(p.dates, runs[h.base], runs[h.candidate], today_month)
        hyps.append({**asdict(h), "base_title": VARIANTS[h.base], "candidate_title": VARIANTS[h.candidate],
                     **verdict(h, months, b, c)})
    last = max((e["formed"] for e in j["entries"]), default=None)
    return {"file": str(path), "started": j.get("started"), "panel_to": p.dates[-1], "last_formed": last,
            "entries": len(j["entries"]), "variants": variants, "hypotheses": hyps, "revisions": revisions(j, d),
            "notes": ([] if j["entries"] else ["журнал пуст: первое решение запишет план на сервере "
                                               "(ram account --export … --forward …) или ram forward --record"])}


def summary(rep: dict) -> dict:
    """The part of the report that goes into the bot's plan (and the app): the hypotheses and how far they are."""
    keep = ("key", "title", "base_title", "candidate_title", "since", "min_months", "max_months", "adopt_t", "months",
            "from", "to", "base_return", "candidate_return", "diff_month", "t", "status", "text")
    return {"started": rep["started"], "last_formed": rep["last_formed"], "panel_to": rep["panel_to"],
            "entries": rep["entries"], "revisions": len(rep["revisions"]),
            "hypotheses": [{k: h.get(k) for k in keep} for h in rep["hypotheses"]]}
