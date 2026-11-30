"""The forward test (forward.py) on a synthetic panel: frozen entries, the weeks they count from, the costs, the verdicts."""
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from ram import book, forward, universe

W = 40
DATES = [(date(2026, 1, 2) + timedelta(weeks=k)).isoformat() for k in range(W)]  # Fridays
TICKERS = ["A", "B", "C", "D"]
WEEKLY = {"A": 0.01, "B": 0.0, "C": -0.01, "D": 0.02}


def _panel() -> universe.Panel:
    R = np.tile(np.array([WEEKLY[t] for t in TICKERS]), (W, 1))
    R[0] = np.nan
    ones = np.ones((W, len(TICKERS)))
    return universe.Panel(dates=DATES, tickers=TICKERS, names={}, P=ones, V=ones, R=R, D=0 * ones,
                          covered=np.ones(len(TICKERS), bool))


def _data(picks: dict[str, dict[int, list[str]]]) -> book.Data:
    index = np.full(W, 0.005)
    index[0] = np.nan
    return book.Data(dates=DATES, ends=[], returns={"equity:mcftr": index}, picks=picks, pos={}, mkt=np.zeros((W, 2)),
                     scenarios=[], names={}, notes=[], panel_to=DATES[-1])


def _at(k: int) -> datetime:  # 07:30 MSK on the Monday after week k
    d = date.fromisoformat(DATES[k]) + timedelta(days=3)
    return datetime(d.year, d.month, d.day, 4, 30, tzinfo=UTC)


@pytest.fixture
def panel(monkeypatch):
    p = _panel()
    monkeypatch.setattr(forward.universe, "panel", lambda *a, **k: p)
    return p


def test_an_entry_counts_from_the_week_after_it_was_recorded(tmp_path, panel):
    j = tmp_path / "journal.json"
    d = _data({"composite": {4: ["A", "B"]}, "gbm": {4: ["B", "D"]}, "ew": {4: TICKERS}})
    got = forward.record(d, j, now=_at(5))
    assert got["added"] == ["composite", "gbm", "ew", "mcftr"] and got["formed"] == DATES[4]
    r = forward.series(forward.load(j), "composite", panel, d.returns["equity:mcftr"], 0.002)
    s = DATES.index(next(x for x in DATES if x > _at(5).date().isoformat()))  # the week the entry was recorded in
    assert s == 6 and np.isnan(r[: s + 1]).all()
    assert r[s + 1] == pytest.approx(0.005)  # A +1% and B 0, equal weights; no entry cost on the first entry
    a, b = 1.01 ** (W - 1 - s - 1), 1.0  # drifting weights in the last week
    assert r[-1] == pytest.approx((0.5 * a * 1.01 + 0.5 * b) / (0.5 * a + 0.5 * b) - 1)
    idx = forward.series(forward.load(j), "mcftr", panel, d.returns["equity:mcftr"], 0.002)
    assert idx[s + 1] == pytest.approx(1.005 * (1 - forward.INDEX_FUND_DRAG) ** (1 / book.WEEKS) - 1)


def test_the_next_entry_pays_for_the_names_it_replaces(tmp_path, panel):
    j = tmp_path / "journal.json"
    forward.record(_data({"composite": {4: ["A", "B"]}}), j, now=_at(5))
    forward.record(_data({"composite": {4: ["A", "B"], 12: ["A", "C"]}}), j, now=_at(13))
    r = forward.series(forward.load(j), "composite", panel, np.zeros(W), 0.002)
    assert r[15] == pytest.approx(0.0 - 2 * 0.002 * 0.5)  # A +1%, C −1%; half the names replaced
    assert r[14] > 0  # the week the second entry was recorded in still belongs to the first


def test_entries_are_never_rewritten_and_revisions_are_named(tmp_path, panel):
    j = tmp_path / "journal.json"
    forward.record(_data({"composite": {4: ["A", "B"]}}), j, now=_at(5))
    d = _data({"composite": {4: ["A", "D"]}})  # the same decision computed differently today
    again = forward.record(d, j, now=_at(6))
    assert again["added"] == [] and again["missing"] == ["gbm", "ew"]  # composite and the index are there already
    entry = next(e for e in forward.load(j)["entries"] if e["variant"] == "composite")
    assert entry["picks"] == ["A", "B"]
    assert forward.revisions(forward.load(j), d) == [{"variant": "composite", "formed": DATES[4], "added": ["D"],
                                                      "removed": ["B"]}]


def test_no_old_decision_is_added_afterwards(tmp_path, panel):
    j = tmp_path / "journal.json"
    forward.record(_data({"composite": {4: ["A"], 12: ["B"]}}), j, now=_at(13))
    assert {e["formed"] for e in forward.load(j)["entries"]} == {DATES[12]}


def test_the_verdicts_follow_the_rules_fixed_in_advance():
    h = forward.Hypothesis("x", "x", "composite", "gbm", "2026-11-30", 12, 24, 2.0, -2.0, "взять", "оставить")
    rng = np.random.default_rng(0)

    def months(n):
        return [f"{2027 + k // 12}-{k % 12 + 1:02d}" for k in range(n)]
    base = rng.normal(0.01, 0.03, 30)
    assert forward.verdict(h, months(6), base[:6], base[:6] + 0.02)["status"] == "collecting"
    assert forward.verdict(h, months(12), base[:12], base[:12] + 0.02 + rng.normal(0, 0.005, 12))["status"] == "adopt"
    assert forward.verdict(h, months(12), base[:12], base[:12] - 0.02 + rng.normal(0, 0.005, 12))["status"] == "reject"
    noise = rng.normal(0, 0.02, 30)
    noise -= noise.mean()  # no edge at all
    assert forward.verdict(h, months(14), base[:14], base[:14] + noise[:14] - noise[:14].mean())["status"] == "continue"
    out = forward.verdict(h, months(24), base[:24], base[:24] + noise[:24] - noise[:24].mean())
    assert out["status"] == "reject" and "не доказано" in out["text"]


def test_report_and_its_summary_for_the_plan(tmp_path, panel):
    j = tmp_path / "journal.json"
    d = _data({"composite": {4: ["A", "B"]}, "gbm": {4: ["B", "D"]}, "ew": {4: TICKERS}})
    forward.record(d, j, now=_at(5))
    rep = forward.report(j, d, 0.002)
    assert [v["key"] for v in rep["variants"]] == list(forward.VARIANTS)
    gbm = next(v for v in rep["variants"] if v["key"] == "gbm")
    assert gbm["return"] == pytest.approx(np.prod([(1 + x) for x in forward.series(
        forward.load(j), "gbm", panel, d.returns["equity:mcftr"], 0.002)[7:]]) - 1)
    ml = next(h for h in rep["hypotheses"] if h["key"] == "stocks_ml")
    assert ml["months"] >= 4 and ml["candidate_return"] > ml["base_return"] and ml["status"] == "collecting"
    s = forward.summary(rep)
    assert s["entries"] == 4 and s["revisions"] == 0 and {h["key"] for h in s["hypotheses"]} == {"stocks_ml", "stocks_index"}
    assert set(s["hypotheses"][0]) >= {"title", "months", "min_months", "status", "text", "t"}


def test_an_empty_journal_says_how_it_starts(tmp_path, panel):
    rep = forward.report(tmp_path / "none.json", _data({"composite": {}}), 0.002)
    assert rep["entries"] == 0 and rep["notes"] and all(h["status"] == "collecting" for h in rep["hypotheses"])
