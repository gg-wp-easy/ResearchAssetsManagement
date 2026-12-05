"""Exchange events (events.py): issuer-wide reach, point-in-time exits, the check of codes, and the portfolio's exit in
a study and in the book's equity sleeve. Parsing the exchange's decisions is tested with it in nk-research."""
from datetime import date, timedelta

import numpy as np

from ram import events

def ev(kind: str, day: str, codes: list[str], issuer: str = "", eid: int = 9) -> events.Event:
    _, level, scope = events.KINDS[kind]
    return events.Event(id=eid, date=day, kind=kind, level=level, scope=scope, title="t", issuer=issuer,
                        issuer_key=events.issuer_key(issuer), codes=codes)


def test_exits_reach_the_issuers_shares_and_are_point_in_time(monkeypatch):
    monkeypatch.setattr(events, "issuer_securities", lambda name, save=True: [
        {"secid": "EUTR", "type": "common_share"}, {"secid": "RU000A1061K1", "type": "exchange_bond"}])
    ex = events.exits([ev("default", "2026-08-05", ["RU000A1061K1"], 'ПАО "ЕвроТранс"'),
                       ev("jump", "2026-10-28", ["LSRG"])])
    assert set(ex) == {"EUTR", "RU000A1061K1"}  # the bond's default takes the shares out; a warning takes nothing
    spans = ex["EUTR"]
    assert events.excluded(spans, "2026-08-05") is None  # the news day itself: still held
    assert events.excluded(spans, "2026-08-06").kind == "default"
    later = (date(2026, 8, 5) + timedelta(days=events.EXCLUDE_DAYS + 1)).isoformat()
    assert events.excluded(spans, later) is None


def test_check_matches_code_and_issuer(monkeypatch):
    info = {"EUTR": {"secid": "EUTR", "isin": "RU000A1002V2", "issuer": 'ПАО "ЕвроТранс"', "issuer_key": "евротранс",
                     "is_traded": 1, "shortname": "ЕвроТранс"},
            "SBER": {"secid": "SBER", "isin": "RU0009029540", "issuer": 'ПАО "Сбербанк России"',
                     "issuer_key": "сбербанк россии", "is_traded": 1, "shortname": "Сбербанк"},
            "OLD": {"secid": "OLD", "isin": "", "issuer": "", "issuer_key": "", "is_traded": 0, "shortname": ""}}
    monkeypatch.setattr(events, "security", lambda code, save=True: info[code])
    monkeypatch.setattr(events, "prefetch", lambda codes: None)
    evs = [ev("default", "2026-08-05", ["RU000A1061K1"], 'ПАО "ЕвроТранс"'), ev("crash", "2026-11-09", ["EUTR"])]
    r = events.check(["EUTR", "SBER", "OLD"], evs, today="2026-11-26")
    assert r["EUTR"]["status"] == "exclude" and [e["kind"] for e in r["EUTR"]["events"]] == ["default", "crash"]
    assert r["SBER"]["status"] == "ok"
    assert r["OLD"]["status"] == "exclude" and r["OLD"]["events"][0]["kind"] == "not_traded"


def test_study_exit_sells_the_next_day_and_spreads_the_weight(monkeypatch):
    from ram import study
    from ram.assets import AssetSpec, Basket
    from ram.rule import Params, portfolio_weights
    T = 10
    dates = [(date(2026, 8, 3) + timedelta(days=i)).isoformat() for i in range(T)]
    specs = [AssetSpec(id="moex:shares:EUTR", weight=0.5), AssetSpec(id="moex:shares:SBER", weight=0.5)]
    b = Basket(specs=specs, labels=["ЕвроТранс", "Сбербанк"], names=["", ""], dates=dates, E=np.ones((T, 2)),
               R=np.zeros((T, 2)), P=np.ones((T, 2)), alive=np.ones((T, 2), bool), ppy=252)
    e = ev("default", "2026-08-05", ["EUTR"], 'ПАО "ЕвроТранс"')
    monkeypatch.setattr(events, "all_events", lambda refresh=True: ([e], {"from": "2024-11-13"}))
    monkeypatch.setattr(events, "check", lambda codes, evs=None, today=None: {
        c: {"status": "exclude" if c == "EUTR" else "ok", "issuer": "", "events": []} for c in codes})
    monkeypatch.setattr(events, "exits", lambda evs=None, shares_only=True: {"EUTR": [("2026-08-05", "2028-08-04", e)]})
    out = study.apply_events(b, "exit")
    k = dates.index("2026-08-06")  # the first trading day after the news: held through its close
    assert out["assets"][0]["sold"] == "2026-08-06" and out["masked"]
    assert b.alive[:k + 1, 0].all() and not b.alive[k + 1:, 0].any() and b.alive[:, 1].all()
    w = portfolio_weights(b, Params(signal="weights"))
    assert w[k, 0] == 0.5 and w[k + 1, 1] == 1.0  # its weight goes to the rest
