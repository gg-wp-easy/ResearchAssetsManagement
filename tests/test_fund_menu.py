import json

import numpy as np
from test_account import fake_market, with_futures

from ram import account, book


def test_fund_export_offline(monkeypatch, tmp_path):
    d = with_futures()
    d.pos["main_guard"] = d.pos["main"]
    d.returns["trend:main_guard"] = d.returns["trend:main"]
    for key, _ in book.EQUITY:
        d.returns["equity:" + key] = d.returns["equity:composite"]
        d.picks[key] = {0: ["TEST", "OTHER", "LQDT"]}
    for key, _ in book.BONDS:
        d.returns["bonds:" + key] = d.returns["bonds:ofz"]
    issue = dict(secid="FAKE", name="bond", face=1000, price=95, accint=15, ytm=0.1, duration=2)
    d.bond_policy = dict(mix={"ofz_short": 1.0}, today={"ofz_short": [issue]},
                         regime="x", title="test", since="2015-01-01", key=0)
    d.bond_policy["today"]["corp_float"] = [dict(issue, secid="FLOAT")]
    d.bond_policy["cb_mixes"] = {"tight": {"corp_float": 1.}, "hold": {"corp_float": .4, "ofz_short": .6},
                                  "ease": {"ofz_ladder": 1.}}
    for key in ("tight", "hold", "ease"):
        d.returns[f"bonds:cb_{key}"] = d.returns["bonds:own"]
    mk = fake_market(d, 1_000)
    mk.shares = {k: {"lot": 10, "price": 5, "sec_type": "J"} for k in ("TEST", "OTHER", "SBGB", "SBRB", "SBMX", "LQDT")}
    mk.shares["TEST"]["sec_type"] = "1"
    mk.shares["OTHER"]["sec_type"] = "2"
    mk.specs = {k: {"secid": k, "value": 1000, "margin_one": 1, "margin": 50} for k in account.FUTURES}
    monkeypatch.setattr(account, "load_settings", lambda: account.Settings(portfolio="w50", bonds="futures"))
    monkeypatch.setattr(account, "market", lambda _: mk)
    monkeypatch.setattr(book, "data", lambda _: d)
    monkeypatch.setattr(account, "_capital", lambda *args: None)
    monkeypatch.setattr(account.events, "check", lambda codes: {"TEST": {"status": "exclude"}})
    req = {"opts": {"trend": "main_guard", "bonds": "own", "start": "2015-01-01"}}
    p = account.write_export(tmp_path / "plan.json", req)
    menu = json.loads((tmp_path / "plan.json").read_text())["fund_menu"]
    assert set(menu["equity"]) == {"composite", "ew", "gbm", "mcftr"}
    assert set(menu["bonds"]) == {"ofz", "own", "corp"}
    assert menu["bonds"]["own"]["rows"][0]["accint"] == 15
    assert set(menu["cb_modes"]) == {"tight", "hold"}  # no eligible ladder issues
    assert menu["cb_modes"]["tight"]["rows"][0]["code"] == "FLOAT"
    assert [(r["code"], r["weight"]) for r in menu["cb_modes"]["hold"]["rows"]] == [("FAKE", .6), ("FLOAT", .4)]
    assert menu["bonds"]["own"]["rows"][0]["code"] == "FAKE" and p["bond_policy"]["mix"] == {"ofz_short": 1.}
    assert d.bond_policy["regime"] == "x"
    assert menu["bonds"]["ofz"]["rows"][0]["code"] == "SBGB"
    assert menu["equity"]["composite"]["rows"][0]["status"] == "exclude"
    assert [(r["code"], r["weight"]) for r in menu["equity"]["ew"]["rows"]] == [("TEST", .5), ("OTHER", .5)]
    assert menu["equity"]["mcftr"]["rows"][0]["weight"] == 1
    assert p["opts"]["bonds"] == "own" and p["bonds_mode"] == "own"
    assert np.allclose(menu["scenarios"][-1]["moves"], book.Scenarios(d, "9999").sleeve_moves(
        d.pos["main_guard"][-1], 1., 1.)[-2:], atol=1e-6)
    del mk.shares["SBGB"]
    assert "ofz" not in account.export(req)["fund_menu"]["bonds"]


def test_share_specs_keep_board_type(monkeypatch):
    def fetch(url):
        assert "SECTYPE" in url
        return {"securities": {"columns": ["SECID", "LOTSIZE", "PREVPRICE", "SECTYPE"],
                               "data": [["STOCK", 10, 4, "1"], ["CASH", 1, 200, "J"]]},
                "marketdata": {"columns": ["SECID"], "data": []}}
    monkeypatch.setattr(account, "fetch_json", fetch)
    monkeypatch.setattr(account.store, "cached_json", lambda _key, fn, _ttl: fn())
    assert [r["sec_type"] for r in account.share_specs().values()] == ["1", "J"]
