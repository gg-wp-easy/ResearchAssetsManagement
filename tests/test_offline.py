import json

import pytest

from ram import account, events, net, store, universe


def test_offline_cache_does_not_download(monkeypatch, tmp_path):
    monkeypatch.setenv("RAM_OFFLINE", "1")
    monkeypatch.setenv("RAM_DATA", str(tmp_path))
    monkeypatch.setattr(net.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(ConnectionError):
        net.fetch("https://example.invalid/")
    monkeypatch.setattr(universe, "week_session", lambda *_: pytest.fail("missing week fetched"))
    assert universe.load_weeks(year_from=2025) == {}
    old = {"TEST": {"price": 7, "lot": 3}}
    store._path("json:iss-tqbr-specs").write_text(json.dumps({"fetched": 0, "value": old}))
    assert account.share_specs() == old
    assert "sec_type" not in account.share_specs()["TEST"]


def test_profile_uses_private_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("RAM_USER_DATA", str(tmp_path))
    assert events._user_dir() == tmp_path
    assert account._path() == tmp_path / "account.json"
