"""The network: nothing of the future gets into the features, the training or the decisions."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ram.neural import judge, macro, model as M, panel as P, train as T  # noqa: E402


def walk(T_: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(np.cumsum(rng.normal(0, 0.01, (T_, n)), axis=0))


def fake_panel(W: int = 700, seed: int = 0, signal: float = 0.0) -> P.Panel:
    """Sixteen world assets and the Russian sleeves of noise; `signal`: how much of next week's return r5 tells."""
    rng = np.random.default_rng(seed)
    kinds = ["equity", "equity", "equity_em", "sector", "bond", "bond", "credit", "gold", "commodity", "fx", "fx", "trend",
             "trend", "near_money", "equity", "realty"]
    ids = [f"w{i}" for i in range(len(kinds))] + P.RUSSIA + P.RUSSIA_EXTRA
    cls = np.array([P.CLASSES.index(k) for k in kinds] + [P.CLASSES.index(P.RU_CLASS[i]) for i in P.RUSSIA + P.RUSSIA_EXTRA])
    names = P.PRICE + P.MACRO + P.GEO
    N = len(ids)
    X = rng.normal(size=(W, N, len(names))).astype(np.float32)
    R = rng.normal(0, 0.02, (W, N))
    R[1:] += signal * 0.02 * X[:-1, :, names.index("r5")]
    V = np.full((W, N), np.log(0.02 * 52 ** 0.5)) + rng.normal(0, 0.2, (W, N))
    V[-4:] = np.nan
    from datetime import date, timedelta
    weeks = [(date(2006, 1, 6) + timedelta(days=7 * k)).isoformat() for k in range(W)]
    return P.Panel(ids=ids, cls=cls, weeks=weeks, R=R, X=X, names=names, C=P.covariances(R), V=V,
                   E60=np.full((W, N), np.log(0.02 * 52 ** 0.5)), cash=np.full(W, 0.001))


def test_price_features_do_not_see_the_future():
    E = walk(1000, 3)
    a, _ = P.price_features(E, np.zeros(3, int))
    E2 = E.copy()
    E2[900:] *= np.linspace(1, 5, 100)[:, None]
    b, _ = P.price_features(E2, np.zeros(3, int))
    for k in a:
        np.testing.assert_allclose(a[k][:900], b[k][:900], err_msg=k)
        assert np.isfinite(a[k][800]).all()


def test_covariance_uses_the_past_weeks_only():
    R = np.random.default_rng(1).normal(0, 0.02, (300, 4))
    R[:100, 3] = np.nan
    a = P.covariances(R)
    R2 = R.copy()
    R2[200:] *= 10
    np.testing.assert_array_equal(a[:200], P.covariances(R2)[:200])
    assert np.isnan(a[100 + P.MIN_WEEKS - 2, 3, 3]) and np.isfinite(a[100 + P.MIN_WEEKS - 1, 3, 3])
    np.testing.assert_allclose(a[250, 0, 0], R[95:251, 0].var() * 52, rtol=1e-5)
    np.testing.assert_allclose(a[250, 0, 1], 0.8 * np.cov(R[95:251, :2].T, bias=True)[0, 1] * 52, rtol=1e-5)


def test_a_month_is_known_only_after_it_is_published():
    v = macro.monthly({"2022-01": 1.0, "2022-02": 2.0, "2021-12": 0.0}, ["2022-02-09", "2022-02-10", "2022-03-09", "2022-03-10"], 10)
    assert v.tolist() == [0.0, 1.0, 1.0, 2.0]
    assert macro._next_month("2021-12", 15) == "2022-01-15"
    assert macro._lagged(["2022-02-24"], 7) == ["2022-03-03"]


def test_the_official_rate_belongs_to_the_day_it_was_set():
    from types import SimpleNamespace
    s = SimpleNamespace(dates=["2022-02-24", "2022-02-25", "2022-02-26"], values=np.array([80.4, 86.9, 83.5]))
    days, v = P.set_day(s)
    assert dict(zip(days, v)) == {"2022-02-24": 86.9, "2022-02-25": 83.5}


def test_standardization_uses_the_training_weeks_only():
    p = fake_panel(400)
    a = T.Data(p, ["price"], 200, "cpu")
    p.X[200:] += 100
    b = T.Data(p, ["price"], 200, "cpu")
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.X[:200].numpy(), b.X[:200].numpy())


def test_stretches_stay_inside_their_period():
    p = fake_panel(500)
    d = T.Data(p, ["price"], 300, "cpu")
    for lo, hi in ((0, 300), (300, 400)):
        s = T.Sampler(d, lo, hi, 0.35, 1)
        got = [s.basket() for _ in range(300)]
        assert min(a for a, _ in got) >= lo and max(a for a, _ in got) + T.STRETCH <= hi
        assert all(len(set(b)) == T.N_ASSETS for _, b in got)
        ru = set(p.cols(P.RUSSIA + P.RUSSIA_EXTRA))
        assert all(set(b) <= ru or not set(b) & ru for _, b in got)  # a basket is Russian or the world's, not mixed


def test_a_decision_sees_only_its_past():
    torch.manual_seed(0)
    net = M.Net(3, 5, len(P.CLASSES), M.Config())
    for q in net.parameters():
        torch.nn.init.normal_(q, std=0.3)
    net.eval()
    x = torch.randn(2, 60, 6, 5)
    cls = torch.randint(0, len(P.CLASSES), (2, 6))
    on = torch.ones(2, 60, 6, dtype=torch.bool)
    a = net(x, cls, on)
    y = x.clone()
    y[:, 40:] += 3.0
    b = net(y, cls, on)
    for u, v in zip(a, b):
        torch.testing.assert_close(u[:, :, :40], v[:, :, :40])
        assert not torch.allclose(u[:, :, 40], v[:, :, 40])
    y = x.clone()
    y[:, :20] += 3.0  # the field is 27 weeks: week 46 sees weeks 20..46
    torch.testing.assert_close(net(y, cls, on)[0][:, :, 20 + M.FIELD - 1:], a[0][:, :, 20 + M.FIELD - 1:])


def test_the_networks_of_an_ensemble_are_independent():
    net = M.Net(4, 5, len(P.CLASSES), M.Config(dropout=0.0))
    for q in net.parameters():
        torch.nn.init.normal_(q, std=0.3)
    out = net(torch.randn(2, 40, 6, 5), torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 40, 6, dtype=torch.bool))[0]
    out[1].sum().backward()
    for q in (q for q in net.parameters() if q.grad is not None):  # the other two outputs were not used
        g = q.grad.reshape(4, -1).abs().sum(dim=1)
        assert g[0] == g[2] == g[3] == 0


def test_the_untrained_network_is_the_base():
    p = fake_panel(400)
    d = T.Data(p, ["price"], 200, "cpu")
    b = T.Sampler(d, 0, 200, 0.35, 1).batch(8)
    net = M.Net(2, d.X.shape[2], len(P.CLASSES), M.Config()).eval()
    _, gain = T.losses(net, b, M.Config())
    torch.testing.assert_close(gain, torch.zeros_like(gain), atol=1e-6, rtol=0)


def test_equal_risk_shares_match_the_books_own():
    R = np.random.default_rng(3).normal(0, [0.03, 0.01, 0.02, 0.005], (200, 4))
    R[:, 1] += 0.4 * R[:, 0]
    cov = P.covariances(R)[-1].astype(float)
    np.testing.assert_allclose(M.erc(torch.tensor(cov), 0.10).numpy(), P.base_weights(cov), atol=1e-4)


def test_costs_are_paid_on_the_change_from_the_drifted_weights():
    w = np.array([[0.5, 0.2], [0.5, 0.2], [0.2, 0.2]])
    r = np.array([[0.1, 0.0], [0.0, 0.0], [0.05, -0.1]])
    x, turn = judge.book(w, r, cost=0.01)
    d0 = np.array([0.5 * 1.1, 0.2]) / 1.05
    assert turn == pytest.approx([0, np.abs(w[1] - d0).sum(), 0.3])
    assert x == pytest.approx([0.05, -0.01 * turn[1], 0.01 - 0.02 - 0.003])


def test_the_bootstrap_knows_a_better_series():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, 400)
    assert judge.bootstrap(a + 0.002, a) > 0.99
    assert judge.bootstrap(a, a + 0.002) < 0.01
