from __future__ import annotations

import numpy as np
import pytest

from ram.assets import despike, excess_index
from ram.bootstrap import path_drawdowns
from ram.rule import CONTROLS
from ram.sources import _stitch
from datetime import date


def test_bootstrap_control_lowers_the_drawdown():
    rng = np.random.default_rng(5)
    paths = rng.normal(0.0003, 0.012, (2000, 756))
    none = path_drawdowns(paths, CONTROLS[0])
    linear = path_drawdowns(paths, CONTROLS[3])
    assert (linear > 0.25).mean() < (none > 0.25).mean()


def test_excess_index_pays_the_carry_per_calendar_day():
    days = ["2024-01-05", "2024-01-08"]  # Friday -> Monday: three days of carry
    e = excess_index(days, np.array([100.0, 100.0]), np.array([0.365, 0.365]))
    assert e[-1] == pytest.approx(1 - 0.003)


def test_despike_drops_a_flip_and_keeps_a_crash():
    rng = np.random.default_rng(6)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    days = [str(i) for i in range(300)]
    bad = px.copy()
    bad[150] *= 1.4  # a bad print
    _, clean, n = despike(days, bad)
    assert n == 1 and len(clean) == 299
    crash = px.copy()
    crash[200:] *= 0.6  # a real fall stays
    _, kept, n = despike(days, crash)
    assert n == 0


def test_stitch_adds_no_jump_at_the_roll():
    a = {"2024-01-02": 100.0, "2024-01-03": 101.0, "2024-01-04": 102.0}
    b = {"2024-01-03": 110.0, "2024-01-04": 111.0, "2024-01-05": 112.0}
    days, values, last = _stitch({"A": a, "B": b}, {"A": date(2024, 1, 10), "B": date(2024, 3, 10)}, 7)
    assert last == "B"
    r = np.diff(np.log(values))
    assert np.abs(r).max() < 0.02  # 101 -> 110 is not a return
    assert values[-1] == 112.0
