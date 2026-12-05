"""Scenarios of the trade bot's book: its hypothetical joint moves and the defaults for any basket.

The crisis windows and their moves (`WINDOWS`, `window_moves`, `crisis_table`, `scenario_moves`) moved to nk-research
(nk-platform/libs/nk-research) and are re-exported here: the lab is a sandbox that takes the models from the platform.
"""
from __future__ import annotations

import numpy as np
from nk_research.scenarios import NO_EXIT, WINDOWS, crisis_table, scenario_moves, window_moves

from .assets import Basket

__all__ = ["BOT_HYPOTHETICAL", "NO_EXIT", "WINDOWS", "crisis_table", "default_hypothetical", "scenario_moves",
           "window_moves"]

BOT_HYPOTHETICAL = [  # the trade bot's main book: yuan, gold in rubles, the MOEX index, the OFZ index
    ("дефолт как в 1998 (месяц без выхода)", [1.50, 1.50, -0.60, -0.40]),
    ("санкции и девальвация, биржа закрыта 2 недели", [0.35, 0.30, -0.40, -0.15]),
    ("глобальный обвал, нефть −50%", [0.15, 0.12, -0.20, -0.06]),
    ("внеплановая ставка +5 п.п.", [-0.04, -0.03, -0.10, -0.08]),
    ("резкое укрепление рубля", [-0.20, -0.20, 0.05, 0.05]),
    ("мир и снятие санкций", [-0.12, -0.12, 0.25, 0.08]),
    ("золото −15% за день", [0.01, -0.14, 0.0, 0.0]),
]


def default_hypothetical(b: Basket, sigma: np.ndarray) -> list[dict]:
    if [s.id for s in b.specs] == ["cbr:CNY", "yahoo:GLD", "moex:index:MCFTR", "moex:index:RGBITR"]:
        return [{"label": label, "moves": moves} for label, moves in BOT_HYPOTHETICAL]
    n = b.n
    out = [
        {"label": "всё −20% за день (обвал без выхода)", "moves": [-0.20] * n},
        {"label": "всё +20% за день (короткие против)", "moves": [0.20] * n},
        {"label": "всё −40%: биржа закрыта месяц", "moves": [-0.40] * n},
    ]
    if np.isfinite(sigma).all():
        out.append({"label": "6 дневных сигм вниз у каждого", "moves": [round(-6 * float(s), 4) for s in sigma]})
    return out
