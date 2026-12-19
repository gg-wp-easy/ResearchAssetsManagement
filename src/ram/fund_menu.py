"""Today's interchangeable securities for the w50 plan. No user preference or order is written here."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import account, bondpolicy, book


def build(d, o, mk, settings) -> dict:
    # Each sleeve is independent of the other one. Use the same lots, events, picks and issues
    # as the daily exporter. The OFZ choice is always a fund, never another RB futures position.
    s = replace(settings, bonds="fund")
    t = len(d.dates) - 1
    scen = book.Scenarios(d, "9999")
    held = {"held": np.array([[.2, .3, .5, 0.]])}
    menu = {"version": 1, "equity": {}, "bonds": {}}
    for side, choices, col, kinds in [
        ("equity", book.EQUITY, 0, ("share", "index")),
        ("bonds", book.BONDS, 1, ("bond_issue", "bond")),
    ]:
        for key, _ in choices:
            variant = replace(o, equity="mcftr", bonds="ofz")
            variant = replace(variant, **{side: key})
            try:
                bk = book.assemble(d, variant)
                if not book.ready(bk, t)[col]:
                    continue
                beta = book.decide(d, bk, t, held["held"][0, :3], scen)["betas"][col]
                rows = account._plan_rows(account.plan(d, variant, mk, s, held))
                rows = [dict(r, weight=r["weight"] / held["held"][0, col]) for r in rows if r["kind"] in kinds]
                if not rows or not np.isfinite(beta) or any(
                    r["price"] <= 0 or r["lot"] < 1 or (r["kind"] != "bond_issue" and r["code"] not in mk.shares)
                    for r in rows
                ):
                    continue
                if side == "equity" and key != "mcftr":
                    # TQBR also includes funds, including the very same money fund held as cash.
                    # Restrict individual picks to common and preferred stock before splitting equally.
                    if any(not mk.shares[r["code"]].get("sec_type") for r in rows):
                        continue
                    rows = [r for r in rows if mk.shares[r["code"]]["sec_type"] in ("1", "2")]
                    if not rows:
                        continue
                    for row in rows:
                        row["weight"] = 1. / len(rows)
                menu[side][key] = {"rows": rows, "beta": beta}
            except (KeyError, ValueError, ArithmeticError):
                continue  # never substitute another rule when data for this variant are missing
    if "own" in menu["bonds"]:
        menu["cb_modes"] = _cb_modes(d, o, mk, s, held, scen, t)
    # Loss contributions are linear in the three weights. Keep vectors grouped by scenario,
    # including each historical window, so the bot can re-evaluate the limit at every split.
    moves = scen.sleeve_moves(d.pos[o.trend][t], 1., 1.)
    if not np.isfinite(moves).all() or not menu["equity"] or not menu["bonds"]:
        raise ValueError("Incomplete fund data")
    menu["scenarios"] = [{"label": item["label"], "moves": moves[scen.group == i].tolist()}
                         for i, item in enumerate(scen.items)]
    return menu


def _cb_modes(d, o, mk, settings, held, scen, t) -> dict:
    """Rebuild the own issues and measure each mix against the same OFZ benchmark as the base plan."""
    policy = d.bond_policy or {}
    options = {}
    variant = replace(o, equity="mcftr", bonds="own")
    eligible = account.without_exits(policy.get("today", {}))
    for mode, title in bondpolicy.REGIMES:
        try:
            mix = policy["cb_mixes"][mode]
            if not mix or not all(eligible.get(k) for k in mix):
                continue
            data = replace(d, bond_policy={**policy, "today": eligible, "mix": mix, "title": title, "regime": mode},
                           returns={**d.returns, "bonds:own": d.returns[f"bonds:cb_{mode}"]})
            bk = book.assemble(data, variant)
            if not book.ready(bk, t)[1]:
                continue
            beta = book.decide(data, bk, t, held["held"][0, :3], scen)["betas"][1]
            rows = account._plan_rows(account.plan(data, variant, mk, settings, held))
            rows = [dict(r, weight=r["weight"] / held["held"][0, 1]) for r in rows if r["kind"] == "bond_issue"]
            if not rows or not np.isfinite(beta) or any(r["price"] <= 0 or r["lot"] < 1 for r in rows):
                continue
            options[mode] = {"title": title, "mix": mix, "rows": rows, "beta": beta}
        except (KeyError, ValueError, ArithmeticError):
            continue
    return options
