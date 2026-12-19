"""Compatibility import for laboratory reports. The shared model lives in nk-research."""
from nk_research.bondpolicy import (  # noqa: F401
    BASE, CANDIDATES, CAP, MIN_MONTHS, POLICY_WEEKS, PRIOR, REGIME_TITLES, REGIMES, RISK_AVERSION,
    SHRINK_MONTHS, SWITCH_COST, TO_PRIOR, describe, dynamic_blend, monthly, optimum, regimes, walk_forward,
)
