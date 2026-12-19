"""The laboratory must run the same policy calculation as the NK platform."""
from nk_research import bondpolicy as shared

from ram import bondpolicy, bonds


def test_shared_rate_model():
    assert bondpolicy.regimes is shared.regimes
    assert bonds.bp.walk_forward is shared.walk_forward
