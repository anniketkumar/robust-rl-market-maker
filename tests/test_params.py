import pytest

from robust_mm.params import MarketParams, penalty_from_risk_aversion


def test_default_episode_lasts_one_unit_of_time():
    assert MarketParams().horizon == pytest.approx(1.0)


def test_default_penalty_matches_risk_aversion_of_one_tenth():
    p = MarketParams()
    assert penalty_from_risk_aversion(0.1, p.sigma) == pytest.approx(p.phi)
