import numpy as np
import pytest

from robust_mm.envs.numpy_env import Shocks, draw_shocks, fill_probability, simulate
from robust_mm.params import MarketParams


def constant_quotes(distance):
    return lambda step, q, signal: (np.full(q.shape, distance), np.full(q.shape, distance))


def test_two_steps_match_a_hand_calculation():
    p = MarketParams(n_steps=2)
    # Buy at 0.5 below the mid, the price rises by 1; then sell at 0.5 above, and it falls by 1.
    move = 1 / (p.sigma * np.sqrt(p.dt))
    shocks = Shocks(
        bid=np.array([[0.0], [1.0]]),
        ask=np.array([[1.0], [0.0]]),
        price=np.array([[move], [-move]]),
        signal=np.zeros((3, 1)),
    )
    ep = simulate(constant_quotes(0.5), p, shocks)

    assert ep.inventory[:, 0].tolist() == [0, 1, 0]
    assert ep.mid[:, 0] == pytest.approx([100, 101, 100])
    # Bought at 99.5 and sold at 101.5.
    assert ep.pnl[0] == pytest.approx(2.0)
    assert ep.spread_capture.sum() == pytest.approx(1.0)
    assert ep.score[0] == pytest.approx(2.0 - p.phi * p.dt)


def test_profit_equals_cash_plus_the_value_of_the_inventory():
    p = MarketParams()
    ep = simulate(constant_quotes(0.7), p, draw_shocks(np.random.default_rng(0), p.n_steps, 50))
    cash = (
        ep.ask_filled * (ep.mid[:-1] + ep.ask_distance)
        - ep.bid_filled * (ep.mid[:-1] - ep.bid_distance)
    ).sum(axis=0)
    np.testing.assert_allclose(ep.pnl, cash + ep.inventory[-1] * ep.mid[-1], atol=1e-9)


def test_fill_rate_matches_the_formula():
    p = MarketParams()
    n = 2_000
    ep = simulate(constant_quotes(0.7), p, draw_shocks(np.random.default_rng(1), p.n_steps, n))
    expected = fill_probability(np.array(0.7), p)
    standard_error = np.sqrt(expected * (1 - expected) / (n * p.n_steps))
    assert abs(ep.bid_filled.mean() - expected) < 4 * standard_error
    assert abs(ep.ask_filled.mean() - expected) < 4 * standard_error


def test_inventory_never_passes_its_cap():
    p = MarketParams(q_max=2)
    ep = simulate(constant_quotes(0.0), p, draw_shocks(np.random.default_rng(2), p.n_steps, 100))
    assert np.abs(ep.inventory).max() == 2


def test_wrong_number_of_steps_is_rejected():
    p = MarketParams()
    with pytest.raises(ValueError, match="steps"):
        simulate(constant_quotes(0.7), p, draw_shocks(np.random.default_rng(3), 10, 1))
