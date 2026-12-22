import numpy as np
import pytest

from robust_mm.baselines.quotes import avellaneda_stoikov
from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.eval.markouts import markouts
from robust_mm.params import MarketParams
from robust_mm.solver.evaluate import expected_score
from robust_mm.solver.optimal import solve
from robust_mm.solver.signal import solve_with_signal

PLAIN = MarketParams()
MARKET = MarketParams(signal_drift=10.0, signal_flow=0.5)


@pytest.fixture(scope="module")
def shocks():
    return draw_shocks(np.random.default_rng(0), PLAIN.n_steps, 5_000)


def test_signal_keeps_its_mean_variance_and_memory(shocks):
    signal = simulate(avellaneda_stoikov(0.1, MARKET), MARKET, shocks).signal
    assert np.abs(signal.mean(axis=1)).max() < 0.08
    assert np.abs(signal.var(axis=1) - 1).max() < 0.1
    after_20_steps = (signal[20:] * signal[:-20]).mean()
    assert after_20_steps == pytest.approx(MARKET.signal_memory**20, abs=0.02)


def test_informed_traders_do_not_change_the_average_number_of_orders(shocks):
    def fixed(step, q, signal):
        return np.full(q.shape, 2.0), np.full(q.shape, 2.0)

    # Far from the mid, where fill probabilities are small and proportional to the order flow.
    with_signal = simulate(fixed, MARKET, shocks).bid_filled.mean()
    without = simulate(fixed, PLAIN, shocks).bid_filled.mean()
    assert with_signal == pytest.approx(without, rel=0.03)


def test_markouts_are_zero_without_a_signal_and_negative_with_one(shocks):
    plain = markouts(simulate(avellaneda_stoikov(0.1, PLAIN), PLAIN, shocks), [1, 20])
    np.testing.assert_allclose(plain, 0, atol=0.01)
    picked_off = markouts(simulate(avellaneda_stoikov(0.1, MARKET), MARKET, shocks), [1, 20])
    assert picked_off[1] < picked_off[0] < 0
    assert picked_off[1] == pytest.approx(-0.136, abs=0.02)


def test_signal_solver_matches_the_exact_one_when_the_signal_is_useless(shocks):
    # The same grid, so both choose from the same quotes.
    grid = np.linspace(0, 6, 121)
    policy = solve_with_signal(PLAIN, n_signals=5, grid=grid)
    q = np.arange(-PLAIN.q_max, PLAIN.q_max + 1)
    rows = [policy(i, q, np.full(len(q), 0.3)) for i in range(PLAIN.n_steps)]
    bid, ask = (np.stack(side) for side in zip(*rows, strict=True))
    assert expected_score(bid, ask, PLAIN) == pytest.approx(solve(PLAIN, grid).score, abs=1e-6)


def test_using_the_signal_beats_ignoring_it(shocks):
    informed = simulate(solve_with_signal(MARKET), MARKET, shocks)
    blind = simulate(solve(PLAIN).policy(), MARKET, shocks)
    gain = informed.score - blind.score
    assert gain.mean() > 20
    assert markouts(informed, [20])[0] > 0 > markouts(blind, [20])[0]


def test_exact_solver_refuses_a_market_with_a_signal():
    with pytest.raises(ValueError, match="signal"):
        solve(MARKET)
