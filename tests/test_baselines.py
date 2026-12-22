import numpy as np
import pytest

from robust_mm.baselines.quotes import avellaneda_stoikov, glft, glft_skew, symmetric
from robust_mm.envs.numpy_env import View, draw_shocks, simulate
from robust_mm.params import MarketParams

GAMMA = 0.1
P = MarketParams()


def test_as_quotes_match_the_published_formula():
    # Reservation price and spread, worked out for q = 1 at the start of an episode.
    bid, ask = avellaneda_stoikov(GAMMA, P)(View(0, np.array([1])))
    spread = 0.1 * 4 * 1 + 20 * np.log(1 + 0.1 / 1.5)
    assert bid[0] + ask[0] == pytest.approx(spread)
    assert (bid[0] - ask[0]) / 2 == pytest.approx(0.4)


@pytest.mark.parametrize("make_policy", [avellaneda_stoikov, glft])
def test_long_inventory_sells_more_eagerly(make_policy):
    policy = make_policy(GAMMA, P)
    bid, ask = policy(View(0, np.array([-1, 0, 1])))
    assert bid[0] < bid[1] < bid[2]
    assert ask[0] > ask[1] > ask[2]
    np.testing.assert_allclose(bid, ask[::-1])  # buying and selling are mirror images


def test_symmetric_quotes_ignore_inventory():
    bid, ask = symmetric(GAMMA, P)(View(0, np.array([-5, 0, 5])))
    assert np.ptp(bid) == 0
    np.testing.assert_array_equal(bid, ask)


def test_quotes_never_cross_the_mid():
    q = np.arange(-P.q_max, P.q_max + 1)
    for make_policy in (avellaneda_stoikov, glft):
        bid, ask = make_policy(GAMMA, P)(View(0, q))
        assert min(bid.min(), ask.min()) >= 0


def test_glft_shifts_far_less_than_as():
    assert glft_skew(GAMMA, P) == pytest.approx(0.0517, abs=1e-4)


def test_as_gives_up_a_little_profit_for_much_less_risk():
    shocks = draw_shocks(np.random.default_rng(0), P.n_steps, 5_000)
    sym = simulate(symmetric(GAMMA, P), P, shocks).pnl
    inv = simulate(avellaneda_stoikov(GAMMA, P), P, shocks).pnl
    assert 0.9 * sym.mean() < inv.mean() < sym.mean()
    assert inv.std() < 0.6 * sym.std()
