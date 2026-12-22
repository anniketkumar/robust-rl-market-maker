import numpy as np
import pytest

from robust_mm.baselines.quotes import symmetric
from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.eval.metrics import summarise, worst_share_mean
from robust_mm.params import MarketParams


def test_worst_share_averages_only_the_lowest_profits():
    assert worst_share_mean(np.arange(100.0)) == pytest.approx(2.0)


def test_summary_pieces_add_up():
    p = MarketParams()
    ep = simulate(symmetric(0.1, p), p, draw_shocks(np.random.default_rng(0), p.n_steps, 100))
    s = summarise(ep)
    assert s["spread_capture"] + s["inventory_pnl"] == pytest.approx(s["mean_pnl"])
    assert s["score"] < s["mean_pnl"]
    fills = ep.bid_filled.sum() + ep.ask_filled.sum()
    assert s["fills_per_episode"] == pytest.approx(fills / 100)
