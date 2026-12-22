import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.eval.plots import plot_episode
from robust_mm.params import MarketParams


def test_episode_plot_shows_every_fill():
    p = MarketParams()
    ep = simulate(
        lambda step, q, signal: (np.full(q.shape, 0.7), np.full(q.shape, 0.7)),
        p,
        draw_shocks(np.random.default_rng(0), p.n_steps, 1),
    )
    fig = plot_episode(ep, p)
    # The shaded band is also a collection, so pick the scatters out by label.
    points = {c.get_label(): len(c.get_offsets()) for c in fig.axes[0].collections}
    assert points["Bought"] == ep.bid_filled.sum()
    assert points["Sold"] == ep.ask_filled.sum()
    plt.close(fig)
