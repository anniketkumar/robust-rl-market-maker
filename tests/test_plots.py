import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.eval.plots import animate_episodes, plot_episode
from robust_mm.params import MarketParams


def test_episode_plot_shows_every_fill():
    p = MarketParams()
    ep = simulate(
        lambda view: (np.full(view.inventory.shape, 0.7),) * 2,
        p,
        draw_shocks(np.random.default_rng(0), p.n_steps, 1),
    )
    fig = plot_episode(ep, p)
    # The shaded band is also a collection, so pick the scatters out by label.
    points = {c.get_label(): len(c.get_offsets()) for c in fig.axes[0].collections}
    assert points["Bought"] == ep.bid_filled.sum()
    assert points["Sold"] == ep.ask_filled.sum()
    plt.close(fig)


def test_animation_ends_with_the_whole_episode(tmp_path):
    p = MarketParams(n_steps=10)
    ep = simulate(
        lambda view: (np.full(view.inventory.shape, 0.7),) * 2,
        p,
        draw_shocks(np.random.default_rng(0), p.n_steps, 1),
    )
    animation = animate_episodes({"one": ep, "two": ep}, p, 0, hold=2)
    animation.save(tmp_path / "demo.gif", writer="pillow", dpi=40)
    fig = animation._fig
    assert fig.axes[-1].texts[0].get_text() == f"{ep.score[0]:.0f}"
    assert len(fig.axes[0].lines[0].get_xdata()) == p.n_steps + 1
    plt.close(fig)
