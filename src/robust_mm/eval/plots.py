"""Figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from robust_mm.envs.numpy_env import Episodes
from robust_mm.params import MarketParams

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_episode(episodes: Episodes, p: MarketParams, index: int = 0) -> Figure:
    """One episode: the mid-price, both quotes, every fill and the inventory.

    This is the first thing to look at when a policy misbehaves.
    """
    time = np.arange(p.n_steps + 1) * p.dt
    mid, inventory = episodes.mid[:, index], episodes.inventory[:, index]
    bid = mid[:-1] - episodes.bid_distance[:, index]
    ask = mid[:-1] + episodes.ask_distance[:, index]
    bought, sold = episodes.bid_filled[:, index], episodes.ask_filled[:, index]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    top.fill_between(time[:-1], bid, ask, step="post", color=GRID, label="Between bid and ask")
    top.plot(time, mid, color=INK, linewidth=1.5, label="Mid-price")
    markers = {"s": 45, "edgecolors": "white", "linewidths": 0.8, "zorder": 3}
    top.scatter(time[:-1][bought], bid[bought], marker="^", color=BLUE, label="Bought", **markers)
    top.scatter(time[:-1][sold], ask[sold], marker="v", color=ORANGE, label="Sold", **markers)
    top.set_ylabel("Price", color=MUTED)
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, frameon=False)

    bottom.step(time, inventory, where="post", color=INK, linewidth=1.5)
    bottom.axhline(0, color=MUTED, linewidth=0.8)
    bottom.set_ylabel("Inventory", color=MUTED)
    bottom.set_xlabel("Time", color=MUTED)
    for ax in (top, bottom):
        style_axis(ax)
    return fig


def plot_skew(quotes: dict[str, tuple[np.ndarray, np.ndarray]], q: np.ndarray) -> Figure:
    """How far each strategy moves its quotes against its inventory.

    `quotes` maps a strategy name to its bid and ask distances for each inventory in `q`.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.axhline(0, color=GRID, linewidth=0.8)
    for (name, (bid, ask)), color in zip(quotes.items(), (ORANGE, AQUA, BLUE), strict=False):
        ax.plot(q, (bid - ask) / 2, color=color, linewidth=2, label=name)
    ax.set_xlabel("Inventory", color=MUTED)
    ax.set_ylabel("Shift of both quotes", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_learned_quotes(
    learned: np.ndarray, optimal: np.ndarray, as_bid: np.ndarray, q: np.ndarray
) -> Figure:
    """Bid distance for each inventory: every trained agent against the best possible.

    `learned` is (seeds, inventories). The ask is the mirror image of the bid.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for i, bid in enumerate(learned):
        label = "PPO, one line per seed" if i == 0 else None
        ax.plot(q, bid, color=BLUE, linewidth=1.2, alpha=0.7, label=label)
    ax.plot(q, optimal, color=INK, linewidth=2, linestyle="--", label="Optimal")
    ax.plot(q, as_bid, color=ORANGE, linewidth=2, label="Avellaneda-Stoikov")
    ax.set_xlabel("Inventory", color=MUTED)
    ax.set_ylabel("Distance of the bid from the mid-price", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig
