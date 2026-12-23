"""Figures."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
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


# Each strategy keeps its color and line style in every figure that compares them.
STRATEGY_STYLES = {
    "Near-optimal with signal": {"color": INK, "linestyle": "--"},
    "PPO with signal": {"color": BLUE},
    "PPO without signal": {"color": AQUA},
    "Avellaneda-Stoikov": {"color": ORANGE},
}


def plot_signal_value(strengths: Sequence[float], scores: dict[str, list[np.ndarray]]) -> Figure:
    """Mean score as the signal gets stronger. Bands run from the worst seed to the best."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for name, line in STRATEGY_STYLES.items():
        ax.plot(strengths, [s.mean() for s in scores[name]], linewidth=2, label=name, **line)
        low, high = ([f(s) for s in scores[name]] for f in (np.min, np.max))
        ax.fill_between(strengths, low, high, color=line["color"], alpha=0.2, linewidth=0)
    ax.set_xlabel("How strongly the signal moves the price", color=MUTED)
    ax.set_ylabel("Score", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_markouts(horizons: Sequence[int], moves: dict[str, np.ndarray]) -> Figure:
    """Average price move in the market maker's favour after each trade."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for name, line in STRATEGY_STYLES.items():
        ax.plot(horizons, moves[name].mean(axis=1), linewidth=2, label=name, **line)
    ax.set_xlabel("Steps after the trade", color=MUTED)
    ax.set_ylabel("Average price move in our favour", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_memory_gain(strengths: Sequence[float], gains: dict[str, list[np.ndarray]]) -> Figure:
    """Points gained by using the past. Bands run from the worst seed to the best."""
    styles = {
        "Filter and solver": {"color": INK, "linestyle": "--"},
        "PPO with GRU": {"color": "#6a4ce2"},
        "PPO with averages": {"color": "#f2a600"},
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for name, line in styles.items():
        ax.plot(strengths, [g.mean() for g in gains[name]], linewidth=2, label=name, **line)
        low, high = ([f(g) for g in gains[name]] for f in (np.min, np.max))
        ax.fill_between(strengths, low, high, color=line["color"], alpha=0.2, linewidth=0)
    ax.set_xticks(strengths)
    ax.set_xlabel("How strongly the hidden signal moves the price", color=MUTED)
    ax.set_ylabel("Score gained over PPO without memory", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_worst_case(
    attacks: Sequence[float], lines: dict[str, np.ndarray], best: np.ndarray, limit: float
) -> Figure:
    """Worst-case score for each strength of attack. Bands run from the worst seed to the best.

    `lines` maps each agent to its scores, as (seeds, attacks). `best` is the best possible
    score at each strength, and `limit` the strongest attack met in training.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.plot(attacks, best, color=INK, linestyle="--", linewidth=2, label="Best possible")
    for (name, scores), color in zip(
        lines.items(), (BLUE, AQUA, "#f2a600", "#ec4647"), strict=True
    ):
        ax.plot(attacks, scores.mean(axis=0), color=color, linewidth=2, label=name)
        ax.fill_between(
            attacks, scores.min(axis=0), scores.max(axis=0), color=color, alpha=0.2, linewidth=0
        )
    ax.axvline(limit, color=MUTED, linewidth=0.8, linestyle=":", label="Strongest in training")
    ax.set_xlabel("Strongest drift the opponent may use", color=MUTED)
    ax.set_ylabel("Worst-case score", color=MUTED)
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_toughness(
    conditions: Sequence[str], scores: dict[str, list[np.ndarray]], best: float
) -> Figure:
    """Score against the most harmful opponent, by training condition. Small dots are seeds.

    `scores` maps "no memory" and "memory" to one array of seeds for each condition.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    rows = np.arange(len(conditions))[::-1]
    offsets = (0.15, -0.15)
    for (name, seeds), color, offset in zip(
        scores.items(), (BLUE, "#ec4647"), offsets, strict=True
    ):
        for row, x in zip(rows, seeds, strict=True):
            ax.scatter(x, np.full(len(x), row + offset), s=16, color=color, alpha=0.4, linewidth=0)
        means = [x.mean() for x in seeds]
        ax.scatter(means, rows + offset, s=70, color=color, label=name.capitalize(), zorder=3)
    ax.axvline(best, color=INK, linestyle="--", linewidth=1.5, label="Best possible")
    ax.set_yticks(rows, conditions)
    ax.set_xlabel("Score against the most harmful opponent", color=MUTED)
    ax.legend(frameon=False, loc="lower left")
    style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return fig


def plot_forecast(points: dict[str, np.ndarray], days: dict[str, list[np.ndarray]]) -> Figure:
    """Left: actual moves against forecast ones. Right: how much is explained on each unseen day.

    `points` maps each market to (groups, 2) forecast and actual moves. `days` maps each model to
    its test days and its later days.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    names = {"SOLUSDT": "Solana", "BTCUSDT": "Bitcoin"}
    edge = max(np.abs(p[:, 0]).max() for p in points.values()) * 1.05
    left.plot([-edge, edge], [-edge, edge], color=INK, linestyle="--", linewidth=1, label="Perfect")
    for (market, p), color in zip(points.items(), (BLUE, "#ec4647"), strict=True):
        left.scatter(*p.T, s=28, color=color, label=names[market], zorder=3)
    left.set_xlabel("Forecast move over 1 second (bp)", color=MUTED)
    left.set_ylabel("Actual move (bp)", color=MUTED)

    for (model, (test, later)), color in zip(days.items(), (AQUA, BLUE, "#ec4647"), strict=True):
        x = np.arange(len(test) + len(later)) + 1.0
        x[len(test) :] += 1.5  # the later week is three months on
        right.plot(x[: len(test)], test, "o-", color=color, markersize=4, label=model)
        right.plot(x[len(test) :], later, "o-", color=color, markersize=4)
    right.set_xticks([7.5, 19.5], ["6 to 19 December 2023", "18 to 24 March 2024"])
    right.set_ylabel("Solana moves explained (%)", color=MUTED)
    right.set_ylim(bottom=min(0, right.get_ylim()[0]))
    for ax in (left, right):
        ax.legend(frameon=False)
        style_axis(ax)
    return fig


def plot_reality(earned: dict[str, np.ndarray], profits: dict[str, tuple[float, float]]) -> Figure:
    """Left: what a fill earns at each distance. Right: profit in the simulator and on real days.

    `earned` maps each source to (distances, 2). `profits` maps each strategy to its profit in the
    standard simulator and on the test days.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    distance = earned["earned"][:, 0]
    left.plot(distance, distance, color=BLUE, linewidth=2, label="Standard simulator")
    corrected = earned["earned in corrected simulator"]
    left.plot(*corrected.T, color=AQUA, linewidth=2, label="Corrected simulator")
    left.plot(*earned["earned"].T, "o-", color="#ec4647", linewidth=2, label="Real market")
    left.axhline(0, color=MUTED, linewidth=0.8)
    left.set_xlabel("Distance of the quote from the mid-price (bp)", color=MUTED)
    left.set_ylabel("Earned for each fill after one second (bp)", color=MUTED)
    left.legend(frameon=False)
    style_axis(left)

    rows = np.arange(len(profits))[::-1]
    simulated, real = np.array(list(profits.values())).T
    right.hlines(rows, real, simulated, color=GRID, linewidth=2)
    right.scatter(simulated, rows, s=50, color=BLUE, label="Standard simulator", zorder=3)
    right.scatter(real, rows, s=50, color="#ec4647", label="Real days, never seen", zorder=3)
    right.axvline(0, color=MUTED, linewidth=0.8)
    right.set_yticks(rows, list(profits))
    right.set_xlabel("Profit before fees (bp for each 200 seconds)", color=MUTED)
    right.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    style_axis(right)
    right.grid(axis="y", visible=False)
    right.grid(axis="x", color=GRID, linewidth=0.8)
    return fig


def plot_tradeoff(
    curve: np.ndarray,
    factors: Sequence[float],
    penalties: dict[float, np.ndarray],
    trained: dict[str, np.ndarray],
    best: float,
) -> Figure:
    """Score in calm markets against the score under the worst attack.

    `curve` is (penalties, 2) for the exact best policy of each penalty in `factors`. The other
    arrays are (seeds, 2): agents trained with each penalty, and under each training condition.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    ax.axhline(best, color=INK, linestyle="--", linewidth=1.5, label="Best possible under attack")
    ax.plot(*curve.T, color=MUTED, linewidth=1.5, label="Exact optimum for each penalty")
    for factor, (calm, worst) in zip(factors, curve, strict=True):
        if factor in penalties and worst > 0:
            ax.annotate(
                f"x{factor:g}",
                (calm, worst),
                xytext=(8, 4) if worst < best - 5 else (0, 14),  # beside the drop, above the top
                textcoords="offset points",
                color=MUTED,
                fontsize=9,
            )
    dots = np.concatenate(list(penalties.values()))
    ax.scatter(*dots.T, s=22, color=MUTED, alpha=0.6, linewidth=0, label="PPO, changed penalty")
    colors = (BLUE, AQUA, "#f2a600", "#ec4647", "#8a5cd6")
    for (name, x), color in zip(trained.items(), colors, strict=True):
        ax.scatter(*x.T, s=40, color=color, label=f"PPO, {name[0].lower()}{name[1:]}", zorder=3)
    ax.set_ylim(0, best + 4)
    ax.set_xlabel("Score in calm markets", color=MUTED)
    ax.set_ylabel("Score under the worst attack", color=MUTED)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    style_axis(ax)
    return fig


def animate_episodes(
    episodes: dict[str, Episodes], p: MarketParams, index: int, stride: int = 2, hold: int = 30
) -> FuncAnimation:
    """The same episode for several strategies, side by side.

    Each column shows the price with both quotes and every fill, the inventory and the score so
    far. `hold` extra frames at the end leave time to read the result.
    """
    time = np.arange(p.n_steps + 1)
    fig, axes = plt.subplots(
        3,
        len(episodes),
        figsize=(11, 6.2),
        sharex=True,
        sharey="row",
        squeeze=False,
        height_ratios=[3, 1.2, 1.2],
        layout="constrained",
    )
    columns = []
    for (name, e), (top, middle, bottom) in zip(episodes.items(), axes.T, strict=True):
        mid = e.mid[:, index]
        data = {
            "mid": mid,
            "bid": mid[:-1] - e.bid_distance[:, index],
            "ask": mid[:-1] + e.ask_distance[:, index],
            "bought": e.bid_filled[:, index],
            "sold": e.ask_filled[:, index],
            "inventory": e.inventory[:, index],
        }
        earned = (e.spread_capture + e.inventory_pnl - e.penalty)[:, index]
        data["score"] = np.concatenate([[0], np.cumsum(earned)])
        top.set_title(name, color=INK, fontsize=12)
        lines = {
            "mid": top.plot([], [], color=INK, linewidth=1.5, label="Price")[0],
            "bid": top.plot([], [], color=BLUE, linewidth=0.8, alpha=0.6)[0],
            "ask": top.plot([], [], color=ORANGE, linewidth=0.8, alpha=0.6)[0],
            "bought": top.plot([], [], "^", color=BLUE, markersize=5, label="Bought")[0],
            "sold": top.plot([], [], "v", color=ORANGE, markersize=5, label="Sold")[0],
            "inventory": middle.plot([], [], color=INK, linewidth=1.5, drawstyle="steps-post")[0],
            "score": bottom.plot([], [], color=INK, linewidth=1.5)[0],
        }
        label = bottom.text(0.02, 0.85, "", transform=bottom.transAxes, va="top", color=INK)
        for ax in (middle, bottom):
            ax.axhline(0, color=MUTED, linewidth=0.8)
        for ax in (top, middle, bottom):
            style_axis(ax)
        columns.append((data, lines, label))

    def limits(*names: str) -> tuple[float, float]:
        values = np.concatenate([data[name] for data, _, _ in columns for name in names])
        margin = 0.06 * (np.ptp(values) + 1e-9)
        return values.min() - margin, values.max() + margin

    axes[0, 0].set(xlim=(0, p.n_steps), ylim=limits("bid", "ask", "mid"))
    axes[1, 0].set_ylim(limits("inventory"))
    axes[2, 0].set_ylim(limits("score"))
    for ax, text in zip(axes[:, 0], ("Price", "Inventory", "Score so far"), strict=True):
        ax.set_ylabel(text, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("Step", color=MUTED)
    axes[0, 0].legend(frameon=False, loc="upper left", ncols=3, fontsize=9)

    def draw(frame: int) -> None:
        now = min((frame + 1) * stride, p.n_steps)
        for data, lines, label in columns:
            for name in ("mid", "inventory", "score"):
                lines[name].set_data(time[: now + 1], data[name][: now + 1])
            for name in ("bid", "ask"):
                lines[name].set_data(time[:now], data[name][:now])
            for name, quote in (("bought", "bid"), ("sold", "ask")):
                filled = np.flatnonzero(data[name][:now])
                lines[name].set_data(filled, data[quote][filled])
            label.set_text(f"{data['score'][now]:.0f}")

    n_frames = -(-p.n_steps // stride) + hold
    return FuncAnimation(fig, draw, frames=n_frames)
