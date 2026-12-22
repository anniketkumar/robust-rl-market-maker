"""The best possible policy for the simple market, by dynamic programming.

The price is a random walk, so only the inventory and the time left matter. Working
backwards from the last step gives the best expected score from every inventory, and
with it an exact yardstick for a learned agent. "Exact" means up to the grid of quote
distances that is searched.
"""

from dataclasses import dataclass

import numpy as np

from robust_mm.envs.numpy_env import Policy, View, fill_probability
from robust_mm.params import MarketParams

DEFAULT_GRID = np.linspace(0, 6, 601)


@dataclass(frozen=True)
class Solution:
    value: np.ndarray  # (steps + 1, inventories): best expected score from here on
    bid_distance: np.ndarray  # (steps, inventories)
    ask_distance: np.ndarray
    q_max: int

    @property
    def score(self) -> float:
        """Best expected score of a whole episode, starting with no inventory."""
        return float(self.value[0, self.q_max])

    def policy(self) -> Policy:
        def policy(view: View) -> tuple[np.ndarray, np.ndarray]:
            column = view.inventory + self.q_max
            return self.bid_distance[view.step, column], self.ask_distance[view.step, column]

        return policy


def best_quotes(
    after: np.ndarray,
    buy: np.ndarray,
    sell: np.ndarray,
    bid_fill: np.ndarray,
    ask_fill: np.ndarray,
    grid: np.ndarray,
    max_sweeps: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best bid, best ask and the resulting score for one step.

    `after` is the expected score from the end of the step if nothing fills. `buy` and `sell`
    are what a filled bid and a filled ask add to it, on top of the distance earned. The fill
    probabilities have one more axis, for the points of the grid.
    """

    def at(fill: np.ndarray, choice: np.ndarray) -> np.ndarray:
        return np.take_along_axis(fill, choice[..., None], axis=-1)[..., 0]

    # If both sides fill, the inventory does not change, so the two quotes interact through
    # the product of their probabilities. Improve one side at a time until neither changes.
    ask = np.zeros(after.shape, dtype=int)
    for _ in range(max_sweeps):
        p_ask = at(ask_fill, ask)
        bid = (bid_fill * (grid + (buy - p_ask * (buy + sell))[..., None])).argmax(axis=-1)
        p_bid = at(bid_fill, bid)
        new_ask = (ask_fill * (grid + (sell - p_bid * (buy + sell))[..., None])).argmax(axis=-1)
        converged = np.array_equal(new_ask, ask)
        ask = new_ask
        if converged:
            break
    else:
        raise RuntimeError("quotes did not settle")

    value = (
        after
        + p_bid * (grid[bid] + buy)
        + p_ask * (grid[ask] + sell)
        - p_bid * p_ask * (buy + sell)
    )
    return grid[bid], grid[ask], value


def inventory_gains(after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What holding one more unit, and one less, adds to the score. Inventory is the last axis."""
    buy = np.concatenate([after[..., 1:], after[..., -1:]], axis=-1) - after
    sell = np.concatenate([after[..., :1], after[..., :-1]], axis=-1) - after
    return buy, sell


def solve(p: MarketParams, grid: np.ndarray = DEFAULT_GRID) -> Solution:
    """Solve the market without a signal."""
    if p.signal_drift or p.signal_flow:
        raise ValueError("this market has a signal: use robust_mm.solver.signal")
    q = np.arange(-p.q_max, p.q_max + 1)
    # Probability of a fill for (inventory, grid point). It is zero at the inventory cap.
    bid_fill = fill_probability(grid, p) * (q < p.q_max)[:, None]
    ask_fill = fill_probability(grid, p) * (q > -p.q_max)[:, None]

    value = np.zeros((p.n_steps + 1, len(q)))
    bid = np.zeros((p.n_steps, len(q)))
    ask = np.zeros((p.n_steps, len(q)))
    for i in reversed(range(p.n_steps)):
        after = value[i + 1] - p.phi * q**2 * p.dt
        bid[i], ask[i], value[i] = best_quotes(
            after, *inventory_gains(after), bid_fill, ask_fill, grid
        )
    return Solution(value, bid, ask, p.q_max)
