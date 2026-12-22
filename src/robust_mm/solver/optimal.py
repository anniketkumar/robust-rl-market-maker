"""The best possible policy for the simple market, by dynamic programming.

The price is a random walk, so only the inventory and the time left matter. Working
backwards from the last step gives the best expected score from every inventory, and
with it an exact yardstick for a learned agent. "Exact" means up to the grid of quote
distances that is searched.
"""

from dataclasses import dataclass

import numpy as np

from robust_mm.envs.numpy_env import Policy, fill_probability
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
        def policy(step: int, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            column = q + self.q_max
            return self.bid_distance[step, column], self.ask_distance[step, column]

        return policy


def solve(p: MarketParams, grid: np.ndarray = DEFAULT_GRID, max_sweeps: int = 50) -> Solution:
    q = np.arange(-p.q_max, p.q_max + 1)
    n = len(q)
    # Probability of a fill for (inventory, grid point). It is zero at the inventory cap.
    bid_fill = fill_probability(grid, p) * (q < p.q_max)[:, None]
    ask_fill = fill_probability(grid, p) * (q > -p.q_max)[:, None]

    value = np.zeros((p.n_steps + 1, n))
    best_bid = np.zeros((p.n_steps, n), dtype=int)
    best_ask = np.zeros((p.n_steps, n), dtype=int)
    rows = np.arange(n)
    ask = np.zeros(n, dtype=int)

    for i in reversed(range(p.n_steps)):
        # Expected score after this step, for each inventory held once the fills are done.
        after = value[i + 1] - p.phi * q**2 * p.dt
        buy = np.append(after[1:], after[-1]) - after  # gain from holding one more
        sell = np.append(after[0], after[:-1]) - after  # gain from holding one less

        # If both sides fill, the inventory does not change, so the two quotes interact
        # through the product of their probabilities. Improve one side at a time until
        # neither changes.
        for _ in range(max_sweeps):
            p_ask = ask_fill[rows, ask]
            bid = (bid_fill * (grid + (buy - p_ask * (buy + sell))[:, None])).argmax(axis=1)
            p_bid = bid_fill[rows, bid]
            new_ask = (ask_fill * (grid + (sell - p_bid * (buy + sell))[:, None])).argmax(axis=1)
            converged = np.array_equal(new_ask, ask)
            ask = new_ask
            if converged:
                break
        else:
            raise RuntimeError(f"quotes did not settle at step {i}")

        p_bid, p_ask = bid_fill[rows, bid], ask_fill[rows, ask]
        value[i] = (
            after
            + p_bid * (grid[bid] + buy)
            + p_ask * (grid[ask] + sell)
            - p_bid * p_ask * (buy + sell)
        )
        best_bid[i], best_ask[i] = bid, ask

    return Solution(value, grid[best_bid], grid[best_ask], p.q_max)
