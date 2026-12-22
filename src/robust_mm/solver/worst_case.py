"""The best possible defence against a drift that always works against the inventory.

The opponent's best attack costs the market maker `limit * dt * |expected inventory|` at every
step. Subtracting that inside the dynamic programme gives the policy with the best possible
worst case, so adversarial training has a known answer to aim for.
"""

import numpy as np

from robust_mm.envs.numpy_env import fill_probability
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import Solution

DEFAULT_GRID = np.linspace(0, 5, 201)


def solve_worst_case(p: MarketParams, limit: float, grid: np.ndarray = DEFAULT_GRID) -> Solution:
    """Solve against the worst drift between -limit and limit.

    The absolute value ties the two quotes together, so improving one side at a time could
    get stuck. Every pair of quotes is tried instead. Buying and selling are mirror images,
    so only inventories of zero or more are searched.
    """
    if p.signal_drift or p.signal_flow:
        raise ValueError("the worst case is only solved for the market without a signal")
    q = np.arange(-p.q_max, p.q_max + 1)
    n, middle = len(q), p.q_max
    fill = fill_probability(grid, p)
    earned = fill * grid

    value = np.zeros((p.n_steps + 1, n))
    bid = np.zeros((p.n_steps, n))
    ask = np.zeros((p.n_steps, n))
    for i in reversed(range(p.n_steps)):
        after = value[i + 1] - p.phi * q**2 * p.dt
        for j in range(middle, n):
            can_buy = j < n - 1
            p_bid, from_bid = fill * can_buy, earned * can_buy
            buy = after[min(j + 1, n - 1)] - after[j]
            sell = after[j - 1] - after[j]
            total = (from_bid + p_bid * buy)[:, None] + earned + fill * sell
            total = total - (buy + sell) * p_bid[:, None] * fill
            total -= limit * p.dt * np.abs(q[j] + p_bid[:, None] - fill)
            b, a = np.unravel_index(total.argmax(), total.shape)
            value[i, j] = value[i, n - 1 - j] = after[j] + total[b, a]
            bid[i, j] = ask[i, n - 1 - j] = grid[b]
            ask[i, j] = bid[i, n - 1 - j] = grid[a]
    return Solution(value, bid, ask, p.q_max)
