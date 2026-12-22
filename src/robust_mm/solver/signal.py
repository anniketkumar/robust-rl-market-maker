"""Near-optimal policies for the market with a signal, by dynamic programming.

The signal can take any value, so it is solved on a grid of values and interpolated in
between. The policies are therefore close approximations, unlike the exact solution in
`optimal`. Their scores come from simulation.

The same solver covers a hidden signal. The market maker then works with its best estimate of
the signal and how uncertain that estimate is, instead of the signal itself.
"""

from typing import NamedTuple

import numpy as np

from robust_mm.envs.numpy_env import Policy, View, fill_probability
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import best_quotes, inventory_gains

SIGNAL_LIMIT = 4.0


class Knowledge(NamedTuple):
    """What the market maker knows at each step. Both arrays are (steps,).

    When the signal is hidden, a trade is a clue: informed customers buy when it is high. In
    the solver, a filled ask therefore raises the estimate and a filled bid lowers it, by
    `signal_flow` times the variance. This is how the solution prices in adverse selection.
    """

    variance: np.ndarray  # uncertainty about the signal: zero when it is visible
    learning: np.ndarray  # spread of the change in its estimate before the next step


def visible(p: MarketParams) -> Knowledge:
    new = np.sqrt(1 - p.signal_memory**2)
    return Knowledge(np.zeros(p.n_steps), np.full(p.n_steps, new))


def solve_with_signal(
    p: MarketParams,
    knowledge: Knowledge | None = None,
    n_signals: int = 33,
    grid: np.ndarray | None = None,
) -> Policy:
    """Best quotes given the step, the inventory and the signal, or an estimate of it."""
    knowledge = visible(p) if knowledge is None else knowledge
    grid = np.linspace(0, 6, 121) if grid is None else grid
    q = np.arange(-p.q_max, p.q_max + 1)
    signals = np.linspace(-SIGNAL_LIMIT, SIGNAL_LIMIT, n_signals)

    # Gauss-Hermite quadrature: averages over a normal distribution.
    nodes, weights = np.polynomial.hermite_e.hermegauss(9)
    weights = weights / weights.sum()

    value = np.zeros((n_signals, len(q)))
    bid = np.zeros((p.n_steps, n_signals, len(q)))
    ask = np.zeros_like(bid)
    for i in reversed(range(p.n_steps)):
        possible = signals[:, None] + np.sqrt(knowledge.variance[i]) * nodes
        # Average fill probability over what the signal could be: (signal, 1, grid).
        bid_fill, ask_fill = (
            np.einsum("k,skg->sg", weights, fill_probability(grid, p, side * possible[..., None]))
            for side in (-1, 1)
        )
        bid_fill = bid_fill[:, None, :] * (q < p.q_max)[None, :, None]
        ask_fill = ask_fill[:, None, :] * (q > -p.q_max)[None, :, None]

        following = p.signal_memory * signals[:, None] + knowledge.learning[i] * nodes
        drift = p.signal_drift * signals[:, None] * q * p.dt
        after = _transition(following, weights, signals) @ value - p.phi * q**2 * p.dt + drift

        # A trade moves the estimate, and not trading moves it a little the other way, so that
        # it is right on average. The slope terms are that second effect.
        clue = p.signal_flow * knowledge.variance[i]
        slope = clue * np.gradient(after, signals, axis=0)
        buy, _ = inventory_gains(_shift(after, signals, -clue))
        _, sell = inventory_gains(_shift(after, signals, clue))
        buy = buy + _shift(after, signals, -clue) - after + slope
        sell = sell + _shift(after, signals, clue) - after - slope
        bid[i], ask[i], value = best_quotes(after, buy, sell, bid_fill, ask_fill, grid)

    def policy(view: View) -> tuple[np.ndarray, np.ndarray]:
        low, share = _locate(view.signal, signals)
        column = view.inventory + p.q_max
        return tuple(
            (1 - share) * table[view.step, low, column] + share * table[view.step, low + 1, column]
            for table in (bid, ask)
        )

    return policy


def _shift(values: np.ndarray, points: np.ndarray, distance: float) -> np.ndarray:
    """The same function of (signal, inventory), read at a signal `distance` further along."""
    low, share = _locate(points + distance, points)
    return (1 - share)[:, None] * values[low] + share[:, None] * values[low + 1]


def _transition(following: np.ndarray, weights: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Weights that average a function of the next signal, by linear interpolation."""
    low, share = _locate(following, points)
    matrix = np.zeros((len(points), len(points)))
    rows = np.arange(len(points))[:, None]
    np.add.at(matrix, (rows, low), weights * (1 - share))
    np.add.at(matrix, (rows, low + 1), weights * share)
    return matrix


def _locate(x: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the grid point below each value, and how far along it is to the next one."""
    position = np.clip((x - points[0]) / (points[1] - points[0]), 0, len(points) - 1)
    low = np.minimum(position.astype(int), len(points) - 2)
    return low, position - low
