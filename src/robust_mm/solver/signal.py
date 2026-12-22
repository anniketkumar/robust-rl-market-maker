"""Near-optimal policy for the market with a signal, by dynamic programming.

The signal can take any value, so it is solved on a grid of values and interpolated in
between. The policy is therefore a close approximation, unlike the exact solution in
`optimal`. Its score comes from simulation.
"""

import numpy as np

from robust_mm.envs.numpy_env import Policy, fill_probability
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import best_quotes

SIGNAL_LIMIT = 4.0


def solve_with_signal(
    p: MarketParams, n_signals: int = 33, grid: np.ndarray | None = None
) -> Policy:
    """Solve for the best quotes given the step, the inventory and the signal."""
    grid = np.linspace(0, 6, 121) if grid is None else grid
    q = np.arange(-p.q_max, p.q_max + 1)
    signals = np.linspace(-SIGNAL_LIMIT, SIGNAL_LIMIT, n_signals)

    bid_fill = fill_probability(grid, p, -signals[:, None])[:, None, :]
    ask_fill = fill_probability(grid, p, signals[:, None])[:, None, :]
    bid_fill = bid_fill * (q < p.q_max)[None, :, None]
    ask_fill = ask_fill * (q > -p.q_max)[None, :, None]

    # Average over the next signal, by Gauss-Hermite quadrature with linear interpolation.
    nodes, weights = np.polynomial.hermite_e.hermegauss(9)
    weights = weights / weights.sum()
    memory = p.signal_memory
    following = memory * signals[:, None] + np.sqrt(1 - memory**2) * nodes
    low, share = _locate(following, signals)
    transition = np.zeros((n_signals, n_signals))
    rows = np.arange(n_signals)[:, None]
    np.add.at(transition, (rows, low), weights * (1 - share))
    np.add.at(transition, (rows, low + 1), weights * share)

    value = np.zeros((n_signals, len(q)))
    bid = np.zeros((p.n_steps, n_signals, len(q)))
    ask = np.zeros_like(bid)
    for i in reversed(range(p.n_steps)):
        drift = p.signal_drift * signals[:, None] * q * p.dt
        after = transition @ value - p.phi * q**2 * p.dt + drift
        bid[i], ask[i], value = best_quotes(after, bid_fill, ask_fill, grid)

    def policy(step: int, q: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low, share = _locate(signal, signals)
        column = q + p.q_max
        return tuple(
            (1 - share) * table[step, low, column] + share * table[step, low + 1, column]
            for table in (bid, ask)
        )

    return policy


def _locate(x: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the grid point below each value, and how far along it is to the next one."""
    position = np.clip((x - points[0]) / (points[1] - points[0]), 0, len(points) - 1)
    low = np.minimum(position.astype(int), len(points) - 2)
    return low, position - low
