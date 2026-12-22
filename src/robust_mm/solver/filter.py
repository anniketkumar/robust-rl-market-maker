"""Best use of past prices and trades when the signal is hidden.

A filter keeps the best estimate of the signal. Price moves update it as in a Kalman filter,
and trades update it too, because informed customers buy when the signal is high. The quotes
are then solved for that estimate, taking its uncertainty into account.

This benchmark is told the exact settings of the market, which an agent has to discover. It is
close to the best possible but not exact: it treats the signal as normally distributed, and
assumes a typical number of trades when working out how quickly the uncertainty falls.
"""

from typing import NamedTuple

import numpy as np

from robust_mm.envs.numpy_env import Policy, View, fill_probability
from robust_mm.params import MarketParams
from robust_mm.solver.signal import Knowledge, solve_with_signal

TRADES_PER_STEP = 0.4  # what good policies average in this market


class Filter(NamedTuple):
    """The filter for each step. None of it depends on the data."""

    variance: np.ndarray  # uncertainty before the step
    gain: np.ndarray  # weight on the surprise in the step's price move
    learning: np.ndarray  # spread of the change in the estimate that prices cause


def signal_filter(p: MarketParams, trades_per_step: float = TRADES_PER_STEP) -> Filter:
    seen = p.signal_drift * p.dt  # how much the signal adds to one price move
    variance, gain, learning = (np.empty(p.n_steps) for _ in range(3))
    current = 1.0
    for i in range(p.n_steps):
        variance[i] = current
        after_trades = current / (1 + p.signal_flow**2 * trades_per_step * current)
        gain[i] = after_trades * seen / (seen**2 * after_trades + p.sigma**2 * p.dt)
        after = (1 - gain[i] * seen) * after_trades
        learning[i] = p.signal_memory * np.sqrt(after_trades - after)
        current = p.signal_memory**2 * after + 1 - p.signal_memory**2
    return Filter(variance, gain, learning)


def solve_with_hidden_signal(p: MarketParams) -> Policy:
    seen = p.signal_drift * p.dt
    f = signal_filter(p)
    quotes = solve_with_signal(p, Knowledge(f.variance, f.learning))
    estimate = expected_trade = np.zeros(0)

    def policy(view: View) -> tuple[np.ndarray, np.ndarray]:
        nonlocal estimate, expected_trade
        if view.step == 0:
            estimate = np.zeros(len(view.inventory))
        else:
            last = view.step - 1
            clue = p.signal_flow * f.variance[last]
            estimate = estimate + clue * (view.last_trade - expected_trade)
            surprise = view.last_move - seen * estimate
            estimate = p.signal_memory * (estimate + f.gain[last] * surprise)
        bid, ask = quotes(view._replace(signal=estimate))
        # Uncertainty about the signal raises the average order flow on both sides.
        extra = p.signal_flow * f.variance[view.step] / 2
        expected_trade = fill_probability(ask, p, estimate + extra) - fill_probability(
            bid, p, -estimate + extra
        )
        return bid, ask

    return policy
