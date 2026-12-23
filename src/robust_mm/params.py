"""Settings of the simulated market, shared by every simulator and solver."""

import math
from typing import NamedTuple


class MarketParams(NamedTuple):
    """One market. The defaults are the setting studied by Avellaneda and Stoikov (2008)."""

    sigma: float = 2.0  # price volatility per unit of time
    A: float = 140.0  # order arrival rate for a quote placed at the mid-price
    k: float = 1.5  # how quickly that rate falls as the quote moves away
    dt: float = 0.005  # length of one step
    n_steps: int = 200  # steps in an episode
    q_max: int = 50  # largest inventory allowed, long or short
    phi: float = 0.2  # running inventory penalty
    s0: float = 100.0  # starting mid-price
    # A signal that hints at the next price moves. It has mean 0 and variance 1.
    signal_drift: float = 0.0  # price drift for each unit of the signal
    signal_flow: float = 0.0  # how strongly informed traders act on the signal
    signal_decay: float = 10.0  # how quickly the signal fades, per unit of time

    # Orders that go with the price move of the same step: when the price jumps up, more buyers
    # reach the ask. The solvers do not know about this one.
    move_flow: float = 0.0

    @property
    def horizon(self) -> float:
        return self.n_steps * self.dt

    @property
    def signal_memory(self) -> float:
        """Share of the signal that is left after one step."""
        return math.exp(-self.signal_decay * self.dt)


def penalty_from_risk_aversion(gamma: float, sigma: float) -> float:
    """Inventory penalty that matches exponential utility with risk aversion `gamma`.

    Holding q units for a time dt adds variance q^2 sigma^2 dt, which costs an
    exponential-utility trader gamma / 2 times that variance.
    """
    return gamma * sigma**2 / 2
