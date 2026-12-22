"""Closed-form strategies. Each function returns a policy for the simulator.

A negative distance would mean a bid above the mid-price or an ask below it. The
simulated market only accepts passive quotes, so distances are cut off at zero.
"""

import numpy as np

from robust_mm.envs.numpy_env import Policy
from robust_mm.params import MarketParams


def as_spread(time_left: float, gamma: float, p: MarketParams) -> float:
    """Total Avellaneda-Stoikov spread, from bid to ask."""
    return gamma * p.sigma**2 * time_left + (2 / gamma) * np.log(1 + gamma / p.k)


def symmetric(gamma: float, p: MarketParams) -> Policy:
    """The Avellaneda-Stoikov spread centred on the mid-price, ignoring inventory."""

    def policy(step: int, q: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half = np.full(q.shape, as_spread(p.horizon - step * p.dt, gamma, p) / 2)
        return half, half

    return policy


def avellaneda_stoikov(gamma: float, p: MarketParams) -> Policy:
    """Avellaneda and Stoikov (2008).

    The same spread, centred on a price that moves against the current inventory.
    """

    def policy(step: int, q: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        time_left = p.horizon - step * p.dt
        half = as_spread(time_left, gamma, p) / 2
        shift = q * gamma * p.sigma**2 * time_left
        return np.maximum(half + shift, 0), np.maximum(half - shift, 0)

    return policy


def glft_skew(gamma: float, p: MarketParams) -> float:
    """How far the GLFT quotes shift for each unit of inventory."""
    ratio = 1 + gamma / p.k
    return np.sqrt(p.sigma**2 * gamma / (2 * p.k * p.A) * ratio ** (1 + p.k / gamma))


def glft(gamma: float, p: MarketParams) -> Policy:
    """Gueant, Lehalle and Fernandez-Tapia (2013), far from the end of the episode."""
    base = np.log(1 + gamma / p.k) / gamma
    skew = glft_skew(gamma, p)

    def policy(step: int, q: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bid = base + (2 * q + 1) / 2 * skew
        ask = base - (2 * q - 1) / 2 * skew
        return np.maximum(bid, 0), np.maximum(ask, 0)

    return policy
