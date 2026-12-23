"""Reference market simulator. Plain NumPy, written to be easy to check by hand.

Each step happens in this order:

1. The market maker chooses how far from the mid-price to place its bid and its ask.
2. Each side fills with probability 1 - exp(-A exp(-k distance) dt).
3. The mid-price moves, and the inventory held after the fills gains or loses value.

A signal can predict the price. When it is positive the price tends to rise, and informed
traders buy more and sell less, so the market maker's ask fills more often just before the
price goes up. That is adverse selection. Both effects are off by default.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from robust_mm.params import MarketParams


class View(NamedTuple):
    """Everything a policy may look at before it quotes, for every episode in the batch.

    Policies that are not supposed to see the signal must ignore it.
    """

    step: int
    inventory: np.ndarray
    signal: np.ndarray | None = None
    last_move: np.ndarray | None = None  # how far the mid-price moved in the previous step
    last_trade: np.ndarray | None = None  # what customers did: 1 bought, -1 sold, 0 neither or both


# Returns the bid distances and the ask distances from the mid-price. A policy may remember
# earlier views, but must start afresh at step 0.
Policy = Callable[[View], tuple[np.ndarray, np.ndarray]]


class Push(NamedTuple):
    """An outside force on the market during one step, for every episode."""

    drift: np.ndarray | float = 0.0  # extra price drift
    tilt: np.ndarray | float = 0.0  # moves orders to the ask if positive, to the bid if negative


# Chooses the push before the fills are known. This is how random conditions and opponents act
# on the market. They see the inventory, which a real opponent would not, so they are a worst
# case. Like a policy, it may remember the past if it starts afresh at step 0.
Pusher = Callable[[View], Push]


@dataclass(frozen=True)
class Shocks:
    """All the randomness of a batch of episodes. Each array is (steps, episodes)."""

    bid: np.ndarray  # uniform on [0, 1): the bid fills when this is below its probability
    ask: np.ndarray
    price: np.ndarray  # standard normal price shocks
    signal: np.ndarray  # standard normal, (steps + 1, episodes): the first row starts the signal


@dataclass(frozen=True)
class Episodes:
    """A batch of simulated episodes. Arrays are (steps, episodes) unless noted."""

    mid: np.ndarray  # (steps + 1, episodes)
    inventory: np.ndarray  # (steps + 1, episodes)
    signal: np.ndarray  # (steps + 1, episodes)
    bid_distance: np.ndarray
    ask_distance: np.ndarray
    bid_filled: np.ndarray
    ask_filled: np.ndarray
    spread_capture: np.ndarray  # earned by filling away from the mid
    inventory_pnl: np.ndarray  # earned or lost because the price moved
    penalty: np.ndarray  # phi q^2 dt

    @property
    def pnl(self) -> np.ndarray:
        """Total profit of each episode."""
        return (self.spread_capture + self.inventory_pnl).sum(axis=0)

    @property
    def score(self) -> np.ndarray:
        """Profit minus the inventory penalty: the quantity every agent maximises."""
        return self.pnl - self.penalty.sum(axis=0)


def draw_shocks(rng: np.random.Generator, n_steps: int, n_episodes: int) -> Shocks:
    shape = (n_steps, n_episodes)
    return Shocks(
        bid=rng.random(shape),
        ask=rng.random(shape),
        price=rng.standard_normal(shape),
        signal=rng.standard_normal((n_steps + 1, n_episodes)),
    )


def fill_probability(
    distance: np.ndarray,
    p: MarketParams,
    pressure: np.ndarray | float = 0.0,
    tilt: np.ndarray | float = 0.0,
    move: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Chance that a quote fills in one step.

    `pressure` is the signal for the ask and minus the signal for the bid. The second term
    keeps the average number of orders the same however strongly traders follow the signal.
    `tilt` also has opposite signs on the two sides. It moves orders from one side to the other
    and cannot create new ones. `move` is the random part of the price move in the same step, as
    a standard normal, again with opposite signs on the two sides.
    """
    flow = np.exp(p.signal_flow * pressure - p.signal_flow**2 / 2 + tilt - np.log(np.cosh(tilt)))
    flow = flow * np.exp(p.move_flow * move - p.move_flow**2 / 2)
    return 1.0 - np.exp(-p.A * flow * np.exp(-p.k * distance) * p.dt)


def simulate(
    policy: Policy, p: MarketParams, shocks: Shocks, push: Pusher | None = None
) -> Episodes:
    """Run one episode for each column of `shocks`.

    Using the same shocks for two policies makes their comparison much less noisy.
    """
    n_steps, n_episodes = shocks.price.shape
    if n_steps != p.n_steps:
        raise ValueError(f"shocks cover {n_steps} steps but an episode has {p.n_steps}")

    mid = np.full((n_steps + 1, n_episodes), p.s0)
    inventory = np.zeros((n_steps + 1, n_episodes), dtype=int)
    signal = np.empty((n_steps + 1, n_episodes))
    signal[0] = shocks.signal[0]
    memory = p.signal_memory
    bid_distance = np.empty((n_steps, n_episodes))
    ask_distance = np.empty((n_steps, n_episodes))
    bid_filled = np.empty((n_steps, n_episodes), dtype=bool)
    ask_filled = np.empty((n_steps, n_episodes), dtype=bool)

    last_move, last_trade = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for i in range(n_steps):
        q = inventory[i]
        view = View(i, q, signal[i], last_move, last_trade)
        bid_distance[i], ask_distance[i] = policy(view)
        extra_drift, tilt = Push() if push is None else push(view)
        bid_filled[i] = (
            shocks.bid[i]
            < fill_probability(bid_distance[i], p, -signal[i], -tilt, -shocks.price[i])
        ) & (q < p.q_max)
        ask_filled[i] = (
            shocks.ask[i] < fill_probability(ask_distance[i], p, signal[i], tilt, shocks.price[i])
        ) & (q > -p.q_max)
        last_trade = ask_filled[i].astype(int) - bid_filled[i].astype(int)
        inventory[i + 1] = q - last_trade
        drift = (p.signal_drift * signal[i] + extra_drift) * p.dt
        last_move = drift + p.sigma * np.sqrt(p.dt) * shocks.price[i]
        mid[i + 1] = mid[i] + last_move
        signal[i + 1] = memory * signal[i] + np.sqrt(1 - memory**2) * shocks.signal[i + 1]

    held = inventory[1:]
    return Episodes(
        mid=mid,
        inventory=inventory,
        signal=signal,
        bid_distance=bid_distance,
        ask_distance=ask_distance,
        bid_filled=bid_filled,
        ask_filled=ask_filled,
        spread_capture=bid_filled * bid_distance + ask_filled * ask_distance,
        inventory_pnl=held * np.diff(mid, axis=0),
        penalty=p.phi * held**2 * p.dt,
    )
