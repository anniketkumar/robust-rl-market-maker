"""Exact expected score of a fixed policy in the simple market, even under attack.

Simulation would add noise that is larger than the differences between good agents.
Working backwards through the steps gives the expected score with no noise at all.
"""

import numpy as np

from robust_mm.envs.numpy_env import fill_probability
from robust_mm.params import MarketParams


def _score(
    bid_distance: np.ndarray, ask_distance: np.ndarray, p: MarketParams, limit: float, attack
) -> float:
    q = np.arange(-p.q_max, p.q_max + 1)
    p_bid = fill_probability(bid_distance, p) * (q < p.q_max)
    p_ask = fill_probability(ask_distance, p) * (q > -p.q_max)
    held = q + p_bid - p_ask  # expected inventory while the price moves
    value = np.zeros(len(q))
    for i in reversed(range(p.n_steps)):
        after = value - p.phi * q**2 * p.dt
        up = np.append(after[1:], after[-1])
        down = np.append(after[0], after[:-1])
        only_bid = p_bid[i] * (1 - p_ask[i])
        only_ask = p_ask[i] * (1 - p_bid[i])
        value = (
            p_bid[i] * bid_distance[i]
            + p_ask[i] * ask_distance[i]
            + only_bid * up
            + only_ask * down
            + (1 - only_bid - only_ask) * after
            + limit * p.dt * attack(i, held[i])
        )
    return float(value[p.q_max])


def expected_score(
    bid_distance: np.ndarray,
    ask_distance: np.ndarray,
    p: MarketParams,
    drift: float | np.ndarray = 0.0,
) -> float:
    """Expected score of an episode that starts with no inventory.

    Both tables are (steps, inventories), with inventories running from -q_max to q_max. The
    drift can be a number or a table of the same shape.
    """
    drift = np.broadcast_to(drift, bid_distance.shape)
    return _score(bid_distance, ask_distance, p, 1.0, lambda i, held: drift[i] * held)


def worst_case_score(
    bid_distance: np.ndarray, ask_distance: np.ndarray, p: MarketParams, limit: float
) -> float:
    """Expected score against the most harmful drift between -limit and limit.

    The policy reacts only to inventory and time, which the drift cannot change. The worst
    attack is therefore simple: always push at full strength against the inventory. No
    opponent, trained or not, can do more damage.
    """
    return _score(bid_distance, ask_distance, p, limit, lambda i, held: -np.abs(held))
