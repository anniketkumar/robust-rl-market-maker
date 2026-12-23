"""Run a market maker through real days."""

from typing import NamedTuple

import numpy as np

from robust_mm.agents.ppo import MAX_DISTANCE
from robust_mm.envs.numpy_env import Episodes, Policy, View
from robust_mm.params import MarketParams
from robust_mm.replay.tape import Tape


class Fills(NamedTuple):
    bid_filled: np.ndarray
    ask_filled: np.ndarray
    bid_price: np.ndarray  # in ticks
    ask_price: np.ndarray


def match(xp, tape: Tape, row, bid_distance, ask_distance, inventory, unit, q_max, touch=False):
    """Which quotes fill. Works on NumPy and JAX arrays: `xp` is the module to use.

    `unit` is the size of one price unit in ticks. Quotes are rounded away from the mid-price to a
    whole tick, and never cross the other side of the book. A quote at the largest distance
    counts as no quote. With `touch`, a trade at exactly the quoted price also fills it. That
    is too kind, because others would be waiting there first.
    """
    bid, ask = tape.bid[row], tape.ask[row]
    mid = (bid + ask) / 2
    bid_price = xp.minimum(xp.floor(mid - bid_distance * unit), ask - 1)
    ask_price = xp.maximum(xp.ceil(mid + ask_distance * unit), bid + 1)
    slack = 1 if touch else 0
    low, high = tape.lowest_sell[row], tape.highest_buy[row]
    quoting = MAX_DISTANCE - 1e-4
    bid_filled = (low < bid_price + slack) & (bid_distance < quoting) & (inventory < q_max)
    ask_filled = (high > ask_price - slack) & (ask_distance < quoting) & (inventory > -q_max)
    return Fills(bid_filled, ask_filled, bid_price, ask_price)


def replay(
    policy: Policy,
    tape: Tape,
    starts: np.ndarray,
    p: MarketParams,
    unit_bp: float,
    touch: bool = False,
) -> Episodes:
    """Run one episode from each start. Profits are in price units of `unit_bp` each."""
    n = len(starts)
    unit = tape.mid[starts] * unit_bp * 1e-4  # in ticks, fixed for the whole episode
    shape = (p.n_steps, n)
    mid, signal = np.empty((p.n_steps + 1, n)), np.empty((p.n_steps + 1, n))
    inventory = np.zeros((p.n_steps + 1, n), dtype=int)
    distances, filled = np.empty((2, *shape)), np.empty((2, *shape), dtype=bool)
    capture, holding = np.empty(shape), np.empty(shape)
    last_move, last_trade = np.zeros(n), np.zeros(n, dtype=int)
    mid[0], signal[0] = tape.mid[starts] / unit, tape.signal[starts]
    for i in range(p.n_steps):
        row, q = starts + i, inventory[i]
        distances[:, i] = policy(View(i, q, signal[i], last_move, last_trade))
        fills = match(np, tape, row, *distances[:, i], q, unit, p.q_max, touch)
        filled[:, i] = fills.bid_filled, fills.ask_filled
        capture[i] = (
            fills.bid_filled * (tape.mid[row] - fills.bid_price)
            + fills.ask_filled * (fills.ask_price - tape.mid[row])
        ) / unit
        last_trade = fills.ask_filled.astype(int) - fills.bid_filled.astype(int)
        inventory[i + 1] = q - last_trade
        mid[i + 1], signal[i + 1] = tape.mid[row + 1] / unit, tape.signal[row + 1]
        last_move = mid[i + 1] - mid[i]
        holding[i] = inventory[i + 1] * last_move
    return Episodes(
        mid=mid,
        inventory=inventory,
        signal=signal,
        bid_distance=distances[0],
        ask_distance=distances[1],
        bid_filled=filled[0],
        ask_filled=filled[1],
        spread_capture=capture,
        inventory_pnl=holding,
        penalty=p.phi * inventory[1:] ** 2 * p.dt,
    )
