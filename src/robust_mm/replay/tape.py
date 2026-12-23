"""Real days as arrays that a market maker can be run through, one second at a time.

At second `t` the market maker sees the mid-price and the forecast, and chooses two quotes. They
reach the exchange a tenth of a second later and stay for one second. A quote fills if a trade
goes through its price. Nothing the market maker does changes what the others did.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl

from robust_mm.data.features import Samples

TICK = 0.001  # smallest price step of SOLUSDT futures
NEVER = 10**9


class Tape(NamedTuple):
    """One row per second. Prices are whole numbers of ticks, so comparisons are exact."""

    bid: np.ndarray
    ask: np.ndarray
    highest_buy: np.ndarray  # highest price a buyer paid while the quotes of this second are live
    lowest_sell: np.ndarray
    signal: np.ndarray  # the forecast, divided by its usual size
    starts: np.ndarray  # rows where an episode may begin: enough seconds follow on the same day

    @property
    def mid(self) -> np.ndarray:
        return (self.bid + self.ask) / 2


def make_tape(
    bars: Sequence[pl.DataFrame],
    samples: Sequence[Samples],
    forecasts: Sequence[np.ndarray],
    forecast_size: float,
    n_steps: int,
) -> Tape:
    """Join days. `forecasts` are one-second forecasts in bp, one for every row of the samples."""
    columns, starts, offset = [], [], 0
    for day, s, forecast in zip(bars, samples, forecasts, strict=True):
        rows = day[s.second]

        def ticks(name, missing, rows=rows):
            prices = (rows[name] / TICK).round().fill_null(missing)
            return prices.cast(pl.Int32).to_numpy()

        columns.append(
            (
                ticks("bid", 0),
                ticks("ask", 0),
                ticks("next_highest_buy", -NEVER),
                ticks("next_lowest_sell", NEVER),
                np.clip(forecast / forecast_size, -5, 5).astype(np.float32),
            )
        )
        starts.append(offset + np.arange(len(rows) - n_steps))
        offset += len(rows)
    joined = [np.concatenate(parts) for parts in zip(*columns, strict=True)]
    return Tape(*joined, np.concatenate(starts))


def back_to_back(tape: Tape, n_steps: int) -> np.ndarray:
    """Starts of episodes that follow one another without overlapping."""
    chosen, end = [], -1
    for start in tape.starts:
        if start >= end:
            chosen.append(start)
            end = start + n_steps
    return np.array(chosen)
