"""What a forecast may look at, and what it should predict.

Every feature at second `t` uses only rows up to `t`, and a row holds only what happened before
its second began. Prices are in basis points (1 bp = 0.01%), so that markets with different
prices can be compared.
"""

from typing import NamedTuple

import numpy as np
import polars as pl

HORIZONS = (1, 5, 10)  # seconds
WINDOWS = (1, 5, 30)
SLOW = 600  # seconds used to judge what is normal right now
MIN_VOLATILITY = 0.05  # bp per second


class Samples(NamedTuple):
    features: np.ndarray  # (seconds, features)
    target: np.ndarray  # (seconds, horizons): future move of the mid-price in bp
    volatility: np.ndarray  # recent size of one-second moves in bp
    second: np.ndarray


def past_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Sum of the last `window` rows, including the current one. Early rows use what there is."""
    total = np.cumsum(np.concatenate([np.zeros(window), x]))
    return total[window:] - total[:-window]


def mid_price(bars: pl.DataFrame) -> np.ndarray:
    return ((bars["bid"] + bars["ask"]) / 2).to_numpy()


def market_features(bars: pl.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Features of one market, and its recent volatility."""
    bid_size, ask_size = bars["bid_size"].to_numpy(), bars["ask_size"].to_numpy()
    mid = mid_price(bars)
    log_mid = 1e4 * np.log(mid)
    move = np.diff(log_mid, prepend=log_mid[:1])
    volatility = np.maximum(np.sqrt(past_sum(move**2, SLOW) / SLOW), MIN_VOLATILITY)

    imbalance = (bid_size - ask_size) / (bid_size + ask_size)
    half_spread = 1e4 * (bars["ask"] - bars["bid"]).to_numpy() / 2 / mid
    bought, sold = bars["bought"].to_numpy(), bars["sold"].to_numpy()
    volume = past_sum(bought + sold, SLOW) / SLOW + 1e-9
    pressure = bars["quote_pressure"].to_numpy()
    usual_pressure = past_sum(np.abs(pressure), SLOW) / SLOW + 1e-9

    features = {
        "imbalance": imbalance,
        "half_spread": half_spread / volatility,
        # Where the price would sit if the thinner side gave way first.
        "imbalance_x_spread": imbalance * half_spread / volatility,
        "activity": np.log((past_sum(bought + sold, 5) / 5 + 1e-9) / volume + 0.1),
    }
    for w in WINDOWS:
        scale = np.sqrt(w)
        features[f"move_{w}"] = past_sum(move, w) / volatility / scale
        features[f"trades_{w}"] = past_sum(bought - sold, w) / volume / scale
        features[f"pressure_{w}"] = past_sum(pressure, w) / usual_pressure / scale
        features[f"average_imbalance_{w}"] = past_sum(imbalance, w) / w
    del features["average_imbalance_1"]  # the same as "imbalance"
    return features, volatility


def make_samples(bars: pl.DataFrame, other: pl.DataFrame | None = None) -> Samples:
    """Features and targets of one day. `other` is a second market whose features are added."""
    # The book is empty until the first quote of the day.
    ready = bars["bid"].is_not_null()
    if other is not None:
        ready &= other["bid"].is_not_null()
    first = int(ready.arg_max())
    bars = bars[first:]
    features, volatility = market_features(bars)
    if other is not None:
        extra, _ = market_features(other[first:])
        features |= {f"other_{name}": x for name, x in extra.items()}

    log_mid = 1e4 * np.log(mid_price(bars))
    keep = slice(SLOW, len(log_mid) - max(HORIZONS))
    target = np.stack(
        [np.roll(log_mid, -h)[keep] - log_mid[keep] for h in HORIZONS],
        axis=1,
    )
    x = np.stack(list(features.values()), axis=1)[keep]
    return Samples(x, target, volatility[keep], bars["second"].to_numpy()[keep])
