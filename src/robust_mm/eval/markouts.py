"""Markouts: where the price goes after a trade, the usual check for adverse selection."""

from collections.abc import Sequence

import numpy as np

from robust_mm.envs.numpy_env import Episodes


def markouts(episodes: Episodes, horizons: Sequence[int]) -> np.ndarray:
    """Average move of the mid-price in the market maker's favour, for each number of steps.

    Negative means that better-informed traders are picking off the quotes. The spread
    earned on the trade is left out, because it can hide the problem.
    """
    n_steps = len(episodes.bid_filled)
    side = episodes.bid_filled.astype(int) - episodes.ask_filled.astype(int)
    trades = episodes.bid_filled.astype(int) + episodes.ask_filled.astype(int)
    result = []
    for h in horizons:
        if not 0 < h <= n_steps:
            raise ValueError(f"horizon {h} does not fit in an episode of {n_steps} steps")
        last = n_steps - h + 1
        move = episodes.mid[h:] - episodes.mid[:last]
        result.append((side[:last] * move).sum() / trades[:last].sum())
    return np.array(result)
