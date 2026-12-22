"""Summary statistics of simulated episodes."""

import numpy as np

from robust_mm.envs.numpy_env import Episodes


def worst_share_mean(pnl: np.ndarray, share: float = 0.05) -> float:
    """Average profit in the worst `share` of episodes, also called CVaR."""
    count = max(1, int(round(share * pnl.size)))
    return float(np.sort(pnl)[:count].mean())


def summarise(episodes: Episodes) -> dict[str, float]:
    pnl, score = episodes.pnl, episodes.score
    return {
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std(ddof=1)),
        "score": float(score.mean()),
        "score_standard_error": float(score.std(ddof=1) / np.sqrt(score.size)),
        "worst_5pct_pnl": worst_share_mean(pnl),
        "mean_abs_inventory": float(np.abs(episodes.inventory[1:]).mean()),
        "fills_per_episode": float(
            episodes.bid_filled.sum(0).mean() + episodes.ask_filled.sum(0).mean()
        ),
        "spread_capture": float(episodes.spread_capture.sum(axis=0).mean()),
        "inventory_pnl": float(episodes.inventory_pnl.sum(axis=0).mean()),
    }
