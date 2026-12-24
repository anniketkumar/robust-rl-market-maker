"""Animate two agents in the same market, each facing the worst attack on itself.

One agent was trained in normal conditions and the other against an opponent. Writes
docs/figures/demo.gif.
"""

import multiprocessing
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.envs.numpy_env import Episodes, draw_shocks, simulate
from robust_mm.eval.plots import animate_episodes
from robust_mm.experiments.opponents import ATTACK
from robust_mm.params import MarketParams
from robust_mm.solver.attack import follow, worst_attack

NAMES = {"normal": "Trained in normal conditions", "adversarial": "Trained against an opponent"}
N_EPISODES = 2001


def train_one(condition: str) -> tuple[np.ndarray, np.ndarray]:
    """The quotes of one agent, for every step and inventory. The seed is fixed."""
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, quote_table, train
    from robust_mm.agents.robust import train_robust

    p, config, key = MarketParams(), PPOConfig(), jax.random.key(0)
    if condition == "normal":
        params, _ = jax.jit(train, static_argnums=(1, 2))(key, p, config)
    else:
        run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
        params, _, _ = run(key, p, config, condition, ATTACK)
    return quote_table(make_policy(params, p, config), p)


def attacked(bid: np.ndarray, ask: np.ndarray) -> Episodes:
    p = MarketParams()
    shocks = draw_shocks(np.random.default_rng(0), p.n_steps, N_EPISODES)

    def policy(view):
        cell = view.step, view.inventory + p.q_max
        return bid[cell], ask[cell]

    return simulate(policy, p, shocks, follow(worst_attack(bid, ask, p, ATTACK), p))


def main() -> None:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        tables = pool.map(train_one, NAMES, chunksize=1)
    episodes = [attacked(*table) for table in tables]
    for name, e in zip(NAMES.values(), episodes, strict=True):
        print(f"{name}: mean score {e.score.mean():.1f}")
    # Show a typical episode, not a lucky one: the gap between the agents is the median gap.
    gap = episodes[1].score - episodes[0].score
    index = int(np.argsort(gap)[len(gap) // 2])
    print("Shown:", *(f"{e.score[index]:.1f}" for e in episodes))
    path = Path("docs/figures/demo.gif")
    path.parent.mkdir(parents=True, exist_ok=True)
    animate_episodes(dict(zip(NAMES.values(), episodes, strict=True)), MarketParams(), index).save(
        path, writer="pillow", fps=12, dpi=80
    )


if __name__ == "__main__":
    main()
