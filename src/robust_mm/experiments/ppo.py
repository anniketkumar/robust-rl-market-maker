"""Train PPO from several seeds and measure how far each agent is from the optimum.

Writes results/ppo.csv and the figure of learned quotes shown in the README. Each seed
trains in its own process, because small networks gain little from extra cores.
"""

import argparse
import csv
import multiprocessing
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.baselines.quotes import avellaneda_stoikov
from robust_mm.envs.numpy_env import View, draw_shocks, simulate
from robust_mm.eval.metrics import summarise
from robust_mm.eval.plots import plot_learned_quotes
from robust_mm.params import MarketParams
from robust_mm.solver.evaluate import expected_score
from robust_mm.solver.optimal import solve

N_EPISODES = 20_000
EVAL_SEED = 0  # the same episodes as results/baselines.csv


def train_one(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train one agent and return its quotes for every step and inventory."""
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, quote_table, train

    p = MarketParams()
    config = PPOConfig()
    params, _ = jax.jit(train, static_argnums=(1, 2))(jax.random.key(seed), p, config)
    return quote_table(make_policy(params, p, config), p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        tables = pool.map(train_one, range(args.seeds), chunksize=1)

    p = MarketParams()
    solution = solve(p)
    shocks = draw_shocks(np.random.default_rng(EVAL_SEED), p.n_steps, N_EPISODES)
    rows = []
    for seed, (bid, ask) in enumerate(tables):

        def policy(view, bid=bid, ask=ask):
            column = view.inventory + p.q_max
            return bid[view.step, column], ask[view.step, column]

        exact = expected_score(bid, ask, p)
        summary = summarise(simulate(policy, p, shocks))
        row = {"seed": seed, "exact_score": exact, "gap_to_optimal": solution.score - exact}
        rows.append({k: round(v, 3) for k, v in (row | summary).items()})
        print(rows[-1])

    gaps = np.array([row["gap_to_optimal"] for row in rows])
    print(f"Mean gap to optimal: {gaps.mean():.3f}, largest: {gaps.max():.3f}")

    results, figures = Path("results"), Path("docs/figures")
    results.mkdir(exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with (results / "ppo.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    q = np.arange(-5, 6)
    learned = np.stack([bid[0, q + p.q_max] for bid, _ in tables])
    as_bid, _ = avellaneda_stoikov(0.1, p)(View(0, q))
    fig = plot_learned_quotes(learned, solution.bid_distance[0, q + p.q_max], as_bid, q)
    fig.savefig(figures / "ppo_quotes.png", dpi=160)


if __name__ == "__main__":
    main()
