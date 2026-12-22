"""How much is a price signal worth, and does the agent learn to use it?

Trains agents that can see the signal and agents that cannot, in markets where the signal
moves the price by different amounts. Writes results/signal.csv and two figures.
"""

import argparse
import csv
import itertools
import multiprocessing
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.baselines.quotes import avellaneda_stoikov, glft
from robust_mm.envs.numpy_env import Policy, draw_shocks, simulate
from robust_mm.eval.markouts import markouts
from robust_mm.eval.metrics import summarise
from robust_mm.eval.plots import plot_markouts, plot_signal_value
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import solve
from robust_mm.solver.signal import solve_with_signal

SIGNAL_FLOW = 0.5
STRENGTHS = (0.0, 5.0, 10.0, 20.0)
HORIZONS = (1, 2, 5, 10, 20, 40)
MARKOUT_STRENGTH = 10.0
N_EPISODES = 20_000
EVAL_SEED = 0
RESULTS = Path("results/signal.csv")


def market(strength: float) -> MarketParams:
    return MarketParams(signal_drift=strength, signal_flow=SIGNAL_FLOW)


def evaluate(name: str, seed: int | str, strength: float, policy: Policy) -> dict:
    """Every policy meets the same episodes, so the comparison is much less noisy."""
    p = market(strength)
    shocks = draw_shocks(np.random.default_rng(EVAL_SEED), p.n_steps, N_EPISODES)
    episodes = simulate(policy, p, shocks)
    numbers = summarise(episodes) | {
        f"markout_{h}": float(m)
        for h, m in zip(HORIZONS, markouts(episodes, HORIZONS), strict=True)
    }
    row = {"strategy": name, "signal_drift": strength, "seed": seed}
    return row | {k: round(v, 4) for k, v in numbers.items()}


def train_and_evaluate(job: tuple[float, bool, int]) -> dict:
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, train

    strength, sees_signal, seed = job
    p = market(strength)
    config = PPOConfig(sees_signal=sees_signal)
    params, _ = jax.jit(train, static_argnums=(1, 2))(jax.random.key(seed), p, config)
    name = "PPO with signal" if sees_signal else "PPO without signal"
    return evaluate(name, seed, strength, make_policy(params, p, config))


def run(n_seeds: int, workers: int) -> None:
    rows = []
    ignores_signal = solve(MarketParams()).policy()
    for strength in STRENGTHS:
        p = market(strength)
        rows += [
            evaluate("Avellaneda-Stoikov", "", strength, avellaneda_stoikov(0.1, p)),
            evaluate("GLFT", "", strength, glft(0.1, p)),
            evaluate("Optimal for the simple market", "", strength, ignores_signal),
            evaluate("Near-optimal with signal", "", strength, solve_with_signal(p)),
        ]

    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = list(itertools.product(STRENGTHS, (True, False), range(n_seeds)))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(train_and_evaluate, jobs):
            print(row["strategy"], row["signal_drift"], row["seed"], row["score"], flush=True)
            rows.append(row)

    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report() -> None:
    """Print the table and draw the figures from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))

    def values(name: str, strength: float, column: str) -> np.ndarray:
        return np.array(
            [
                float(r[column])
                for r in rows
                if r["strategy"] == name and float(r["signal_drift"]) == strength
            ]
        )

    names = list(dict.fromkeys(r["strategy"] for r in rows))
    for name in names:
        cells = []
        for strength in STRENGTHS:
            score, move = (values(name, strength, c) for c in ("score", "markout_20"))
            spread = score.std(ddof=1) if len(score) > 1 else 0
            cells.append(f"{score.mean():.2f} (sd {spread:.2f}, markout {move.mean():+.3f})")
        print(f"{name:30s}", " | ".join(cells))

    scores = {n: [values(n, s, "score") for s in STRENGTHS] for n in names}
    moves = {
        n: np.stack([values(n, MARKOUT_STRENGTH, f"markout_{h}") for h in HORIZONS]) for n in names
    }
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    plot_signal_value(STRENGTHS, scores).savefig(figures / "signal_value.png", dpi=160)
    plot_markouts(HORIZONS, moves).savefig(figures / "markouts.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reuse results/signal.csv")
    args = parser.parse_args()
    if not args.report_only:
        run(args.seeds, args.workers)
    report()


if __name__ == "__main__":
    main()
