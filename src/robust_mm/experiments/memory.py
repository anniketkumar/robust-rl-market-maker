"""Can an agent work out a hidden signal from the past, and does it need a network to do so?

The markets are the ones in the signal experiment, but no agent sees the signal. Writes
results/memory.csv and one figure. The agents without memory come from results/signal.csv,
so run that experiment first.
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

from robust_mm.eval.plots import plot_memory_gain
from robust_mm.experiments import signal
from robust_mm.solver.filter import solve_with_hidden_signal

STRENGTHS = (5.0, 10.0, 20.0)
NAMES = {"averages": "PPO with averages", "gru": "PPO with GRU"}
BENCHMARK = "Filter and solver"
NO_MEMORY = "PPO without signal"
RESULTS = Path("results/memory.csv")


def train_and_evaluate(job: tuple[str, float, int]) -> dict:
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, train

    memory, strength, seed = job
    p = signal.market(strength)
    # The recurrent agent learns from whole episodes, so it gets fewer, larger batches.
    config = (
        PPOConfig(memory="gru", n_minibatches=8) if memory == "gru" else PPOConfig(memory=memory)
    )
    params, _ = jax.jit(train, static_argnums=(1, 2))(jax.random.key(seed), p, config)
    return signal.evaluate(NAMES[memory], seed, strength, make_policy(params, p, config))


def run(n_seeds: int, workers: int) -> None:
    rows = [
        signal.evaluate(BENCHMARK, "", s, solve_with_hidden_signal(signal.market(s)))
        for s in STRENGTHS
    ]
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = list(itertools.product(NAMES, STRENGTHS, range(n_seeds)))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(train_and_evaluate, jobs):
            print(row["strategy"], row["signal_drift"], row["seed"], row["score"], flush=True)
            rows.append(row)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report() -> None:
    """Print the table and draw the figure from the saved results."""
    rows = []
    for path in (signal.RESULTS, RESULTS):
        with path.open() as f:
            rows += list(csv.DictReader(f))

    scores = {}
    for name in (NO_MEMORY, *NAMES.values(), BENCHMARK, "PPO with signal"):
        scores[name] = [
            np.array(
                [
                    float(r["score"])
                    for r in rows
                    if r["strategy"] == name and float(r["signal_drift"]) == s
                ]
            )
            for s in STRENGTHS
        ]
        cells = [f"{x.mean():.2f} (sd {x.std(ddof=len(x) > 1):.2f})" for x in scores[name]]
        print(f"{name:20s}", " | ".join(cells))

    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    gains = {
        name: [x - base.mean() for x, base in zip(scores[name], scores[NO_MEMORY], strict=True)]
        for name in (BENCHMARK, *NAMES.values())
    }
    plot_memory_gain(STRENGTHS, gains).savefig(figures / "memory.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reuse results/memory.csv")
    args = parser.parse_args()
    if not args.report_only:
        run(args.seeds, args.workers)
    report()


if __name__ == "__main__":
    main()
