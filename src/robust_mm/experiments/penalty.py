"""Is training against an opponent just a complicated way to dislike inventory more?

Agents are trained in normal conditions, but with a larger or smaller inventory penalty in their
reward. They are then scored like all the others, with the usual penalty, in calm markets and
under the worst attack from the opponents experiment. The best policy for each penalty is also
replayed on real days. Run the opponents experiment and `make data` first. Writes
results/penalty.csv, results/penalty_real.csv and one figure.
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

from robust_mm.eval.plots import plot_tradeoff
from robust_mm.experiments import opponents
from robust_mm.params import MarketParams
from robust_mm.solver.attack import best_possible_score, worst_attack
from robust_mm.solver.evaluate import expected_score
from robust_mm.solver.optimal import solve

FACTORS = (0.25, 1, 5, 20, 40)  # times the usual penalty
CURVE = (0.25, 0.5, 1, 2, 5, 10, 20, 40, 80)
RESULTS, REAL = Path("results/penalty.csv"), Path("results/penalty_real.csv")


def evaluate(name: str, factor: float, seed: int | str, bid, ask) -> dict:
    p = MarketParams()
    return {
        "strategy": name,
        "penalty_factor": factor,
        "seed": seed,
        "calm": round(expected_score(bid, ask, p), 4),
        "exact_worst": round(worst_attack(bid, ask, p, opponents.ATTACK).score, 4),
    }


def train_and_evaluate(job: tuple[float, int]) -> dict:
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, quote_table, train

    factor, seed = job
    p = MarketParams()
    p, config = p._replace(phi=factor * p.phi), PPOConfig()
    params, _ = jax.jit(train, static_argnums=(1, 2))(jax.random.key(seed), p, config)
    return evaluate("PPO", factor, seed, *quote_table(make_policy(params, p, config), p))


def replay_real_days() -> list[dict]:
    """The best policy for each penalty, in the fitted simulator and on the unseen days."""
    from robust_mm.experiments import replay

    world = replay.build_world(("test", "later"))
    p = world.fit.params(replay.RISK_AVERSION)
    simple = p._replace(signal_drift=0.0, signal_flow=0.0)
    rows = []
    for factor in FACTORS:
        policy = solve(simple._replace(phi=factor * p.phi)).policy()
        rows += replay.evaluate(f"Optimal, penalty x{factor:g}", "", policy, world)
    return rows


def run(n_seeds: int, workers: int) -> None:
    p = MarketParams()
    rows = []
    for factor in CURVE:
        s = solve(p._replace(phi=factor * p.phi))
        rows.append(evaluate("Optimal", factor, "", s.bid_distance, s.ask_distance))
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = list(itertools.product(FACTORS, range(n_seeds)))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(train_and_evaluate, jobs):
            print(row, flush=True)
            rows.append(row)
    real = replay_real_days()
    for path, table in ((RESULTS, rows), (REAL, real)):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


def report() -> None:
    """Print the table (mean ± standard deviation) and draw the figure from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    with opponents.RESULTS.open() as f:
        others = [r for r in csv.DictReader(f) if r["memory"] == "no memory"]

    def points(table: list[dict]) -> np.ndarray:
        return np.array([[float(r["calm"]), float(r["exact_worst"])] for r in table])

    def describe(name: str, x: np.ndarray) -> None:
        cells = [f"{m:.2f} ± {s:.2f}" for m, s in zip(x.mean(0), x.std(0, ddof=1), strict=True)]
        print(f"{name:40s}", *cells)

    curve = points([r for r in rows if r["strategy"] == "Optimal"])
    for factor, (calm, worst) in zip(CURVE, curve, strict=True):
        print(f"Optimal, penalty x{factor:<22g} {calm:.2f} {worst:.2f}")
    penalties = {}
    for factor in FACTORS:
        chosen = [
            r for r in rows if r["strategy"] == "PPO" and float(r["penalty_factor"]) == factor
        ]
        penalties[factor] = points(chosen)
        describe(f"PPO, penalty x{factor:g}", penalties[factor])
    trained = {}
    for name in opponents.CONDITIONS.values():
        trained[name] = points([r for r in others if r["training"] == name])
        describe(name, trained[name])

    with REAL.open() as f:
        real = list(csv.DictReader(f))
    for name in dict.fromkeys(r["strategy"] for r in real):
        cells = []
        for place in ("standard simulator", "test", "later"):
            chosen = [
                r
                for r in real
                if (r["strategy"], r["place"]) == (name, place) and r["fill_rule"] != "touch"
            ]
            for column in ("profit_bp", "worst_5pct_bp"):
                cells.append(f"{np.mean([float(r[column]) for r in chosen]):8.1f}")
        print(f"{name:28s}", *cells)

    best = best_possible_score(MarketParams(), opponents.ATTACK)
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    fig = plot_tradeoff(curve, CURVE, penalties, trained, best)
    fig.savefig(figures / "tradeoff.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reuse the saved results")
    args = parser.parse_args()
    if not args.report_only:
        run(args.seeds, args.workers)
    report()


if __name__ == "__main__":
    main()
