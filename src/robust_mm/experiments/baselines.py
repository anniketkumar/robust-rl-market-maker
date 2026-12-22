"""Compare the closed-form strategies with the best possible policy.

Writes results/baselines.csv and the two figures shown in the README.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.baselines.quotes import avellaneda_stoikov, glft, symmetric
from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.eval.metrics import summarise
from robust_mm.eval.plots import plot_episode, plot_skew
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import solve

GAMMA = 0.1
N_EPISODES = 20_000
SEED = 0


def main() -> None:
    p = MarketParams()
    solution = solve(p)
    policies = {
        "Symmetric": symmetric(GAMMA, p),
        "Avellaneda-Stoikov": avellaneda_stoikov(GAMMA, p),
        "GLFT": glft(GAMMA, p),
        "Optimal": solution.policy(),
    }

    results, figures = Path("results"), Path("docs/figures")
    results.mkdir(exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    shocks = draw_shocks(np.random.default_rng(SEED), p.n_steps, N_EPISODES)
    rows = []
    for name, policy in policies.items():
        summary = summarise(simulate(policy, p, shocks))
        rows.append({"strategy": name} | {k: round(v, 3) for k, v in summary.items()})
    with (results / "baselines.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Best possible score: {solution.score:.2f}")
    for row in rows:
        print(row)

    one = draw_shocks(np.random.default_rng(SEED), p.n_steps, 1)
    plot_episode(simulate(solution.policy(), p, one), p).savefig(figures / "episode.png", dpi=160)

    q = np.arange(-5, 6)
    start = {
        name: policy(0, q, np.zeros(len(q)))
        for name, policy in policies.items()
        if name != "Symmetric"
    }
    plot_skew(start, q).savefig(figures / "skew.png", dpi=160)


if __name__ == "__main__":
    main()
