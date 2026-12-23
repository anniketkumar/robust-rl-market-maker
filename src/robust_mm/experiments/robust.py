"""Does training against an opponent make the agent tougher than random conditions do?

Every agent here sees only its inventory and the time left, so its worst case can be worked out
exactly. Writes results/robust.csv and one figure.
"""

import argparse
import csv
import multiprocessing
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.baselines.quotes import avellaneda_stoikov, glft
from robust_mm.envs.numpy_env import Policy, Push, View, draw_shocks, simulate
from robust_mm.eval.metrics import summarise
from robust_mm.eval.plots import plot_worst_case
from robust_mm.params import MarketParams
from robust_mm.solver.attack import Attack
from robust_mm.solver.evaluate import expected_score, worst_case_score
from robust_mm.solver.optimal import solve
from robust_mm.solver.worst_case import solve_worst_case

LIMITS = (5.0, 10.0, 20.0)  # strongest drift met in training
ATTACKS = (0.0, 5.0, 10.0, 20.0, 30.0)  # strongest drift met in testing
FIGURE_LIMIT = 10.0
NAMES = {
    "normal": "PPO, normal training",
    "per_episode": "PPO, random per episode",
    "persistent": "PPO, random persistent",
    "adversarial": "PPO, adversarial",
}
BEST_DEFENCE = "Best defence"
N_EPISODES = 20_000
EVAL_SEED = 0
RESULTS = Path("results/robust.csv")


def to_table(policy: Policy, p: MarketParams) -> tuple[np.ndarray, np.ndarray]:
    q = np.arange(-p.q_max, p.q_max + 1)
    rows = [policy(View(step, q)) for step in range(p.n_steps)]
    return np.stack([bid for bid, _ in rows]), np.stack([ask for _, ask in rows])


def evaluate(name: str, limit: float | str, seed: int | str, bid, ask, opponent=None) -> dict:
    """Exact scores under the worst attack of each strength, and simulated tail losses."""
    p = MarketParams()
    row = {"strategy": name, "trained_limit": limit, "seed": seed}
    row |= {f"score_{a:g}": worst_case_score(bid, ask, p, a) for a in ATTACKS}

    shocks = draw_shocks(np.random.default_rng(EVAL_SEED), p.n_steps, N_EPISODES)

    def policy(view):
        column = view.inventory + p.q_max
        return bid[view.step, column], ask[view.step, column]

    for a in (0.0, FIGURE_LIMIT):
        episodes = simulate(policy, p, shocks, lambda v, a=a: Push(-a * np.sign(v.inventory)))
        row[f"worst_5pct_pnl_{a:g}"] = summarise(episodes)["worst_5pct_pnl"]
    # How well the trained opponent does. It can at best match the worst attack.
    row["score_vs_trained_opponent"] = (
        "" if opponent is None else expected_score(bid, ask, p, limit * opponent)
    )
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def train_and_evaluate(job: tuple[str, float, int]) -> dict:
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, quote_table, train
    from robust_mm.agents.robust import opponent_table, train_robust

    condition, limit, seed = job
    p, config, key = MarketParams(), PPOConfig(), jax.random.key(seed)
    opponent = None
    if condition == "normal":
        params, _ = jax.jit(train, static_argnums=(1, 2))(key, p, config)
    else:
        run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
        params, opponent_params, _ = run(key, p, config, condition, Attack(limit))
        if condition == "adversarial":
            opponent = np.asarray(opponent_table(opponent_params, p), dtype=float)
    bid, ask = quote_table(make_policy(params, p, config), p)
    return evaluate(NAMES[condition], limit, seed, bid, ask, opponent)


def run(n_seeds: int, workers: int) -> None:
    p = MarketParams()
    usual = solve(p)
    rows = [
        evaluate("Avellaneda-Stoikov", "", "", *to_table(avellaneda_stoikov(0.1, p), p)),
        evaluate("GLFT", "", "", *to_table(glft(0.1, p), p)),
        evaluate("Optimal without attacks", "", "", usual.bid_distance, usual.ask_distance),
    ]
    for limit in ATTACKS[1:]:
        best = solve_worst_case(p, limit)
        rows.append(evaluate(BEST_DEFENCE, limit, "", best.bid_distance, best.ask_distance))

    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = [("normal", 0.0, seed) for seed in range(n_seeds)]
    jobs += [
        (condition, limit, seed)
        for condition in ("per_episode", "persistent", "adversarial")
        for limit in LIMITS
        for seed in range(n_seeds)
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(train_and_evaluate, jobs):
            print(*[row[k] for k in ("strategy", "trained_limit", "seed", "score_0", "score_10")])
            rows.append(row)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report() -> None:
    """Print the table (mean ± standard deviation) and draw the figure from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["strategy"], r["trained_limit"]), []).append(r)
    columns = [f"score_{a:g}" for a in ATTACKS]
    columns += ["worst_5pct_pnl_0", "worst_5pct_pnl_10", "score_vs_trained_opponent"]
    print(" " * 34, *columns)
    for (name, limit), group in groups.items():
        cells = []
        for c in columns:
            x = np.array([float(r[c]) for r in group if r[c]])
            cells.append(
                f"{x.mean():.2f}±{x.std(ddof=1):.2f}"
                if len(x) > 1
                else f"{x[0]:.2f}"
                if len(x)
                else "-"
            )
        print(f"{name:28s}{limit:>5s}", *cells)

    def curves(name: str, limit: float) -> np.ndarray:
        group = next(g for (n, m), g in groups.items() if n == name and m and float(m) == limit)
        return np.array([[float(r[f"score_{a:g}"]) for a in ATTACKS] for r in group])

    lines = {name: curves(name, FIGURE_LIMIT if c != "normal" else 0) for c, name in NAMES.items()}
    best = [float(groups[("Optimal without attacks", "")][0]["score_0"])]
    best += [curves(BEST_DEFENCE, a)[0, i] for i, a in enumerate(ATTACKS) if a]
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    fig = plot_worst_case(ATTACKS, lines, np.array(best), FIGURE_LIMIT)
    fig.savefig(figures / "worst_case.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reuse results/robust.csv")
    args = parser.parse_args()
    if not args.report_only:
        run(args.seeds, args.workers)
    report()


if __name__ == "__main__":
    main()
