"""Does memory make an agent tougher, and does toughness carry over to opponents it never met?

The attack is richer than in the robust experiment: the opponent has a limited budget for pushing
the price, and it can tilt the orders as informed traders would. Every finished agent then faces
several opponents that it never trained against. Writes results/opponents.csv and one figure.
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
from robust_mm.envs.numpy_env import Policy, Push, Pusher, View, draw_shocks, simulate
from robust_mm.eval.metrics import summarise
from robust_mm.eval.plots import plot_toughness
from robust_mm.experiments.robust import to_table
from robust_mm.params import MarketParams
from robust_mm.solver.attack import Attack, best_possible_score, follow, worst_attack
from robust_mm.solver.optimal import solve
from robust_mm.solver.worst_case import solve_worst_case

# On average, random pushes use half of the full strength. The budget gives the opponent the
# same amount to spend.
ATTACK = Attack(drift=10.0, tilt=0.5, budget=0.5, sees_past=True)
MEMORY = {"none": "no memory", "averages": "memory"}
CONDITIONS = {
    "normal": "Normal",
    "per_episode": "Random per episode",
    "persistent": "Random persistent",
    "adversarial": "Opponent",
    "pool": "Opponent and its past versions",
}
BEST_POSSIBLE = "Best possible"
N_EPISODES = 20_000
EVAL_SEED = 0
NEW_OPPONENT_SEED = 1000  # added to the agent's seed
RESULTS = Path("results/opponents.csv")


def random_conditions(p: MarketParams, hold: int = 20) -> Pusher:
    """The random persistent conditions from training, at full strength and with a fixed seed."""
    shape = (-(-p.n_steps // hold), N_EPISODES)
    rng = np.random.default_rng(EVAL_SEED + 1)
    drift = rng.uniform(-ATTACK.drift, ATTACK.drift, shape)
    tilt = rng.uniform(-ATTACK.tilt, ATTACK.tilt, shape)
    return lambda view: Push(drift[view.step // hold], tilt[view.step // hold])


def planned_attacks(p: MarketParams) -> dict[str, Pusher]:
    """The exact worst attacks on two policies that are not learned."""
    usual, robust = solve(p), solve_worst_case(p, ATTACK.drift)
    return {
        f"planned_against_{name}": follow(
            worst_attack(s.bid_distance, s.ask_distance, p, ATTACK), p
        )
        for name, s in (("usual_optimum", usual), ("best_defence", robust))
    }


def evaluate(policy: Policy, attacks: dict[str, Pusher], bid, ask) -> dict:
    """Mean scores in calm and random conditions, and against every opponent.

    `bid` and `ask` are the policy's quotes when it remembers nothing, by step and inventory. The
    exact worst attack on them is one more opponent. If the policy has no memory, no opponent can
    do more damage.
    """
    p = MarketParams()
    shocks = draw_shocks(np.random.default_rng(EVAL_SEED), p.n_steps, N_EPISODES)
    plan = follow(worst_attack(bid, ask, p, ATTACK), p)
    attacks = planned_attacks(p) | {"planned_against_itself": plan} | attacks
    results = {name: summarise(simulate(policy, p, shocks, push)) for name, push in attacks.items()}
    worst = min(results, key=lambda name: results[name]["score"])
    row = {
        "calm": summarise(simulate(policy, p, shocks))["score"],
        "random": summarise(simulate(policy, p, shocks, random_conditions(p)))["score"],
        "worst": results[worst]["score"],
        "worst_5pct_pnl": results[worst]["worst_5pct_pnl"],
        "worst_opponent": worst,
    }
    return row | {f"vs_{name}": result["score"] for name, result in results.items()}


def reference(name: str, bid: np.ndarray, ask: np.ndarray) -> dict:
    p = MarketParams()

    def policy(view: View) -> tuple[np.ndarray, np.ndarray]:
        cell = view.step, view.inventory + p.q_max
        return bid[cell], ask[cell]

    row = {"training": name, "memory": "", "seed": ""} | evaluate(policy, {}, bid, ask)
    return row | {"exact_worst": worst_attack(bid, ask, p, ATTACK).score}


def train_pair(job: tuple[str, str, int, int]) -> tuple:
    """Train one agent, then a new opponent from scratch against the finished agent."""
    import jax

    from robust_mm.agents.ppo import PPOConfig, train
    from robust_mm.agents.robust import train_opponent, train_robust

    memory, condition, seed, n_updates = job
    p, key = MarketParams(), jax.random.key(seed)
    config = PPOConfig(memory=memory, n_updates=n_updates)
    trained_with = None
    if condition == "normal":
        agent, _ = jax.jit(train, static_argnums=(1, 2))(key, p, config)
    else:
        run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
        agent, opponent, _ = run(key, p, config, condition, ATTACK)
        if condition in ("adversarial", "pool"):
            trained_with = opponent
    run = jax.jit(train_opponent, static_argnums=(2, 3, 4, 5))
    new_key = jax.random.key(NEW_OPPONENT_SEED + seed)
    new, _ = run(new_key, agent, p, config, ATTACK, min(150, n_updates))
    return (memory, condition, seed), *jax.tree.map(np.asarray, (agent, trained_with, new))


def evaluate_agent(task: tuple) -> dict:
    """Test one agent on its own new opponent and on those trained against the other agents."""
    from robust_mm.agents.ppo import PPOConfig, make_policy, quote_table
    from robust_mm.agents.robust import make_pusher

    ((memory, condition, seed), agent, trained_with, new), others = task
    p = MarketParams()
    policy = make_policy(agent, p, PPOConfig(memory=memory))
    # Without price moves and trades to remember, an agent with memory sees only the present.
    bid, ask = quote_table(policy, p)
    attacks = {"new_opponent": make_pusher(new, p, ATTACK)}
    attacks |= {f"opponent_of_{k}": make_pusher(o, p, ATTACK) for k, o in others.items()}
    row = {"training": CONDITIONS[condition], "memory": MEMORY[memory], "seed": seed}
    row |= evaluate(policy, attacks, bid, ask)
    if memory == "none":
        row["exact_worst"] = worst_attack(bid, ask, p, ATTACK).score
    if trained_with is not None:
        # The opponent it already knows. This one does not count towards the worst.
        shocks = draw_shocks(np.random.default_rng(EVAL_SEED), p.n_steps, N_EPISODES)
        known = make_pusher(trained_with, p, ATTACK)
        row["vs_training_opponent"] = summarise(simulate(policy, p, shocks, known))["score"]
    return row


def run(n_seeds: int, workers: int, n_updates: int) -> None:
    p = MarketParams()
    usual, robust = solve(p), solve_worst_case(p, ATTACK.drift)
    rows = [
        reference("Avellaneda-Stoikov", *to_table(avellaneda_stoikov(0.1, p), p)),
        reference("GLFT", *to_table(glft(0.1, p), p)),
        reference("Optimal without attacks", usual.bid_distance, usual.ask_distance),
        reference("Best defence, price only", robust.bid_distance, robust.ask_distance),
        {
            "training": BEST_POSSIBLE,
            "exact_worst": best_possible_score(p, ATTACK, np.linspace(0, 3, 121)),
        },
    ]
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = [(*job, n_updates) for job in itertools.product(MEMORY, CONDITIONS, range(n_seeds))]
    trained = []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for result in pool.imap(train_pair, jobs):
            print("trained", *result[0], flush=True)
            trained.append(result)
        tasks = []
        for result in trained:
            others = {
                f"{memory}_{condition}": new
                for (memory, condition, seed), _, _, new in trained
                if seed == result[0][2] and (memory, condition) != result[0][:2]
            }
            tasks.append((result, others))
        for row in pool.imap(evaluate_agent, tasks):
            print(row["training"], row["memory"], row["seed"], round(row["worst"], 2), flush=True)
            rows.append(row)

    columns = list(dict.fromkeys(name for row in rows for name in row))
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def report() -> None:
    """Print the table (mean ± standard deviation) and draw the figure from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["training"], r["memory"]), []).append(r)
    columns = ["calm", "random", "vs_training_opponent", "vs_new_opponent", "worst"]
    columns += ["exact_worst", "worst_5pct_pnl"]
    print(" " * 42, *columns)
    for (training, memory), group in groups.items():
        cells = []
        for c in columns:
            x = np.array([float(r[c]) for r in group if r[c]])
            spread = f"±{x.std(ddof=1):.2f}" if len(x) > 1 else ""
            cells.append(f"{x.mean():.2f}{spread}" if len(x) else "-")
        print(f"{training:32s}{memory:10s}", *cells)

    scores = {
        memory: [
            np.array([float(r["worst"]) for r in groups[c, memory]]) for c in CONDITIONS.values()
        ]
        for memory in MEMORY.values()
    }
    best = float(groups[BEST_POSSIBLE, ""][0]["exact_worst"])
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    fig = plot_toughness(list(CONDITIONS.values()), scores, best)
    fig.savefig(figures / "toughness.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--updates", type=int, default=250, help="fewer for a quick check")
    parser.add_argument("--report-only", action="store_true", help="reuse results/opponents.csv")
    args = parser.parse_args()
    if not args.report_only:
        run(args.seeds, args.workers, args.updates)
    report()


if __name__ == "__main__":
    main()
