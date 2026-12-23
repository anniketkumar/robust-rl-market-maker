"""Do results from the simulator survive on real days?

The simulator is fitted to four weeks of Solana futures. Agents train in it, in a corrected
version of it, or directly on those real days. Then every agent is replayed on days that nothing
has seen. Run `make data` first. Writes results/calibration.csv, results/replay.csv and one figure.
"""

import argparse
import csv
import itertools
import multiprocessing
import os
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.baselines.quotes import avellaneda_stoikov, glft
from robust_mm.data import splits
from robust_mm.data.bars import load_bars
from robust_mm.envs.numpy_env import Policy, draw_shocks, simulate
from robust_mm.eval.metrics import summarise, worst_share_mean
from robust_mm.eval.plots import plot_reality
from robust_mm.experiments.forecast import T_95, load_day
from robust_mm.models.forecast import fit_linear
from robust_mm.params import MarketParams
from robust_mm.replay.calibration import Fit, adverse_selection, fit_market, move_after_fill
from robust_mm.replay.simulate import replay
from robust_mm.replay.tape import Tape, back_to_back, make_tape
from robust_mm.solver.attack import Attack
from robust_mm.solver.optimal import solve
from robust_mm.solver.signal import solve_with_signal
from robust_mm.solver.worst_case import solve_worst_case

MARKET = "SOLUSDT"
RISK_AVERSION = 0.01
FEE_BP = 2.0  # example maker fee of an ordinary user
TRAINING = {
    "normal": "PPO, standard simulator",
    "per_episode": "PPO, random per episode",
    "persistent": "PPO, random persistent",
    "adversarial": "PPO, against an opponent",
    "corrected": "PPO, corrected simulator",
    "real": "PPO, real days",
}
PLACES = {"standard simulator": False, "corrected simulator": True}
UNSEEN = {"validation": splits.VALIDATION, "test": splits.TEST, "later": splits.LATER}
N_EPISODES = 10_000
CALIBRATION, RESULTS = Path("results/calibration.csv"), Path("results/replay.csv")


class World(NamedTuple):
    """Everything that is made from the data."""

    fit: Fit
    fills: list[dict]  # what a fill earns at each distance
    train: Tape
    unseen: dict[str, dict[str, Tape]]  # split -> day -> tape


def build_world(chosen: tuple[str, ...]) -> World:
    """The forecast and the fit use training days only."""
    samples = [load_day(MARKET, day, True) for day in splits.TRAIN]
    bars = [load_bars(MARKET, day) for day in splits.TRAIN]
    model = fit_linear(samples)
    forecasts = [model(s)[:, 0] for s in samples]
    fit = fit_market(bars, samples, forecasts)
    n_steps = fit.params().n_steps

    def tape(day) -> Tape:
        s = load_day(MARKET, day, True)
        bars = [load_bars(MARKET, day)]
        return make_tape(bars, [s], [model(s)[:, 0]], fit.forecast_bp, n_steps)

    return World(
        fit,
        adverse_selection(bars, samples),
        make_tape(bars, samples, forecasts, fit.forecast_bp, n_steps),
        {split: {str(day): tape(day) for day in UNSEEN[split]} for split in chosen},
    )


def attack(p: MarketParams) -> Attack:
    """The opponent from the earlier experiments, scaled to this market's volatility."""
    usual = MarketParams()
    strength = 10.0 * np.sqrt(usual.dt) / usual.sigma  # push in one step / usual move in one step
    return Attack(float(strength * p.sigma / np.sqrt(p.dt)), 0.5, 0.5, sees_past=True)


def evaluate(name: str, seed: int | str, policy: Policy, world: World) -> list[dict]:
    """Profits are in bp for each episode of 200 seconds, trading one unit at a time."""
    unit, rows = world.fit.unit_bp, []

    def add(place: str, day: str, rule: str, episodes) -> None:
        numbers = summarise(episodes)
        rows.append(
            {
                "strategy": name,
                "seed": seed,
                "place": place,
                "day": day,
                "fill_rule": rule,
                "episodes": episodes.pnl.size,
                "profit_bp": round(unit * numbers["mean_pnl"], 4),
                "score_bp": round(unit * numbers["score"], 4),
                "worst_5pct_bp": round(unit * worst_share_mean(episodes.pnl), 4),
                "fills": round(numbers["fills_per_episode"], 4),
                "average_inventory": round(numbers["mean_abs_inventory"], 4),
            }
        )

    for place, corrected in PLACES.items():
        p = world.fit.params(RISK_AVERSION, corrected=corrected)
        shocks = draw_shocks(np.random.default_rng(0), p.n_steps, N_EPISODES)
        add(place, "", "", simulate(policy, p, shocks))
    p = world.fit.params(RISK_AVERSION)
    for split, days in world.unseen.items():
        for day, tape in days.items():
            starts = back_to_back(tape, p.n_steps)
            for rule in ("through", "touch"):
                add(split, day, rule, replay(policy, tape, starts, p, unit, touch=rule == "touch"))
    return rows


def references(world: World) -> dict[str, Policy]:
    p = world.fit.params(RISK_AVERSION)
    simple = p._replace(signal_drift=0.0, signal_flow=0.0)
    robust = solve_worst_case(simple, attack(p).drift, np.linspace(0, 3, 121))
    return {
        "Avellaneda-Stoikov": avellaneda_stoikov(RISK_AVERSION, p),
        "GLFT": glft(RISK_AVERSION, p),
        "Optimal, no signal": solve(simple).policy(),
        "Near-optimal with signal": solve_with_signal(p),
        "Best defence, price only": robust.policy(),
    }


_world: World | None = None


def _start_worker(chosen: tuple[str, ...]) -> None:
    global _world
    _world = build_world(chosen)


def train_and_evaluate(job: tuple[str, int]) -> list[dict]:
    import jax

    from robust_mm.agents.ppo import PPOConfig, make_policy, train
    from robust_mm.agents.robust import train_robust
    from robust_mm.agents.tape import train_on_tape

    training, seed = job
    fit, key = _world.fit, jax.random.key(seed)
    config, p = PPOConfig(sees_signal=True), fit.params(RISK_AVERSION)
    if training == "real":
        tape = jax.tree.map(jax.numpy.asarray, _world.train)
        run = jax.jit(train_on_tape, static_argnums=(2, 3, 4))
        params, _ = run(key, tape, p, fit.unit_bp, config)
    elif training in ("normal", "corrected"):
        market = fit.params(RISK_AVERSION, corrected=training == "corrected")
        params, _ = jax.jit(train, static_argnums=(1, 2))(key, market, config)
    else:
        run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
        params, _, _ = run(key, p, config, training, attack(p))
    return evaluate(TRAINING[training], seed, make_policy(params, p, config), _world)


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(chosen: tuple[str, ...], n_seeds: int, workers: int) -> None:
    world = build_world(chosen)
    fit = world.fit
    print(fit)
    rates = -np.log(1 - np.array([r["filled"] for r in world.fills]))
    corrected = fit.move_bp * move_after_fill(rates, fit.move_flow)
    settings = [{"kind": "setting", "name": k, "value": v} for k, v in fit._asdict().items()]
    table = [
        {"kind": kind, "name": r["distance_bp"], "value": value}
        for r, against in zip(world.fills, corrected, strict=True)
        for kind, value in (
            ("filled", r["filled"]),
            ("earned", r["earned_bp"]),
            ("earned in corrected simulator", r["distance_bp"] - against),
        )
    ]
    write(CALIBRATION, [r | {"value": round(float(r["value"]), 6)} for r in settings + table])

    rows = []
    for name, policy in references(world).items():
        rows += evaluate(name, "", policy, world)
        print(name, "done", flush=True)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    jobs = list(itertools.product(TRAINING, range(n_seeds)))
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, _start_worker, (chosen,)) as pool:
        for job, result in zip(jobs, pool.imap(train_and_evaluate, jobs), strict=True):
            print(*job, "done", flush=True)
            rows += result
    write(RESULTS, rows)


def by_day(rows: list[dict], strategy: str, place: str, rule: str, column: str) -> np.ndarray:
    """One value for each day, averaged over seeds."""
    values = {}
    for r in rows:
        if (r["strategy"], r["place"], r["fill_rule"]) == (strategy, place, rule):
            values.setdefault(r["day"], []).append(float(r[column]))
    return np.array([np.mean(v) for _, v in sorted(values.items())])


def report() -> None:
    """Print the tables and draw the figure from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["strategy"] for r in rows))
    chosen = [s for s in UNSEEN if any(r["place"] == s for r in rows)]
    print("Profit in bp for each episode of 200 seconds")
    for place in PLACES:
        print(f"\n{place}: profit, score, fills")
        for name in names:
            cells = [
                by_day(rows, name, place, "", c)[0] for c in ("profit_bp", "score_bp", "fills")
            ]
            print(f"  {name:28s}", *(f"{x:8.1f}" for x in cells))
    for split, rule in itertools.product(chosen, ("through", "touch")):
        print(f"\n{split}, {rule}: profit, score, worst 5%, fills, for each fill, after fees")
        for name in names:
            profit, score, worst, fills = (
                by_day(rows, name, split, rule, c)
                for c in ("profit_bp", "score_bp", "worst_5pct_bp", "fills")
            )
            cells = [
                f"{x.mean():7.2f} ± {T_95[len(x)] * x.std(ddof=1) / np.sqrt(len(x)):.2f}"
                for x in (profit, score, worst, fills)
            ]
            cells.append(f"{profit.mean() / fills.mean():.2f}")
            cells.append(f"{(profit - FEE_BP * fills).mean():.1f}")
            print(f"  {name:28s}", " | ".join(cells))
    if "test" not in chosen:
        return
    with CALIBRATION.open() as f:
        saved = list(csv.DictReader(f))
    earned = {
        kind: np.array([[float(r["name"]), float(r["value"])] for r in saved if r["kind"] == kind])
        for kind in ("earned", "earned in corrected simulator")
    }
    profits = {
        name: (
            by_day(rows, name, "standard simulator", "", "profit_bp")[0],
            by_day(rows, name, "test", "through", "profit_bp").mean(),
        )
        for name in names
    }
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    plot_reality(earned, profits).savefig(figures / "reality.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--validation", action="store_true", help="replay the validation days, to choose settings"
    )
    parser.add_argument("--report-only", action="store_true", help="reuse the saved results")
    args = parser.parse_args()
    if not args.report_only:
        chosen = ("validation",) if args.validation else ("test", "later")
        run(chosen, args.seeds, args.workers)
    report()


if __name__ == "__main__":
    main()
