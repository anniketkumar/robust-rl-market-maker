"""How well can the next few seconds of a real market be forecast?

Models learn from four weeks, and are scored on two later weeks and on one week three months
on. Run `make data` first. Writes results/forecast.csv, results/forecast_bins.csv and one figure.
"""

import argparse
import csv
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from robust_mm.data import splits
from robust_mm.data.bars import load_bars
from robust_mm.data.features import HORIZONS, Samples, make_samples
from robust_mm.eval.plots import plot_forecast
from robust_mm.models.forecast import Forecast, correlation, fit_linear, fit_network, r_squared

OTHER = {"SOLUSDT": "BTCUSDT", "BTCUSDT": "SOLUSDT"}
SPLITS = {"validation": splits.VALIDATION, "test": splits.TEST, "later": splits.LATER}
NETWORK = "Neural network"
N_BINS = 20
RESULTS, BINS = Path("results/forecast.csv"), Path("results/forecast_bins.csv")
# Two-sided 95% points of Student's t for a mean over this many days
T_95 = {7: 2.447, 14: 2.160}


def load_day(market: str, day: date, with_other: bool) -> Samples:
    other = load_bars(OTHER[market], day) if with_other else None
    return make_samples(load_bars(market, day), other)


def fit_models(market: str, n_seeds: int) -> list[tuple[str, int | str, bool, Forecast]]:
    """Every model as (name, seed, whether it sees the other market, forecast)."""
    alone = [load_day(market, day, False) for day in splits.TRAIN]
    models = [
        ("Imbalance only", "", False, fit_linear(alone, columns=slice(0, 1))),
        ("Linear, one market", "", False, fit_linear(alone)),
    ]
    del alone
    both = [load_day(market, day, True) for day in splits.TRAIN]
    models.append(("Linear, both markets", "", True, fit_linear(both)))
    models += [(NETWORK, seed, True, fit_network(both, seed)) for seed in range(n_seeds)]
    return models


def bins(forecast: np.ndarray, target: np.ndarray) -> list[tuple[float, float]]:
    """Mean forecast and mean actual move for equal groups, from most negative to most positive."""
    groups = np.array_split(np.argsort(forecast), N_BINS)
    return [(forecast[g].mean(), target[g].mean()) for g in groups]


def run(chosen: Sequence[str], n_seeds: int) -> None:
    rows, bin_rows = [], []
    for market in OTHER:
        models = fit_models(market, n_seeds)
        pooled = []
        for split in chosen:
            for day in SPLITS[split]:
                samples = {both: load_day(market, day, both) for both in (False, True)}
                for name, seed, both, forecast in models:
                    s = samples[both]
                    f = forecast(s)
                    if split == "test" and name == NETWORK and seed == 0:
                        pooled.append((f[:, 0], s.target[:, 0]))
                    r2, corr = r_squared(f, s.target), correlation(f, s.target)
                    for i, h in enumerate(HORIZONS):
                        rows.append(
                            {
                                "market": market,
                                "model": name,
                                "seed": seed,
                                "split": split,
                                "day": day,
                                "horizon": h,
                                "r_squared": round(float(r2[i]), 6),
                                "correlation": round(float(corr[i]), 5),
                                "forecast_std_bp": round(float(f[:, i].std()), 4),
                                "move_std_bp": round(float(s.target[:, i].std()), 4),
                            }
                        )
            print(market, split, "done", flush=True)
        if pooled:
            f, y = (np.concatenate(x) for x in zip(*pooled, strict=True))
            bin_rows += [
                {"market": market, "forecast_bp": round(a, 5), "actual_bp": round(b, 5)}
                for a, b in bins(f, y)
            ]
    for path, table in ((RESULTS, rows), (BINS, bin_rows)):
        if table:
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)


def by_day(rows: list[dict], market: str, model: str, split: str, horizon: int, column: str):
    """One value for each day, averaged over seeds."""
    values = {}
    for r in rows:
        if (r["market"], r["model"], r["split"], int(r["horizon"])) == (
            market,
            model,
            split,
            horizon,
        ):
            values.setdefault(r["day"], []).append(float(r[column]))
    return np.array([np.mean(v) for _, v in sorted(values.items())])


def report() -> None:
    """Print the tables and draw the figure from the saved results."""
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    models = list(dict.fromkeys(r["model"] for r in rows))
    chosen = list(dict.fromkeys(r["split"] for r in rows))
    for market in OTHER:
        for split in chosen:
            print(f"\n{market}, {split}: R² in %, then correlation, at {HORIZONS} seconds")
            for model in models:
                cells = []
                for column, scale, digits in (("r_squared", 100, 2), ("correlation", 1, 3)):
                    for h in HORIZONS:
                        x = scale * by_day(rows, market, model, split, h, column)
                        error = T_95[len(x)] * x.std(ddof=1) / np.sqrt(len(x))
                        cells.append(f"{x.mean():.{digits}f} ± {error:.{digits}f}")
                print(f"{model:22s}", " | ".join(cells))
    if "test" not in chosen:
        return
    with BINS.open() as f:
        bin_rows = list(csv.DictReader(f))
    points = {
        m: np.array(
            [[float(r["forecast_bp"]), float(r["actual_bp"])] for r in bin_rows if r["market"] == m]
        )
        for m in OTHER
    }
    days = {
        model: [100 * by_day(rows, "SOLUSDT", model, s, 1, "r_squared") for s in ("test", "later")]
        for model in ("Imbalance only", "Linear, both markets", NETWORK)
    }
    figures = Path("docs/figures")
    figures.mkdir(parents=True, exist_ok=True)
    plot_forecast(points, days).savefig(figures / "forecast.png", dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--validation", action="store_true", help="score the validation days, to choose settings"
    )
    parser.add_argument("--report-only", action="store_true", help="reuse the saved results")
    args = parser.parse_args()
    if not args.report_only:
        run(("validation",) if args.validation else ("test", "later"), args.seeds)
    report()


if __name__ == "__main__":
    main()
