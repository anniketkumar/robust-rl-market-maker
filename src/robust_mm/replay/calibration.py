"""Choose the simulator's settings so that it looks like a real market.

This is the textbook recipe. It measures how much the price moves, how often a quote fills at each
distance, and what the forecast is worth. It assumes, as the simulator does, that whether a quote
fills in a second has nothing to do with where the price goes in that same second, beyond what
the forecast says. `adverse_selection` measures how wrong that is, and `move_flow` is the setting
that corrects it.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl

from robust_mm.data.features import Samples, mid_price
from robust_mm.params import MarketParams, penalty_from_risk_aversion

DISTANCES = np.array([0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7])  # bp from the mid-price


class Fit(NamedTuple):
    move_bp: float  # standard deviation of the price move in one second
    fills: float  # rate per second at the mid-price
    decay: float  # how quickly that rate falls, per bp
    forecast_bp: float  # usual size of the one-second forecast
    drift_bp: float  # actual move for a forecast of usual size
    flow: float  # how strongly orders follow the forecast
    fade: float  # how quickly the forecast fades, per second
    move_flow: float  # how strongly orders go with the price move of the same second

    @property
    def unit_bp(self) -> float:
        """Size of one price unit in the simulator.

        It is chosen so that fills fall with distance as fast as in the textbook market. The
        agents' networks then see numbers of the size they were designed for.
        """
        return MarketParams().k / self.decay

    def params(
        self, risk_aversion: float = 0.01, n_steps: int = 200, corrected: bool = False
    ) -> MarketParams:
        """The fitted market, with one second as the step and the unit of time.

        The textbook market leaves out `move_flow`, and the corrected one has it.
        """
        sigma = self.move_bp / self.unit_bp
        return MarketParams(
            sigma=sigma,
            A=self.fills,
            k=MarketParams().k,
            dt=1.0,
            n_steps=n_steps,
            phi=penalty_from_risk_aversion(risk_aversion, sigma),
            signal_drift=self.drift_bp / self.unit_bp,
            signal_flow=self.flow,
            signal_decay=self.fade,
            move_flow=self.move_flow if corrected else 0.0,
        )


def reached(bars: pl.DataFrame, s: Samples) -> tuple[np.ndarray, np.ndarray]:
    """How far above and below the mid-price the next second's trades went, in bp."""
    rows = bars[s.second]
    mid = mid_price(rows)
    up = 1e4 * (rows["next_highest_buy"].fill_null(-np.inf).to_numpy() / mid - 1)
    down = 1e4 * (1 - rows["next_lowest_sell"].fill_null(np.inf).to_numpy() / mid)
    return up, down


def fit_market(
    bars: Sequence[pl.DataFrame], samples: Sequence[Samples], forecasts: Sequence[np.ndarray]
) -> Fit:
    """`forecasts` are one-second forecasts in bp. Use training days only."""
    move = np.concatenate([s.target[:, 0] for s in samples])
    forecast = np.concatenate(forecasts)
    size = float(forecast.std())
    signal = forecast / size
    up, down = (
        np.concatenate(x)
        for x in zip(*(reached(b, s) for b, s in zip(bars, samples, strict=True)), strict=True)
    )

    def rate(hit: np.ndarray) -> float:
        return -np.log(1 - hit.mean())

    rates = [rate(np.concatenate([up, down]) > d) for d in DISTANCES]
    slope, intercept = np.polyfit(DISTANCES, np.log(rates), 1)

    # Compare the side the forecast points to with the other one.
    toward, away = np.where(signal > 0, up, down), np.where(signal > 0, down, up)
    ratios = [np.log(rate(toward > d) / rate(away > d)) for d in DISTANCES]
    against = [
        np.concatenate([move[up > d], -move[down > d]]).mean() / move.std() for d in DISTANCES
    ]
    left = np.mean([np.corrcoef(f[:-1], f[1:])[0, 1] for f in forecasts])
    return Fit(
        move_bp=float(move.std()),
        fills=float(np.exp(intercept)),
        decay=float(-slope),
        forecast_bp=size,
        drift_bp=float((move * signal).mean() / (signal**2).mean()),
        flow=float(np.mean(ratios) / 2 / np.abs(signal).mean()),
        fade=float(-np.log(left)),
        move_flow=fit_move_flow(np.array(rates), np.array(against)),
    )


def move_after_fill(rates: np.ndarray, move_flow: float) -> np.ndarray:
    """Mean price move against the market maker in the second of a fill, in the simulator.

    One value for each fill rate, in standard deviations of the move.
    """
    z = np.linspace(-6, 6, 601)[:, None]
    weight = np.exp(-(z**2) / 2)
    filled = weight * (1 - np.exp(-rates * np.exp(move_flow * z - move_flow**2 / 2)))
    return (z * filled).sum(axis=0) / filled.sum(axis=0)


def fit_move_flow(rates: np.ndarray, against: np.ndarray) -> float:
    """The setting whose fills are followed by the price moves seen in the data."""
    choices = np.linspace(0, 3, 301)
    errors = [((move_after_fill(rates, c) - against) ** 2).mean() for c in choices]
    return float(choices[np.argmin(errors)])


def adverse_selection(bars: Sequence[pl.DataFrame], samples: Sequence[Samples]) -> list[dict]:
    """What a fill is worth at each distance, one second after the quote was chosen.

    The simulator pays the distance. The real market pays the distance minus how far the price
    moved against the market maker in the same second.
    """
    table = []
    days = [(*reached(b, s), s.target[:, 0]) for b, s in zip(bars, samples, strict=True)]
    for d in DISTANCES:
        sold = [move[up > d] for up, _, move in days]
        bought = [-move[down > d] for _, down, move in days]
        against = np.concatenate(sold + bought)
        n = 2 * sum(len(move) for _, _, move in days)
        table.append(
            {
                "distance_bp": float(d),
                "filled": len(against) / n,
                "earned_bp": float(d - against.mean()),
            }
        )
    return table
