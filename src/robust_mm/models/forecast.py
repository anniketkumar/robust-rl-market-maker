"""Forecasts of the next price moves: a straight-line fit and a small neural network.

Both predict moves in units of recent volatility, so that a wild hour does not drown out a quiet
one, and the result is turned back into basis points.
"""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from robust_mm.agents.ppo import init_mlp, mlp
from robust_mm.data.features import Samples

LIMIT = 5.0  # inputs and targets beyond this many standard deviations are cut off

Forecast = Callable[[Samples], np.ndarray]  # moves in bp, (seconds, horizons)


class Scaler(NamedTuple):
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        return cls(x.mean(axis=0), x.std(axis=0) + 1e-9)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -LIMIT, LIMIT)


def training_data(days: list[Samples]) -> tuple[Scaler, np.ndarray, np.ndarray, np.ndarray]:
    """Scaled inputs and targets of all days, and the scale of each target."""
    raw = np.concatenate([d.features for d in days])
    scaler = Scaler.fit(raw)
    y = np.concatenate([d.target / d.volatility[:, None] for d in days])
    y_scale = y.std(axis=0)
    return scaler, scaler(raw), np.clip(y / y_scale, -LIMIT, LIMIT), y_scale


def fit_linear(days: list[Samples], penalty: float = 1e-4, columns=slice(None)) -> Forecast:
    """Ridge regression. `penalty` is a share of the number of rows."""
    scaler, x, y, y_scale = training_data(days)
    x = x[:, columns]
    weights = np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[1]), x.T @ y)
    return lambda s: scaler(s.features)[:, columns] @ weights * y_scale * s.volatility[:, None]


class NetworkConfig(NamedTuple):
    hidden: int = 128
    epochs: int = 8
    batch: int = 4096
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2


@partial(jax.jit, static_argnums=(3,))
def _train(key, x, y, config: NetworkConfig):
    init_key, *epoch_keys = jax.random.split(key, config.epochs + 1)
    sizes = [x.shape[1], config.hidden, config.hidden, y.shape[1]]
    params = init_mlp(init_key, sizes, last_scale=0.01)
    n_batches = len(x) // config.batch
    schedule = optax.cosine_decay_schedule(config.learning_rate, config.epochs * n_batches)
    optimiser = optax.adamw(schedule, weight_decay=config.weight_decay)

    def loss_fn(params, x, y):
        return ((mlp(params, x) - y) ** 2).mean()

    def step(carry, rows):
        params, state = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, x[rows], y[rows])
        updates, state = optimiser.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), loss

    def epoch(carry, key):
        order = jax.random.permutation(key, len(x))[: n_batches * config.batch]
        carry, losses = jax.lax.scan(step, carry, order.reshape(n_batches, -1))
        return carry, losses.mean()

    (params, _), losses = jax.lax.scan(
        epoch, (params, optimiser.init(params)), jnp.stack(epoch_keys)
    )
    return params, losses


def fit_network(days: list[Samples], seed: int, config: NetworkConfig | None = None) -> Forecast:
    scaler, x, y, y_scale = training_data(days)
    x, y = jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32)
    params, _ = _train(jax.random.key(seed), x, y, config or NetworkConfig())
    predict = jax.jit(mlp)

    def forecast(s: Samples) -> np.ndarray:
        scaled = jnp.asarray(scaler(s.features), jnp.float32)
        return np.asarray(predict(params, scaled), float) * y_scale * s.volatility[:, None]

    return forecast


def r_squared(forecast: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Share of the squared moves explained, for each horizon. Always forecasting zero scores 0."""
    return 1 - ((target - forecast) ** 2).sum(axis=0) / (target**2).sum(axis=0)


def correlation(forecast: np.ndarray, target: np.ndarray) -> np.ndarray:
    f, t = forecast - forecast.mean(axis=0), target - target.mean(axis=0)
    return (f * t).sum(axis=0) / np.sqrt((f**2).sum(axis=0) * (t**2).sum(axis=0))
