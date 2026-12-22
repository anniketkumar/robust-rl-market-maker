"""Fast market simulator for training. The same market as `numpy_env`, one step at a time.

Every function is pure, so whole batches of episodes can be compiled with `jax.jit` and
run side by side with `jax.vmap`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from robust_mm.params import MarketParams


class State(NamedTuple):
    step: jax.Array  # an integer: adding up dt in 32-bit floats would give 201 steps, not 200
    mid: jax.Array
    inventory: jax.Array


class Shock(NamedTuple):
    """The randomness of one step."""

    bid: jax.Array  # uniform on [0, 1)
    ask: jax.Array
    price: jax.Array  # standard normal


class Info(NamedTuple):
    """Parts of the reward, kept for evaluation."""

    spread_capture: jax.Array
    inventory_pnl: jax.Array
    penalty: jax.Array
    bid_filled: jax.Array
    ask_filled: jax.Array


def reset(p: MarketParams) -> State:
    return State(step=jnp.array(0), mid=jnp.array(p.s0, float), inventory=jnp.array(0))


def observe(state: State, p: MarketParams) -> jax.Array:
    """Inventory and time left. In this market nothing else helps."""
    return jnp.array([state.inventory / p.q_max, 1 - state.step / p.n_steps])


def draw_shock(key: jax.Array) -> Shock:
    bid_key, ask_key, price_key = jax.random.split(key, 3)
    return Shock(
        jax.random.uniform(bid_key), jax.random.uniform(ask_key), jax.random.normal(price_key)
    )


def fill_probability(distance: jax.Array, p: MarketParams) -> jax.Array:
    return 1 - jnp.exp(-p.A * jnp.exp(-p.k * distance) * p.dt)


def apply_shock(
    state: State, action: jax.Array, shock: Shock, p: MarketParams
) -> tuple[State, jax.Array, jax.Array, Info]:
    """Advance one step. `action` holds the bid and ask distances from the mid-price."""
    bid_distance, ask_distance = action
    q = state.inventory
    bid_filled = (shock.bid < fill_probability(bid_distance, p)) & (q < p.q_max)
    ask_filled = (shock.ask < fill_probability(ask_distance, p)) & (q > -p.q_max)
    q = q + bid_filled.astype(int) - ask_filled.astype(int)
    move = p.sigma * jnp.sqrt(p.dt) * shock.price

    # Add up the pieces of the profit directly. Subtracting one total wealth from the
    # next would lose precision, because both are large.
    info = Info(
        spread_capture=bid_filled * bid_distance + ask_filled * ask_distance,
        inventory_pnl=q * move,
        penalty=p.phi * q**2 * p.dt,
        bid_filled=bid_filled,
        ask_filled=ask_filled,
    )
    reward = info.spread_capture + info.inventory_pnl - info.penalty
    new_state = State(state.step + 1, state.mid + move, q)
    return new_state, reward, new_state.step >= p.n_steps, info


def step(
    key: jax.Array, state: State, action: jax.Array, p: MarketParams
) -> tuple[State, jax.Array, jax.Array, Info]:
    """Advance one step with fresh randomness."""
    return apply_shock(state, action, draw_shock(key), p)
