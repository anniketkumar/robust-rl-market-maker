"""Fast market simulator for training. The same market as `numpy_env`, one step at a time.

Every function is pure, so whole batches of episodes can be compiled with `jax.jit` and
run side by side with `jax.vmap`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from robust_mm.envs.numpy_env import Push
from robust_mm.params import MarketParams

NO_PUSH = Push()


class State(NamedTuple):
    step: jax.Array  # an integer: adding up dt in 32-bit floats would give 201 steps, not 200
    mid: jax.Array
    inventory: jax.Array
    signal: jax.Array
    last_move: jax.Array  # how far the mid-price moved in the previous step
    last_trade: jax.Array  # what customers did: 1 bought, -1 sold, 0 neither or both


class Shock(NamedTuple):
    """The randomness of one step."""

    bid: jax.Array  # uniform on [0, 1)
    ask: jax.Array
    price: jax.Array  # standard normal
    signal: jax.Array  # standard normal


class Info(NamedTuple):
    """Parts of the reward, kept for evaluation."""

    spread_capture: jax.Array
    inventory_pnl: jax.Array
    penalty: jax.Array
    bid_filled: jax.Array
    ask_filled: jax.Array


def reset(key: jax.Array, p: MarketParams) -> State:
    return State(
        step=jnp.array(0),
        mid=jnp.array(p.s0, float),
        inventory=jnp.array(0),
        signal=jax.random.normal(key),
        last_move=jnp.array(0.0),
        last_trade=jnp.array(0),
    )


def observe(state: State, p: MarketParams) -> jax.Array:
    """Inventory, time left, the signal, and what happened in the previous step."""
    return jnp.array(
        [
            state.inventory / p.q_max,
            1 - state.step / p.n_steps,
            state.signal,
            state.last_move / (p.sigma * jnp.sqrt(p.dt)),
            state.last_trade,
        ]
    )


def draw_shock(key: jax.Array) -> Shock:
    bid_key, ask_key, price_key, signal_key = jax.random.split(key, 4)
    return Shock(
        bid=jax.random.uniform(bid_key),
        ask=jax.random.uniform(ask_key),
        price=jax.random.normal(price_key),
        signal=jax.random.normal(signal_key),
    )


def fill_probability(
    distance: jax.Array,
    p: MarketParams,
    pressure: jax.Array,
    tilt: jax.Array | float = 0.0,
    move: jax.Array | float = 0.0,
) -> jax.Array:
    """See `numpy_env.fill_probability`."""
    flow = jnp.exp(p.signal_flow * pressure - p.signal_flow**2 / 2 + tilt - jnp.log(jnp.cosh(tilt)))
    flow = flow * jnp.exp(p.move_flow * move - p.move_flow**2 / 2)
    return 1 - jnp.exp(-p.A * flow * jnp.exp(-p.k * distance) * p.dt)


def apply_shock(
    state: State,
    action: jax.Array,
    shock: Shock,
    p: MarketParams,
    push: Push = NO_PUSH,
) -> tuple[State, jax.Array, jax.Array, Info]:
    """Advance one step.

    `action` holds the bid and ask distances from the mid-price. `push` is an outside force, from
    random conditions or from an opponent.
    """
    bid_distance, ask_distance = action
    q = state.inventory
    p_bid = fill_probability(bid_distance, p, -state.signal, -push.tilt, -shock.price)
    p_ask = fill_probability(ask_distance, p, state.signal, push.tilt, shock.price)
    bid_filled = (shock.bid < p_bid) & (q < p.q_max)
    ask_filled = (shock.ask < p_ask) & (q > -p.q_max)
    trade = ask_filled.astype(int) - bid_filled.astype(int)
    q = q - trade
    drift = p.signal_drift * state.signal + push.drift
    move = drift * p.dt + p.sigma * jnp.sqrt(p.dt) * shock.price
    memory = p.signal_memory
    signal = memory * state.signal + jnp.sqrt(1 - memory**2) * shock.signal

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
    new_state = State(state.step + 1, state.mid + move, q, signal, move, trade)
    return new_state, reward, new_state.step >= p.n_steps, info


def step(
    key: jax.Array,
    state: State,
    action: jax.Array,
    p: MarketParams,
    push: Push = NO_PUSH,
) -> tuple[State, jax.Array, jax.Array, Info]:
    """Advance one step with fresh randomness."""
    return apply_shock(state, action, draw_shock(key), p, push)
