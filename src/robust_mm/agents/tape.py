"""Train the PPO market maker on real days instead of in the simulator."""

import jax
import jax.numpy as jnp

from robust_mm.agents.ppo import (
    Batch,
    Params,
    PPOConfig,
    act,
    empty_memory,
    init_params,
    log_prob,
    make_learner,
    to_quotes,
)
from robust_mm.envs import jax_env
from robust_mm.params import MarketParams
from robust_mm.replay.simulate import match
from robust_mm.replay.tape import Tape


def replay_rollout(
    key: jax.Array,
    params: Params,
    tape: Tape,
    starts: jax.Array,
    p: MarketParams,
    unit_bp: float,
    config: PPOConfig,
) -> Batch:
    """Play one episode from each start. The same rules as `robust_mm.replay.simulate.replay`."""
    n = len(starts)
    unit = (tape.bid[starts] + tape.ask[starts]) / 2 * unit_bp * 1e-4

    def body(carry, key):
        i, q, last_move, last_trade, memory = carry
        row = starts + i
        state = jax_env.State(
            jnp.full(n, i), jnp.zeros(n), q, tape.signal[row], last_move, last_trade
        )
        obs = jax.vmap(jax_env.observe, (0, None))(state, p)
        memory, inputs, mean, value = act(params, memory, obs, p, config)
        raw = mean + jnp.exp(params.log_std) * jax.random.normal(key, mean.shape)
        distances = to_quotes(raw)
        fills = match(jnp, tape, row, distances[:, 0], distances[:, 1], q, unit, p.q_max)

        # Whole ticks first and division last, because 32-bit floats would lose the small moves.
        twice_mid, twice_next = (tape.bid[r] + tape.ask[r] for r in (row, row + 1))
        capture = fills.bid_filled * (twice_mid / 2 - fills.bid_price)
        capture += fills.ask_filled * (fills.ask_price - twice_mid / 2)
        trade = fills.ask_filled.astype(int) - fills.bid_filled.astype(int)
        q = q - trade
        move = (twice_next - twice_mid) / 2 / unit
        reward = capture / unit + q * move - p.phi * q**2 * p.dt
        batch = Batch(inputs, raw, log_prob(mean, params.log_std, raw), value, reward)
        return (i + 1, q, move, trade, memory), batch

    zeros = jnp.zeros(n, int)
    start = (0, zeros, jnp.zeros(n), zeros, empty_memory(n, config))
    return jax.lax.scan(body, start, jax.random.split(key, p.n_steps))[1]


def train_on_tape(
    key: jax.Array, tape: Tape, p: MarketParams, unit_bp: float, config: PPOConfig
) -> tuple[Params, jax.Array]:
    """The same training as `ppo.train`, with episodes that start at random moments of the tape.

    When compiling this with `jax.jit`, mark `p`, `unit_bp` and `config` as static.
    """
    start, improve = make_learner(p.n_steps, config)

    def update(learner, key):
        start_key, rollout_key, *epoch_keys = jax.random.split(key, config.n_epochs + 2)
        chosen = jax.random.randint(start_key, (config.n_envs,), 0, len(tape.starts))
        batch = replay_rollout(
            rollout_key, learner.params, tape, tape.starts[chosen], p, unit_bp, config
        )
        return improve(learner, batch, epoch_keys), batch.reward.sum(0).mean()

    init_key, train_key = jax.random.split(key)
    learner = start(init_params(init_key, config))
    learner, scores = jax.lax.scan(update, learner, jax.random.split(train_key, config.n_updates))
    return learner.params, scores
