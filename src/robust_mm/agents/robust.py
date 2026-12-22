"""Training under random and hostile conditions.

In every case something pushes the price with an extra drift, up to a fixed limit, and the
market maker is not told. What differs is who decides:

* "per_episode": one random drift, held for the whole episode. This is the usual form of
  domain randomisation.
* "persistent": a new random drift every `HOLD_STEPS` steps.
* "adversarial": an opponent that sees the inventory and is trained at the same time to make
  the market maker lose (Pinto et al., 2017; Spooner and Savani, 2020).

A new random drift at every single step is left out on purpose. It averages out within an
episode, so it is almost the same as no drift at all.
"""

import jax
import jax.numpy as jnp

from robust_mm.agents.ppo import (
    Batch,
    Params,
    PPOConfig,
    init_params,
    log_prob,
    make_learner,
    mlp,
    network_input,
    rollout,
)
from robust_mm.params import MarketParams

HOLD_STEPS = 20
CONDITIONS = ("per_episode", "persistent", "adversarial")

# The opponent learns more slowly than the market maker, which keeps the contest stable.
OPPONENT = PPOConfig(learning_rate=3e-4, initial_log_std=-0.5)


def train_robust(
    key: jax.Array, p: MarketParams, config: PPOConfig, condition: str, limit: float
) -> tuple[Params, Params, jax.Array]:
    """Train a market maker under one condition.

    Returns the market maker, the opponent (untrained unless the condition is adversarial)
    and the mean score of each update. The limit grows from zero over the first half of
    training, in the same way for every condition. When compiling this with `jax.jit`, mark
    everything but `key` as static.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    opponent_config = OPPONENT._replace(n_updates=config.n_updates, n_envs=config.n_envs)
    start, improve = make_learner(p.n_steps, config)
    opponent_start, opponent_improve = make_learner(p.n_steps, opponent_config)

    def random_push(key, limit):
        blocks = 1 if condition == "per_episode" else -(-p.n_steps // HOLD_STEPS)
        hold = p.n_steps if condition == "per_episode" else HOLD_STEPS
        drifts = jax.random.uniform(key, (blocks, config.n_envs), minval=-limit, maxval=limit)
        return lambda key, step, obs: (drifts[step // hold], None)

    def opponent_push(params, limit):
        def push(key, step, obs):
            inputs = network_input(obs, p, opponent_config)
            mean = mlp(params.actor, inputs)
            raw = mean + jnp.exp(params.log_std) * jax.random.normal(key, mean.shape)
            value = mlp(params.critic, inputs)[..., 0]
            return limit * jnp.clip(raw[..., 0], -1, 1), (
                inputs,
                raw,
                log_prob(mean, params.log_std, raw),
                value,
            )

        return push

    def update(carry, x):
        learner, opponent = carry
        key, progress = x
        now = limit * jnp.minimum(1.0, 2 * progress)
        rollout_key, push_key, *epoch_keys = jax.random.split(key, 2 + 2 * config.n_epochs)
        ours, theirs = epoch_keys[: config.n_epochs], epoch_keys[config.n_epochs :]
        if condition == "adversarial":
            push = opponent_push(opponent.params, now)
        else:
            push = random_push(push_key, now)
        batch, kept = rollout(rollout_key, learner.params, p, config, push)
        if condition == "adversarial":
            # The contest is zero-sum: what the market maker earns, the opponent loses.
            opponent = opponent_improve(opponent, Batch(*kept, -batch.reward), theirs)
        return (improve(learner, batch, ours), opponent), batch.reward.sum(0).mean()

    our_key, their_key, train_key = jax.random.split(key, 3)
    carry = (
        start(init_params(our_key, config)),
        opponent_start(init_params(their_key, opponent_config, n_actions=1)),
    )
    keys = jax.random.split(train_key, config.n_updates)
    progress = jnp.arange(config.n_updates) / config.n_updates
    (learner, opponent), scores = jax.lax.scan(update, carry, (keys, progress))
    return learner.params, opponent.params, scores


def opponent_table(params: Params, p: MarketParams) -> jax.Array:
    """The opponent's push for every (step, inventory), as a share of its limit."""
    step, q = jnp.meshgrid(jnp.arange(p.n_steps), jnp.arange(-p.q_max, p.q_max + 1), indexing="ij")
    obs = jnp.stack([q / p.q_max, 1 - step / p.n_steps, *[jnp.zeros(q.shape)] * 3], -1)
    return jnp.clip(mlp(params.actor, network_input(obs, p, OPPONENT))[..., 0], -1, 1)
