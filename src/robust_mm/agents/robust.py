"""Training under random and hostile conditions.

In every case something pushes the market around, up to a fixed limit, and the market maker is
not told. It can push the price, and it can tilt the orders towards one side. What differs is
who decides:

* "per_episode": one random push, held for the whole episode. This is the usual form of
  domain randomisation.
* "persistent": a new random push every `HOLD_STEPS` steps.
* "adversarial": an opponent that sees the inventory and is trained at the same time to make
  the market maker lose (Pinto et al., 2017; Spooner and Savani, 2020).
* "pool": the same, but in half of the episodes the opponent is an earlier version of itself.
  This keeps the market maker from forgetting old attacks.

A new random push at every single step is left out on purpose. It averages out within an
episode, so it is almost the same as no push at all.
"""

import jax
import jax.numpy as jnp
import numpy as np

from robust_mm.agents.ppo import (
    Batch,
    Params,
    PPOConfig,
    Pusher,
    act,
    empty_memory,
    init_params,
    log_prob,
    make_learner,
    mlp,
    network_input,
    rollout,
)
from robust_mm.envs import numpy_env
from robust_mm.envs.numpy_env import Push, View
from robust_mm.params import MarketParams
from robust_mm.solver.attack import Attack

HOLD_STEPS = 20
POOL_SIZE = 10
CONDITIONS = ("per_episode", "persistent", "adversarial", "pool")

# The opponent learns more slowly than the market maker, which keeps the contest stable.
OPPONENT = PPOConfig(learning_rate=3e-4, initial_log_std=-0.5)


def opponent_config(attack: Attack, **changes) -> PPOConfig:
    return OPPONENT._replace(
        sees_budget=attack.budget < 1,
        memory="averages" if attack.sees_past else "none",
        **changes,
    )


def init_opponent(key: jax.Array, attack: Attack) -> Params:
    return init_params(key, opponent_config(attack), n_actions=1 + (attack.tilt > 0))


def _opponent_start(n: int, attack: Attack):
    return empty_memory(n, opponent_config(attack)), jnp.ones(n)


def _opponent_act(params: Params, state, obs: jax.Array, p: MarketParams, attack: Attack):
    """The opponent's network. Its state is its memory and the share of its budget left."""
    memory, left = state
    seen = jnp.concatenate([obs, left[:, None]], -1)
    memory, inputs, mean, value = act(params, memory, seen, p, opponent_config(attack))
    return (memory, left), inputs, mean, value


def _to_push(
    raw: jax.Array, state, p: MarketParams, attack: Attack, strength: jax.Array | float = 1.0
):
    """Turn the network's numbers into a push that respects the limits and the budget."""
    memory, left = state
    share = jnp.clip(raw[..., 0], -1, 1)
    if attack.budget < 1:
        n = attack.pushes(p)
        share = jnp.clip(share, -left * n, left * n)
        left = jnp.maximum(left - jnp.abs(share) / n, 0.0)
    tilt = (
        strength * attack.tilt * jnp.clip(raw[..., 1], -1, 1)
        if attack.tilt
        else jnp.zeros(len(raw))
    )
    return (memory, left), Push(strength * attack.drift * share, tilt)


def learning_opponent(
    params: Params, n: int, p: MarketParams, attack: Attack, strength: jax.Array | float
) -> Pusher:
    """An opponent that explores, and keeps what it needs to learn. `strength` is at most 1."""

    def push(state, key, step, obs):
        state, inputs, mean, value = _opponent_act(params, state, obs, p, attack)
        raw = mean + jnp.exp(params.log_std) * jax.random.normal(key, mean.shape)
        state, push = _to_push(raw, state, p, attack, strength)
        kept = (inputs, raw, log_prob(mean, params.log_std, raw), value)
        return state, push, kept

    return Pusher(_opponent_start(n, attack), push)


def random_push(
    key: jax.Array, n: int, p: MarketParams, attack: Attack, hold: int, strength: jax.Array | float
) -> Pusher:
    """Random pushes that last for `hold` steps.

    They are spread evenly up to the limit, so on average they use half of the full strength.
    """
    shape = (-(-p.n_steps // hold), n)
    drift = jax.random.uniform(key, shape, minval=-1.0, maxval=1.0) * attack.drift
    tilt = jax.random.uniform(jax.random.fold_in(key, 1), shape, minval=-1.0, maxval=1.0)

    def push(state, key, step, obs):
        now = step // hold
        return state, Push(strength * drift[now], strength * attack.tilt * tilt[now]), None

    return Pusher(None, push)


def _side_by_side(first: Pusher, second: Pusher, n_first: int) -> Pusher:
    """Let `first` push the first episodes of a batch and `second` the rest."""

    def push(state, key, step, obs):
        one, push_one, kept = first.push(state[0], key, step, obs[:n_first])
        other_key = jax.random.fold_in(key, 1)
        two, push_two, _ = second.push(state[1], other_key, step, obs[n_first:])
        both = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), push_one, push_two)
        return (one, two), both, kept

    return Pusher((first.start, second.start), push)


def train_robust(
    key: jax.Array, p: MarketParams, config: PPOConfig, condition: str, attack: Attack
) -> tuple[Params, Params, jax.Array]:
    """Train a market maker under one condition.

    Returns the market maker, the opponent (untrained under random conditions) and the mean
    score of each update. The strength of the pushes grows from zero over the first half of
    training, in the same way for every condition. When compiling this with `jax.jit`, mark
    everything but `key` as static.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    hostile = condition in ("adversarial", "pool")
    n_live = config.n_envs // 2 if condition == "pool" else config.n_envs
    start, improve = make_learner(p.n_steps, config)
    opponent_start, opponent_improve = make_learner(
        p.n_steps, opponent_config(attack, n_updates=config.n_updates, n_envs=n_live)
    )
    save_every = -(-config.n_updates // POOL_SIZE)

    def update(carry, x):
        learner, opponent, pool = carry
        key, i = x
        strength = jnp.minimum(1.0, 2 * (i / config.n_updates))
        rollout_key, push_key, *epoch_keys = jax.random.split(key, 2 + 2 * config.n_epochs)
        ours, theirs = epoch_keys[: config.n_epochs], epoch_keys[config.n_epochs :]
        if hostile:
            pusher = learning_opponent(opponent.params, n_live, p, attack, strength)
        else:
            hold = p.n_steps if condition == "per_episode" else HOLD_STEPS
            pusher = random_push(push_key, config.n_envs, p, attack, hold, strength)
        if condition == "pool":
            slot, is_new = i // save_every, i % save_every == 0
            pool = jax.tree.map(
                lambda saved, now: saved.at[slot].set(jnp.where(is_new, now, saved[slot])),
                pool,
                opponent.params,
            )
            chosen = jax.random.randint(push_key, (), 0, slot + 1)
            past = jax.tree.map(lambda saved: saved[chosen], pool)
            old = learning_opponent(past, config.n_envs - n_live, p, attack, strength)
            pusher = _side_by_side(pusher, old, n_live)

        batch, kept = rollout(rollout_key, learner.params, p, config, pusher)
        if hostile:
            # The contest is zero-sum: what the market maker earns, the opponent loses.
            opponent = opponent_improve(opponent, Batch(*kept, -batch.reward[:, :n_live]), theirs)
        return (improve(learner, batch, ours), opponent, pool), batch.reward.sum(0).mean()

    our_key, their_key, train_key = jax.random.split(key, 3)
    learner = start(init_params(our_key, config))
    opponent = opponent_start(init_opponent(their_key, attack))
    pool = None
    if condition == "pool":
        pool = jax.tree.map(lambda x: jnp.stack([x] * POOL_SIZE), opponent.params)
    xs = (jax.random.split(train_key, config.n_updates), jnp.arange(config.n_updates))
    (learner, opponent, _), scores = jax.lax.scan(update, (learner, opponent, pool), xs)
    return learner.params, opponent.params, scores


def train_opponent(
    key: jax.Array,
    agent: Params,
    p: MarketParams,
    config: PPOConfig,
    attack: Attack,
    n_updates: int = 150,
    learning_rate: float = 1e-3,
) -> tuple[Params, jax.Array]:
    """Train a new opponent from scratch against a finished market maker, which stays as it is.

    `config` is the market maker's. Mark everything but `key` and `agent` as static.
    """
    # A standard deviation of zero turns the market maker's exploration off.
    agent = agent._replace(log_std=jnp.full_like(agent.log_std, -jnp.inf))
    start, improve = make_learner(
        p.n_steps,
        opponent_config(attack, n_updates=n_updates, n_envs=config.n_envs)._replace(
            learning_rate=learning_rate
        ),
    )

    def update(learner, key):
        rollout_key, *epoch_keys = jax.random.split(key, 1 + OPPONENT.n_epochs)
        pusher = learning_opponent(learner.params, config.n_envs, p, attack, 1.0)
        batch, kept = rollout(rollout_key, agent, p, config, pusher)
        return improve(learner, Batch(*kept, -batch.reward), epoch_keys), batch.reward.sum(0).mean()

    init_key, train_key = jax.random.split(key)
    learner = start(init_opponent(init_key, attack))
    learner, scores = jax.lax.scan(update, learner, jax.random.split(train_key, n_updates))
    return learner.params, scores


def make_pusher(params: Params, p: MarketParams, attack: Attack) -> numpy_env.Pusher:
    """The trained opponent in the simulator, without exploration noise."""

    @jax.jit
    def respond(state, step, inventory, last_move, last_trade):
        n = len(inventory)
        obs = jnp.stack(
            [
                inventory / p.q_max,
                jnp.full(n, 1 - step / p.n_steps),
                jnp.zeros(n),
                last_move / (p.sigma * jnp.sqrt(p.dt)),
                last_trade,
            ],
            -1,
        )
        state, _, mean, _ = _opponent_act(params, state, obs, p, attack)
        return _to_push(mean, state, p, attack)

    state = None

    def push(view: View) -> Push:
        nonlocal state
        if view.step == 0:
            state = _opponent_start(len(view.inventory), attack)
        state, chosen = respond(state, view.step, view.inventory, view.last_move, view.last_trade)
        return Push(*(np.asarray(x, dtype=float) for x in chosen))

    return push


def opponent_table(params: Params, p: MarketParams) -> jax.Array:
    """The push of an opponent without budget or memory, as a share of its limit.

    The table is (step, inventory).
    """
    step, q = jnp.meshgrid(jnp.arange(p.n_steps), jnp.arange(-p.q_max, p.q_max + 1), indexing="ij")
    obs = jnp.stack([q / p.q_max, 1 - step / p.n_steps, *[jnp.zeros(q.shape)] * 3], -1)
    return jnp.clip(mlp(params.actor, network_input(obs, p, OPPONENT))[..., 0], -1, 1)
