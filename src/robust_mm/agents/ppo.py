"""Proximal policy optimisation (Schulman et al., 2017) for the market maker.

The whole training run is one compiled function: every update plays a batch of complete
episodes side by side, then improves the policy on them. Episodes all have the same
length, so nothing is ever cut off part-way.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from robust_mm.envs import jax_env
from robust_mm.envs.numpy_env import Policy
from robust_mm.params import MarketParams

MAX_DISTANCE = 3.0


class PPOConfig(NamedTuple):
    n_updates: int = 250
    n_envs: int = 512
    n_epochs: int = 4
    n_minibatches: int = 32
    learning_rate: float = 1e-3
    gae_lambda: float = 0.8
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    initial_log_std: float = -1.0
    sees_signal: bool = False

    @property
    def obs_size(self) -> int:
        return 3 if self.sees_signal else 2


class Params(NamedTuple):
    actor: list
    critic: list
    log_std: jax.Array


class Batch(NamedTuple):
    """Every array starts with (steps, episodes)."""

    obs: jax.Array
    raw_action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array


def init_mlp(key: jax.Array, sizes: list[int], last_scale: float) -> list:
    """Orthogonal weights. A small last layer makes the first policy nearly constant."""
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        key, layer_key = jax.random.split(key)
        scale = last_scale if i == len(sizes) - 2 else np.sqrt(2)
        weights = jax.nn.initializers.orthogonal(scale)(layer_key, (n_in, n_out))
        layers.append((weights, jnp.zeros(n_out)))
    return layers


def mlp(layers: list, x: jax.Array) -> jax.Array:
    for weights, bias in layers[:-1]:
        x = jnp.tanh(x @ weights + bias)
    weights, bias = layers[-1]
    return x @ weights + bias


def init_params(key: jax.Array, config: PPOConfig) -> Params:
    actor_key, critic_key = jax.random.split(key)
    hidden = [config.obs_size, config.hidden, config.hidden]
    return Params(
        actor=init_mlp(actor_key, [*hidden, 2], last_scale=0.01),
        critic=init_mlp(critic_key, [*hidden, 1], last_scale=1.0),
        log_std=jnp.full(2, config.initial_log_std),
    )


def network_input(obs: jax.Array, p: MarketParams, config: PPOConfig) -> jax.Array:
    """Put the features on a similar scale, and hide the signal from agents without it.

    Inventory is usually a few units, far less than `q_max`.
    """
    scaled = obs * jnp.array([p.q_max / 5.0, 2.0, 1.0]) - jnp.array([0.0, 1.0, 0.0])
    return scaled[..., : config.obs_size]


def to_quotes(raw_action: jax.Array) -> jax.Array:
    """Turn the network's two numbers into a bid and an ask distance.

    The first sets the half-spread and the second shifts both quotes, which separates the
    two decisions a market maker makes.
    """
    half_spread = MAX_DISTANCE / 2 + raw_action[..., 0]
    skew = raw_action[..., 1]
    return jnp.clip(jnp.stack([half_spread + skew, half_spread - skew], -1), 0, MAX_DISTANCE)


def log_prob(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
    z = (action - mean) / jnp.exp(log_std)
    return -(0.5 * z**2 + log_std + 0.5 * jnp.log(2 * jnp.pi)).sum(-1)


def rollout(key: jax.Array, params: Params, p: MarketParams, config: PPOConfig) -> Batch:
    """Play `config.n_envs` complete episodes with the current policy."""

    def body(state, key):
        act_key, env_key = jax.random.split(key)
        obs = network_input(jax.vmap(jax_env.observe, (0, None))(state, p), p, config)
        mean = mlp(params.actor, obs)
        raw = mean + jnp.exp(params.log_std) * jax.random.normal(act_key, mean.shape)
        state, reward, _, _ = jax.vmap(jax_env.step, (0, 0, 0, None))(
            jax.random.split(env_key, config.n_envs), state, to_quotes(raw), p
        )
        value = mlp(params.critic, obs)[..., 0]
        return state, Batch(obs, raw, log_prob(mean, params.log_std, raw), value, reward)

    reset_key, steps_key = jax.random.split(key)
    start = jax.vmap(jax_env.reset, (0, None))(jax.random.split(reset_key, config.n_envs), p)
    return jax.lax.scan(body, start, jax.random.split(steps_key, p.n_steps))[1]


def advantages(reward: jax.Array, value: jax.Array, gae_lambda: float) -> jax.Array:
    """Generalised advantage estimates without discounting. Nothing follows the last step."""

    def body(carry, step):
        next_advantage, next_value = carry
        reward, value = step
        advantage = reward + next_value - value + gae_lambda * next_advantage
        return (advantage, value), advantage

    zero = jnp.zeros_like(value[0])
    return jax.lax.scan(body, (zero, zero), (reward, value), reverse=True)[1]


def loss_fn(params: Params, batch: Batch, adv: jax.Array, target: jax.Array, config: PPOConfig):
    new_log_prob = log_prob(mlp(params.actor, batch.obs), params.log_std, batch.raw_action)
    ratio = jnp.exp(new_log_prob - batch.log_prob)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    clipped = jnp.clip(ratio, 1 - config.clip, 1 + config.clip)
    policy_loss = -jnp.minimum(ratio * adv, clipped * adv).mean()
    value_loss = 0.5 * ((mlp(params.critic, batch.obs)[..., 0] - target) ** 2).mean()
    return policy_loss + config.value_coef * value_loss


def train(key: jax.Array, p: MarketParams, config: PPOConfig) -> tuple[Params, jax.Array]:
    """Train from scratch. Returns the final parameters and the mean score of each update.

    When compiling this with `jax.jit`, mark `p` and `config` as static arguments.
    """
    n_gradient_steps = config.n_updates * config.n_epochs * config.n_minibatches
    optimiser = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(optax.linear_schedule(config.learning_rate, 0.0, n_gradient_steps), eps=1e-5),
    )
    n_samples = p.n_steps * config.n_envs
    if n_samples % config.n_minibatches:
        raise ValueError("n_minibatches must divide steps times environments")

    def gradient_step(carry, data):
        params, opt_state = carry
        grads = jax.grad(loss_fn)(params, *data, config)
        updates, opt_state = optimiser.update(grads, opt_state)
        return (optax.apply_updates(params, updates), opt_state), None

    def update(carry, key):
        params, opt_state, return_var, count = carry
        rollout_key, *epoch_keys = jax.random.split(key, config.n_epochs + 1)
        batch = rollout(rollout_key, params, p, config)
        score = batch.reward.sum(0).mean()

        # Scale rewards by a running estimate of the spread of returns, so that the critic
        # learns numbers of order one whatever the market's units are.
        returns = jnp.cumsum(batch.reward[::-1], axis=0)[::-1]
        count = count + 1
        return_var = return_var + (returns.var() - return_var) / count
        reward = batch.reward / jnp.sqrt(return_var + 1e-8)
        adv = advantages(reward, batch.value, config.gae_lambda)
        flat = jax.tree.map(
            lambda x: x.reshape(n_samples, *x.shape[2:]), (batch, adv, adv + batch.value)
        )

        def epoch(carry, key):
            order = jax.random.permutation(key, n_samples).reshape(config.n_minibatches, -1)
            return jax.lax.scan(gradient_step, carry, jax.tree.map(lambda x: x[order], flat))

        (params, opt_state), _ = jax.lax.scan(epoch, (params, opt_state), jnp.stack(epoch_keys))
        return (params, opt_state, return_var, count), score

    init_key, train_key = jax.random.split(key)
    params = init_params(init_key, config)
    carry = (params, optimiser.init(params), jnp.array(0.0), 0)
    carry, scores = jax.lax.scan(update, carry, jax.random.split(train_key, config.n_updates))
    return carry[0], scores


def make_policy(params: Params, p: MarketParams, config: PPOConfig) -> Policy:
    """The trained agent as a simulator policy, without exploration noise."""

    @jax.jit
    def quotes(step, q, signal):
        state = jax_env.State(step, jnp.array(p.s0), q, signal)
        observe = jax.vmap(jax_env.observe, (jax_env.State(None, None, 0, 0), None))
        return to_quotes(mlp(params.actor, network_input(observe(state, p), p, config)))

    def policy(step: int, q: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        both = np.asarray(quotes(step, q, signal), dtype=float)
        return both[:, 0], both[:, 1]

    return policy


def quote_table(policy: Policy, p: MarketParams) -> tuple[np.ndarray, np.ndarray]:
    """Quotes of a policy that ignores the signal, for every step and inventory."""
    q = np.arange(-p.q_max, p.q_max + 1)
    rows = [policy(step, q, np.zeros(len(q))) for step in range(p.n_steps)]
    return np.stack([bid for bid, _ in rows]), np.stack([ask for _, ask in rows])
