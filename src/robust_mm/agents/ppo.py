"""Proximal policy optimisation (Schulman et al., 2017) for the market maker.

The whole training run is one compiled function: every update plays a batch of complete
episodes side by side, then improves the policy on them. Episodes all have the same
length, so nothing is ever cut off part-way.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from robust_mm.envs import jax_env
from robust_mm.envs.numpy_env import Policy, Push, View
from robust_mm.params import MarketParams

MAX_DISTANCE = 3.0
AVERAGE_KEEP = 0.9  # the running averages look back about ten steps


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
    sees_budget: bool = False  # only for an opponent, see `robust.py`
    # How the agent uses the past, meaning earlier price moves and trades:
    #   "none"      it only sees the present
    #   "averages"  it sees a running average of each, a feature chosen by hand
    #   "gru"       it has a recurrent network that learns what to remember
    memory: str = "none"
    gru_size: int = 32

    @property
    def columns(self) -> list[int]:
        """Which observations the networks get. See `jax_env.observe`.

        An opponent has one more, number 5: the share of its budget that is left.
        """
        return (
            [0, 1]
            + [2] * self.sees_signal
            + [5] * self.sees_budget
            + [3, 4] * (self.memory != "none")
        )


class Params(NamedTuple):
    actor: list
    critic: list
    log_std: jax.Array
    actor_gru: list | None = None
    critic_gru: list | None = None


class Batch(NamedTuple):
    """Every array starts with (steps, episodes)."""

    inputs: jax.Array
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


def init_params(key: jax.Array, config: PPOConfig, n_actions: int = 2) -> Params:
    actor_key, critic_key = jax.random.split(key)
    n_inputs, recurrent = len(config.columns), config.memory == "gru"
    hidden = [n_inputs + config.gru_size * recurrent, config.hidden, config.hidden]
    params = Params(
        actor=init_mlp(actor_key, [*hidden, n_actions], last_scale=0.01),
        critic=init_mlp(critic_key, [*hidden, 1], last_scale=1.0),
        log_std=jnp.full(n_actions, config.initial_log_std),
    )
    if recurrent:
        actor_gru_key, critic_gru_key = jax.random.split(jax.random.fold_in(key, 1))
        params = params._replace(
            actor_gru=init_gru(actor_gru_key, n_inputs, config.gru_size),
            critic_gru=init_gru(critic_gru_key, n_inputs, config.gru_size),
        )
    return params


def init_gru(key: jax.Array, n_in: int, size: int) -> list:
    """Weights of a gated recurrent unit (Cho et al., 2014): two gates and a candidate."""
    return [init_mlp(k, [n_in + size, size], last_scale=1.0)[0] for k in jax.random.split(key, 3)]


def gru(layers: list, memory: jax.Array, x: jax.Array) -> jax.Array:
    """Update the memory with one new input."""

    def linear(layer, *parts):
        weights, bias = layer
        return jnp.concatenate(parts, -1) @ weights + bias

    keep = jax.nn.sigmoid(linear(layers[0], x, memory))
    reset = jax.nn.sigmoid(linear(layers[1], x, memory))
    candidate = jnp.tanh(linear(layers[2], x, reset * memory))
    return keep * memory + (1 - keep) * candidate


class Memory(NamedTuple):
    """What an agent carries from one step to the next. Unused parts stay at zero."""

    averages: jax.Array
    actor: jax.Array
    critic: jax.Array


def empty_memory(n: int, config: PPOConfig) -> Memory:
    size = config.gru_size if config.memory == "gru" else 0
    return Memory(jnp.zeros((n, 2)), jnp.zeros((n, size)), jnp.zeros((n, size)))


def act(
    params: Params, memory: Memory, obs: jax.Array, p: MarketParams, config: PPOConfig
) -> tuple[Memory, jax.Array, jax.Array, jax.Array]:
    """One step for a batch of episodes. Returns new memory, network inputs, action, value."""
    inputs = network_input(obs, p, config)
    if config.memory == "averages":
        averages = AVERAGE_KEEP * memory.averages + (1 - AVERAGE_KEEP) * inputs[..., -2:]
        memory = memory._replace(averages=averages)
        # Scaled so that the average of independent price moves has variance one.
        scale = jnp.sqrt((1 + AVERAGE_KEEP) / (1 - AVERAGE_KEEP))
        inputs = jnp.concatenate([inputs[..., :-2], scale * averages], -1)
    actor_input = critic_input = inputs
    if config.memory == "gru":
        memory = memory._replace(
            actor=gru(params.actor_gru, memory.actor, inputs),
            critic=gru(params.critic_gru, memory.critic, inputs),
        )
        actor_input = jnp.concatenate([inputs, memory.actor], -1)
        critic_input = jnp.concatenate([inputs, memory.critic], -1)
    return memory, inputs, mlp(params.actor, actor_input), mlp(params.critic, critic_input)[..., 0]


def replay(params: Params, inputs: jax.Array, config: PPOConfig) -> tuple[jax.Array, jax.Array]:
    """Actions and values for stored inputs. A recurrent agent needs (steps, episodes, inputs)."""
    actor_input = critic_input = inputs
    if config.memory == "gru":

        def body(memory, x):
            memory = (
                gru(params.actor_gru, memory[0], x),
                gru(params.critic_gru, memory[1], x),
            )
            return memory, memory

        zero = jnp.zeros((inputs.shape[1], config.gru_size))
        _, (actor_memory, critic_memory) = jax.lax.scan(body, (zero, zero), inputs)
        actor_input = jnp.concatenate([inputs, actor_memory], -1)
        critic_input = jnp.concatenate([inputs, critic_memory], -1)
    return mlp(params.actor, actor_input), mlp(params.critic, critic_input)[..., 0]


def network_input(obs: jax.Array, p: MarketParams, config: PPOConfig) -> jax.Array:
    """Put the features on a similar scale, and hide what this agent may not see.

    Inventory is usually a few units, far less than `q_max`.
    """
    n = obs.shape[-1]
    scale = jnp.array([p.q_max / 5.0, 2.0, 1.0, 1.0, 1.0, 2.0])[:n]
    scaled = obs * scale - jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])[:n]
    return scaled[..., jnp.array(config.columns)]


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


class Pusher(NamedTuple):
    """What pushes the market around during training.

    `push` maps (state, key, step, observations) to (new state, push, record). The state starts
    as `start`. The record is anything it wants to keep, such as what an opponent learns from.
    """

    start: Any
    push: Callable[[Any, jax.Array, jax.Array, jax.Array], tuple[Any, Push, Any]]


def _no_push(state, key, step, obs):
    return state, Push(jnp.zeros(len(obs)), jnp.zeros(len(obs))), None


NOBODY = Pusher(None, _no_push)


def rollout(
    key: jax.Array, params: Params, p: MarketParams, config: PPOConfig, pusher: Pusher = NOBODY
) -> tuple[Batch, Any]:
    """Play `config.n_envs` complete episodes. Returns the batch and what `pusher` kept."""

    def body(carry, key):
        state, memory, pusher_state = carry
        act_key, env_key = jax.random.split(key)
        obs = jax.vmap(jax_env.observe, (0, None))(state, p)
        memory, inputs, mean, value = act(params, memory, obs, p, config)
        raw = mean + jnp.exp(params.log_std) * jax.random.normal(act_key, mean.shape)
        pusher_state, push, kept = pusher.push(
            pusher_state, jax.random.fold_in(key, 1), state.step[0], obs
        )
        state, reward, _, _ = jax.vmap(jax_env.step, (0, 0, 0, None, 0))(
            jax.random.split(env_key, config.n_envs), state, to_quotes(raw), p, push
        )
        batch = Batch(inputs, raw, log_prob(mean, params.log_std, raw), value, reward)
        return (state, memory, pusher_state), (batch, kept)

    reset_key, steps_key = jax.random.split(key)
    start = jax.vmap(jax_env.reset, (0, None))(jax.random.split(reset_key, config.n_envs), p)
    carry = (start, empty_memory(config.n_envs, config), pusher.start)
    return jax.lax.scan(body, carry, jax.random.split(steps_key, p.n_steps))[1]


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
    mean, value = replay(params, batch.inputs, config)
    new_log_prob = log_prob(mean, params.log_std, batch.raw_action)
    ratio = jnp.exp(new_log_prob - batch.log_prob)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    clipped = jnp.clip(ratio, 1 - config.clip, 1 + config.clip)
    policy_loss = -jnp.minimum(ratio * adv, clipped * adv).mean()
    value_loss = 0.5 * ((value - target) ** 2).mean()
    return policy_loss + config.value_coef * value_loss


class Learner(NamedTuple):
    params: Params
    opt_state: Any
    return_var: jax.Array  # running estimate of the spread of returns
    count: jax.Array | int


def make_learner(
    n_steps: int, config: PPOConfig
) -> tuple[Callable[[Params], Learner], Callable[[Learner, Batch, list], Learner]]:
    """Build the two halves of PPO: starting a learner, and improving it on a batch."""
    n_gradient_steps = config.n_updates * config.n_epochs * config.n_minibatches
    optimiser = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(optax.linear_schedule(config.learning_rate, 0.0, n_gradient_steps), eps=1e-5),
    )
    # A recurrent network learns from whole episodes, because its memory builds up along them.
    # Other networks can learn from single steps in any order.
    recurrent = config.memory == "gru"
    n_samples = config.n_envs if recurrent else n_steps * config.n_envs
    if n_samples % config.n_minibatches:
        raise ValueError(f"n_minibatches must divide {n_samples}")

    def start(params: Params) -> Learner:
        return Learner(params, optimiser.init(params), jnp.array(0.0), 0)

    def gradient_step(carry, data):
        params, opt_state = carry
        grads = jax.grad(loss_fn)(params, *data, config)
        updates, opt_state = optimiser.update(grads, opt_state)
        return (optax.apply_updates(params, updates), opt_state), None

    def improve(learner: Learner, batch: Batch, epoch_keys: list) -> Learner:
        params, opt_state, return_var, count = learner

        # Scale rewards by a running estimate of the spread of returns, so that the critic
        # learns numbers of order one whatever the market's units are.
        returns = jnp.cumsum(batch.reward[::-1], axis=0)[::-1]
        count = count + 1
        return_var = return_var + (returns.var() - return_var) / count
        reward = batch.reward / jnp.sqrt(return_var + 1e-8)
        adv = advantages(reward, batch.value, config.gae_lambda)
        data = (batch, adv, adv + batch.value)
        if not recurrent:
            data = jax.tree.map(lambda x: x.reshape(n_samples, *x.shape[2:]), data)

        def epoch(carry, key):
            order = jax.random.permutation(key, n_samples).reshape(config.n_minibatches, -1)
            if recurrent:
                parts = jax.tree.map(lambda x: jnp.moveaxis(x[:, order], 1, 0), data)
            else:
                parts = jax.tree.map(lambda x: x[order], data)
            return jax.lax.scan(gradient_step, carry, parts)

        (params, opt_state), _ = jax.lax.scan(epoch, (params, opt_state), jnp.stack(epoch_keys))
        return Learner(params, opt_state, return_var, count)

    return start, improve


def train(key: jax.Array, p: MarketParams, config: PPOConfig) -> tuple[Params, jax.Array]:
    """Train from scratch. Returns the final parameters and the mean score of each update.

    When compiling this with `jax.jit`, mark `p` and `config` as static arguments.
    """
    start, improve = make_learner(p.n_steps, config)

    def update(learner, key):
        rollout_key, *epoch_keys = jax.random.split(key, config.n_epochs + 1)
        batch, _ = rollout(rollout_key, learner.params, p, config)
        return improve(learner, batch, epoch_keys), batch.reward.sum(0).mean()

    init_key, train_key = jax.random.split(key)
    learner = start(init_params(init_key, config))
    learner, scores = jax.lax.scan(update, learner, jax.random.split(train_key, config.n_updates))
    return learner.params, scores


def make_policy(params: Params, p: MarketParams, config: PPOConfig) -> Policy:
    """The trained agent as a simulator policy, without exploration noise."""

    @jax.jit
    def quotes(memory, view):
        def observe(q, signal, last_move, last_trade):
            state = jax_env.State(
                step=view.step,
                mid=jnp.array(p.s0),
                inventory=q,
                signal=signal,
                last_move=last_move,
                last_trade=last_trade,
            )
            return jax_env.observe(state, p)

        obs = jax.vmap(observe)(view.inventory, view.signal, view.last_move, view.last_trade)
        memory, _, action, _ = act(params, memory, obs, p, config)
        return memory, to_quotes(action)

    memory = None

    def policy(view: View) -> tuple[np.ndarray, np.ndarray]:
        nonlocal memory
        if view.step == 0:
            memory = empty_memory(len(view.inventory), config)
        memory, both = quotes(memory, view)
        both = np.asarray(both, dtype=float)
        return both[:, 0], both[:, 1]

    return policy


def quote_table(policy: Policy, p: MarketParams) -> tuple[np.ndarray, np.ndarray]:
    """Quotes of a policy without signal or memory, for every step and inventory."""
    q = np.arange(-p.q_max, p.q_max + 1)
    nothing = np.zeros(len(q))
    rows = [policy(View(step, q, nothing, nothing, nothing)) for step in range(p.n_steps)]
    return np.stack([bid for bid, _ in rows]), np.stack([ask for _, ask in rows])
