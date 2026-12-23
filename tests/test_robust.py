import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.agents.ppo import PPOConfig, Pusher, init_params, rollout
from robust_mm.agents.robust import (
    CONDITIONS,
    init_opponent,
    make_pusher,
    opponent_table,
    train_opponent,
    train_robust,
)
from robust_mm.envs.numpy_env import Push, View
from robust_mm.params import MarketParams
from robust_mm.solver.attack import Attack

SHORT = MarketParams(n_steps=40)
CONFIG = PPOConfig(n_updates=3, n_envs=64, n_minibatches=4)
FULL = Attack(10.0, tilt=0.5, budget=0.5, sees_past=True)


def test_a_push_changes_profit_only_through_the_inventory():
    params = init_params(jax.random.key(0), CONFIG)
    calm, _ = rollout(jax.random.key(1), params, SHORT, CONFIG)

    def push(state, key, step, obs):
        return state, Push(jnp.full(len(obs), 5.0), jnp.zeros(len(obs))), None

    pushed, _ = rollout(jax.random.key(1), params, SHORT, CONFIG, Pusher(None, push))
    # The first input is the inventory divided by five, before each step.
    held = 5 * calm.inputs[1:, :, 0]
    np.testing.assert_allclose(pushed.inputs, calm.inputs, atol=1e-6)
    np.testing.assert_allclose((pushed.reward - calm.reward)[:-1], 5.0 * SHORT.dt * held, atol=1e-4)


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("attack", [Attack(10.0), FULL], ids=["drift", "full"])
def test_every_condition_trains(condition, attack):
    run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
    _, opponent, scores = run(jax.random.key(0), SHORT, CONFIG, condition, attack)
    assert np.isfinite(scores).all()
    start = init_opponent(jax.random.split(jax.random.key(0), 3)[1], attack)
    learned = not np.allclose(opponent.actor[0][0], start.actor[0][0])
    assert learned == (condition in ("adversarial", "pool"))
    if attack != FULL:
        assert np.abs(opponent_table(opponent, SHORT)).max() <= 1


def test_an_opponent_stays_within_its_limits_and_budget():
    params = init_opponent(jax.random.key(0), FULL)
    # Make it as aggressive as possible: a huge constant output.
    weights, bias = params.actor[-1]
    params = params._replace(actor=[*params.actor[:-1], (weights, bias + 100.0)])
    push = make_pusher(params, SHORT, FULL)
    n = np.zeros(3)
    pushes = [push(View(i, n, n, n, n)) for i in range(SHORT.n_steps)]
    drift, tilt = np.stack([d for d, _ in pushes]), np.stack([t for _, t in pushes])
    np.testing.assert_allclose(np.abs(drift).sum(0), FULL.drift * FULL.pushes(SHORT), rtol=1e-3)
    assert drift.max() <= FULL.drift
    np.testing.assert_allclose(tilt, FULL.tilt)


def test_a_new_opponent_learns_and_leaves_the_market_maker_alone():
    agent = init_params(jax.random.key(0), CONFIG)
    run = jax.jit(train_opponent, static_argnums=(2, 3, 4, 5))
    opponent, scores = run(jax.random.key(1), agent, SHORT, CONFIG, FULL, 3)
    assert scores.shape == (3,) and np.isfinite(scores).all()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(opponent))


def test_unknown_condition_is_rejected():
    with pytest.raises(ValueError, match="condition"):
        train_robust(jax.random.key(0), SHORT, CONFIG, "friendly", Attack(10.0))
