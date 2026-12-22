import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.agents.ppo import PPOConfig, init_params, no_push, rollout
from robust_mm.agents.robust import CONDITIONS, OPPONENT, opponent_table, train_robust
from robust_mm.params import MarketParams

SHORT = MarketParams(n_steps=40)
CONFIG = PPOConfig(n_updates=3, n_envs=32, n_minibatches=4)


def test_a_push_changes_profit_only_through_the_inventory():
    params = init_params(jax.random.key(0), CONFIG)
    calm, _ = rollout(jax.random.key(1), params, SHORT, CONFIG, no_push)

    def push(key, step, obs):
        return jnp.full(len(obs), 5.0), None

    pushed, _ = rollout(jax.random.key(1), params, SHORT, CONFIG, push)
    # The first input is the inventory divided by five, before each step.
    held = 5 * calm.inputs[1:, :, 0]
    np.testing.assert_allclose(pushed.inputs, calm.inputs, atol=1e-6)
    np.testing.assert_allclose((pushed.reward - calm.reward)[:-1], 5.0 * SHORT.dt * held, atol=1e-4)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_every_condition_trains(condition):
    run = jax.jit(train_robust, static_argnums=(1, 2, 3, 4))
    params, opponent, scores = run(jax.random.key(0), SHORT, CONFIG, condition, 10.0)
    assert np.isfinite(scores).all()
    start = init_params(jax.random.split(jax.random.key(0), 3)[1], OPPONENT, n_actions=1)
    learned = not np.allclose(opponent.actor[0][0], start.actor[0][0])
    assert learned == (condition == "adversarial")
    assert np.abs(opponent_table(opponent, SHORT)).max() <= 1


def test_unknown_condition_is_rejected():
    with pytest.raises(ValueError, match="condition"):
        train_robust(jax.random.key(0), SHORT, CONFIG, "friendly", 10.0)
