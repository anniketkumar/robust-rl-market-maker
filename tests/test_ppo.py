import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.agents.ppo import (
    MAX_DISTANCE,
    PPOConfig,
    advantages,
    init_params,
    log_prob,
    make_policy,
    quote_table,
    to_quotes,
    train,
)
from robust_mm.params import MarketParams
from robust_mm.solver.evaluate import expected_score

P = MarketParams()


def test_advantages_with_lambda_one_are_returns_minus_values():
    reward = jnp.array([[1.0], [2.0], [3.0]])
    value = jnp.array([[0.5], [1.0], [-1.0]])
    np.testing.assert_allclose(advantages(reward, value, 1.0)[:, 0], [5.5, 4.0, 4.0])


def test_advantages_with_lambda_zero_look_one_step_ahead():
    reward = jnp.array([[1.0], [2.0]])
    value = jnp.array([[0.5], [1.0]])
    np.testing.assert_allclose(advantages(reward, value, 0.0)[:, 0], [1.5, 1.0])


def test_log_prob_matches_jax():
    mean, log_std, action = jnp.array([0.1, -0.2]), jnp.array([-1.0, 0.5]), jnp.array([0.3, 0.4])
    expected = jax.scipy.stats.norm.logpdf(action, mean, jnp.exp(log_std)).sum()
    assert log_prob(mean, log_std, action) == pytest.approx(float(expected), rel=1e-5)


def test_quotes_stay_in_range_and_skew_moves_them_apart():
    raw = jnp.array([[0.0, 0.0], [0.0, 0.5], [9.0, 0.0], [-9.0, 0.0]])
    np.testing.assert_allclose(to_quotes(raw), [[1.5, 1.5], [2, 1], [3, 3], [0, 0]])


def test_untrained_agent_quotes_the_middle_of_the_range():
    config = PPOConfig()
    policy = make_policy(init_params(jax.random.key(0), config), P, config)
    bid, ask = quote_table(policy, P)
    assert bid.shape == ask.shape == (P.n_steps, 2 * P.q_max + 1)
    near_zero = slice(P.q_max - 5, P.q_max + 6)
    np.testing.assert_allclose(bid[:, near_zero], MAX_DISTANCE / 2, atol=0.05)


def test_a_short_run_already_beats_quotes_that_ignore_inventory():
    config = PPOConfig(n_updates=40, n_envs=256)
    params, _ = jax.jit(train, static_argnums=(1, 2))(jax.random.key(0), P, config)
    # Symmetric quotes score 54.5 and the optimum is 59.1.
    assert expected_score(*quote_table(make_policy(params, P, config), P), P) > 56
