import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.agents.ppo import (
    PPOConfig,
    init_params,
    make_policy,
    replay,
    rollout,
    train,
)
from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.params import MarketParams
from robust_mm.solver import filter
from robust_mm.solver.filter import signal_filter, solve_with_hidden_signal
from robust_mm.solver.optimal import solve
from robust_mm.solver.signal import solve_with_signal

HIDDEN = MarketParams(signal_drift=20.0, signal_flow=0.5)


@pytest.mark.parametrize("memory", ["none", "averages", "gru"])
def test_replaying_a_batch_gives_back_its_actions_and_values(memory):
    config = PPOConfig(n_envs=8, memory=memory)
    params = init_params(jax.random.key(0), config)
    batch, _ = rollout(jax.random.key(1), params, HIDDEN, config)
    mean, value = replay(params, batch.inputs, config)
    np.testing.assert_allclose(value, batch.value, atol=1e-5)
    z = (batch.raw_action - mean) / jnp.exp(params.log_std)
    expected = -(0.5 * z**2 + params.log_std + 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
    np.testing.assert_allclose(batch.log_prob, expected, atol=1e-3)


@pytest.mark.parametrize("memory", ["averages", "gru"])
def test_policy_forgets_between_simulations(memory):
    config = PPOConfig(memory=memory)
    policy = make_policy(init_params(jax.random.key(0), config), HIDDEN, config)
    shocks = draw_shocks(np.random.default_rng(0), HIDDEN.n_steps, 20)
    first, second = (simulate(policy, HIDDEN, shocks).score for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("memory", ["none", "averages", "gru"])
def test_agents_without_the_signal_cannot_see_it(memory):
    config = PPOConfig(memory=memory)
    params = init_params(jax.random.key(0), config)
    policy = make_policy(params, HIDDEN, config)

    def with_signal_replaced(view):
        return policy(view._replace(signal=np.full(len(view.inventory), 99.0)))

    shocks = draw_shocks(np.random.default_rng(0), HIDDEN.n_steps, 20)
    np.testing.assert_array_equal(
        simulate(policy, HIDDEN, shocks).score, simulate(with_signal_replaced, HIDDEN, shocks).score
    )


def test_filter_knows_how_uncertain_it_is():
    # From prices alone, the steady uncertainty of the continuous-time filter solves
    # r P^2 + 2 k P - 2 k = 0.
    r, k = (HIDDEN.signal_drift / HIDDEN.sigma) ** 2, HIDDEN.signal_decay
    steady = (-k + np.sqrt(k**2 + 2 * k * r)) / r
    prices_only = signal_filter(HIDDEN, trades_per_step=0.0)
    assert prices_only.variance[-1] == pytest.approx(steady, rel=0.1)
    assert signal_filter(HIDDEN).variance[-1] < prices_only.variance[-1]


@pytest.mark.parametrize("strength", [5.0, 20.0])
def test_estimate_has_the_error_the_filter_expects(monkeypatch, strength):
    p = HIDDEN._replace(signal_drift=strength)
    estimates = []

    def quote_and_record(view):
        estimates.append(view.signal)
        return (np.full(len(view.signal), 0.8),) * 2

    monkeypatch.setattr(filter, "solve_with_signal", lambda p, knowledge: quote_and_record)
    shocks = draw_shocks(np.random.default_rng(0), p.n_steps, 5_000)
    truth = simulate(filter.solve_with_hidden_signal(p), p, shocks).signal[100:-1]
    estimate = np.stack(estimates)[100:]
    error = truth - estimate
    assert (error**2).mean() == pytest.approx(signal_filter(p).variance[100:].mean(), rel=0.05)
    assert abs((estimate * error).mean()) < 0.02


def test_guessing_the_signal_helps_but_less_than_seeing_it():
    shocks = draw_shocks(np.random.default_rng(0), HIDDEN.n_steps, 5_000)
    sees = simulate(solve_with_signal(HIDDEN), HIDDEN, shocks).score.mean()
    guesses = simulate(solve_with_hidden_signal(HIDDEN), HIDDEN, shocks).score.mean()
    ignores = simulate(solve(MarketParams()).policy(), HIDDEN, shocks).score.mean()
    assert ignores + 10 < guesses < sees - 10


def test_a_recurrent_agent_trains():
    config = PPOConfig(n_updates=3, n_envs=32, n_minibatches=4, memory="gru")
    p = HIDDEN._replace(n_steps=20)
    params, scores = jax.jit(train, static_argnums=(1, 2))(jax.random.key(0), p, config)
    assert np.isfinite(scores).all()
    start = init_params(jax.random.split(jax.random.key(0))[0], config)
    assert not np.allclose(params.actor_gru[0][0], start.actor_gru[0][0])
