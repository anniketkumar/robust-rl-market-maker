import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.envs import jax_env, numpy_env
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import solve


@pytest.fixture(scope="module")
def solution():
    return solve(MarketParams())


def quote_table(solution):
    return jnp.stack([solution.bid_distance, solution.ask_distance], axis=-1)


def test_same_shocks_give_the_same_episodes(solution):
    p = MarketParams()
    shocks = numpy_env.draw_shocks(np.random.default_rng(0), p.n_steps, 200)
    expected = numpy_env.simulate(solution.policy(), p, shocks)

    # Double precision, so that a random draw close to a fill probability lands on the
    # same side of it in both simulators.
    with jax.enable_x64(True):
        table = quote_table(solution)

        def run(shocks):
            def body(state, shock):
                action = table[state.step, state.inventory + p.q_max]
                state, reward, done, info = jax_env.apply_shock(state, action, shock, p)
                return state, (state, reward, done, info)

            return jax.lax.scan(body, jax_env.reset(p), shocks)[1]

        batch = jax_env.Shock(*(jnp.asarray(s.T) for s in (shocks.bid, shocks.ask, shocks.price)))
        states, reward, done, info = jax.jit(jax.vmap(run))(batch)

    np.testing.assert_array_equal(states.inventory.T, expected.inventory[1:])
    np.testing.assert_allclose(states.mid.T, expected.mid[1:], rtol=1e-12)
    np.testing.assert_allclose(info.spread_capture.T, expected.spread_capture, atol=1e-12)
    np.testing.assert_allclose(info.inventory_pnl.T, expected.inventory_pnl, atol=1e-10)
    np.testing.assert_allclose(np.asarray(reward).sum(axis=1), expected.score, atol=1e-9)
    assert not done[:, :-1].any() and done[:, -1].all()


def test_jax_random_draws_reach_the_solved_score(solution):
    p = MarketParams()
    table = quote_table(solution)

    def run(key):
        def body(state, key):
            action = table[state.step, state.inventory + p.q_max]
            state, reward, _, _ = jax_env.step(key, state, action, p)
            return state, reward

        return jax.lax.scan(body, jax_env.reset(p), jax.random.split(key, p.n_steps))[1].sum()

    n = 50_000
    score = jax.jit(jax.vmap(run))(jax.random.split(jax.random.key(0), n))
    assert abs(score.mean() - solution.score) < 4 * score.std() / np.sqrt(n)


def test_observation_is_scaled():
    p = MarketParams()
    start = jax_env.reset(p)
    np.testing.assert_allclose(jax_env.observe(start, p), [0, 1])
    end = start._replace(step=jnp.array(p.n_steps), inventory=jnp.array(-p.q_max))
    np.testing.assert_allclose(jax_env.observe(end, p), [-1, 0])
