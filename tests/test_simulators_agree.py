import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.envs import jax_env, numpy_env
from robust_mm.params import MarketParams

PLAIN = MarketParams()
WITH_SIGNAL = MarketParams(signal_drift=10.0, signal_flow=0.5)


def quotes(q, signal):
    """Any policy that reacts to both inventory and signal will do."""
    return 0.8 + 0.06 * q - 0.2 * signal, 0.8 - 0.06 * q + 0.2 * signal


@pytest.mark.parametrize("p", [PLAIN, WITH_SIGNAL], ids=["plain", "signal"])
def test_same_shocks_give_the_same_episodes(p):
    shocks = numpy_env.draw_shocks(np.random.default_rng(0), p.n_steps, 200)
    expected = numpy_env.simulate(lambda view: quotes(view.inventory, view.signal), p, shocks)

    # Double precision, so that a random draw close to a fill probability lands on the
    # same side of it in both simulators.
    with jax.enable_x64(True):

        def run(first_signal, shocks):
            def body(state, shock):
                action = jnp.array(quotes(state.inventory, state.signal))
                state, reward, done, info = jax_env.apply_shock(state, action, shock, p)
                return state, (state, reward, done, info)

            start = jax_env.reset(jax.random.key(0), p)._replace(signal=first_signal)
            return jax.lax.scan(body, start, shocks)[1]

        batch = jax_env.Shock(
            bid=jnp.asarray(shocks.bid.T),
            ask=jnp.asarray(shocks.ask.T),
            price=jnp.asarray(shocks.price.T),
            signal=jnp.asarray(shocks.signal[1:].T),
        )
        states, reward, done, info = jax.jit(jax.vmap(run))(jnp.asarray(shocks.signal[0]), batch)

    np.testing.assert_array_equal(states.inventory.T, expected.inventory[1:])
    trade = expected.ask_filled.astype(int) - expected.bid_filled
    np.testing.assert_array_equal(states.last_trade.T, trade)
    np.testing.assert_allclose(states.last_move.T, np.diff(expected.mid, axis=0), atol=1e-10)
    np.testing.assert_allclose(states.signal.T, expected.signal[1:], atol=1e-12)
    np.testing.assert_allclose(states.mid.T, expected.mid[1:], rtol=1e-12)
    np.testing.assert_allclose(info.spread_capture.T, expected.spread_capture, atol=1e-12)
    np.testing.assert_allclose(info.inventory_pnl.T, expected.inventory_pnl, atol=1e-10)
    np.testing.assert_allclose(np.asarray(reward).sum(axis=1), expected.score, atol=1e-9)
    assert not done[:, :-1].any() and done[:, -1].all()


@pytest.mark.parametrize("p", [PLAIN, WITH_SIGNAL], ids=["plain", "signal"])
def test_random_draws_give_the_same_average_score(p):
    def run(key):
        def body(state, key):
            action = jnp.array(quotes(state.inventory, state.signal))
            state, reward, _, _ = jax_env.step(key, state, action, p)
            return state, reward

        reset_key, steps_key = jax.random.split(key)
        start = jax_env.reset(reset_key, p)
        return jax.lax.scan(body, start, jax.random.split(steps_key, p.n_steps))[1].sum()

    n = 20_000
    ours = np.asarray(jax.jit(jax.vmap(run))(jax.random.split(jax.random.key(0), n)))
    shocks = numpy_env.draw_shocks(np.random.default_rng(1), p.n_steps, n)
    theirs = numpy_env.simulate(lambda view: quotes(view.inventory, view.signal), p, shocks).score
    standard_error = np.sqrt((ours.var() + theirs.var()) / n)
    assert abs(ours.mean() - theirs.mean()) < 4 * standard_error


def test_observation_is_scaled():
    start = jax_env.reset(jax.random.key(0), PLAIN)._replace(signal=jnp.array(0.5))
    np.testing.assert_allclose(jax_env.observe(start, PLAIN), [0, 1, 0.5, 0, 0])
    end = start._replace(step=jnp.array(PLAIN.n_steps), inventory=jnp.array(-PLAIN.q_max))
    np.testing.assert_allclose(jax_env.observe(end, PLAIN), [-1, 0, 0.5, 0, 0])
