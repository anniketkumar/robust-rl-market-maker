import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust_mm.agents.ppo import PPOConfig, init_params, make_policy
from robust_mm.agents.tape import replay_rollout, train_on_tape
from robust_mm.envs.numpy_env import draw_shocks, simulate
from robust_mm.params import MarketParams
from robust_mm.replay.calibration import fit_move_flow, move_after_fill
from robust_mm.replay.simulate import match, replay
from robust_mm.replay.tape import NEVER, Tape, back_to_back

P = MarketParams(sigma=0.8, A=0.65, dt=1.0, n_steps=50, phi=0.003)
UNIT_BP = 3.0


def fake_tape(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    bid = 60_000 + np.cumsum(rng.integers(-15, 16, n))
    ask = bid + rng.integers(1, 5, n)
    high = np.where(rng.random(n) < 0.9, ask + rng.integers(0, 40, n), -NEVER)
    low = np.where(rng.random(n) < 0.9, bid - rng.integers(0, 40, n), NEVER)
    columns = [x.astype(np.int32) for x in (bid, ask, high, low)]
    return Tape(*columns, rng.standard_normal(n).astype(np.float32), np.arange(n - P.n_steps))


def fixed(bid, ask):
    def policy(view):
        ones = np.ones(len(view.inventory))
        return bid * ones, ask * ones

    return policy


def one_row(low, high):
    return Tape(*(np.array([x]) for x in (99, 101, high, low, 0.0, 0)))


def test_a_quote_fills_only_when_a_trade_goes_through_it():
    # The mid-price is 100 ticks and a unit is one tick, so both quotes sit two ticks away.
    def fills(low, high, touch=False, distance=2.0, q=0):
        f = match(np, one_row(low, high), 0, distance, distance, q, 1.0, 50, touch)
        return bool(f.bid_filled), bool(f.ask_filled)

    assert fills(98, 102) == (False, False)
    assert fills(98, 102, touch=True) == (True, True)
    assert fills(97, 102) == (True, False)
    assert fills(98, 103) == (False, True)
    assert fills(-NEVER, NEVER, distance=3.0) == (False, False)  # the largest distance: no quote
    assert fills(-NEVER, NEVER, q=50) == (False, True)


def test_quotes_never_cross_the_book():
    f = match(np, one_row(0, 200), 0, 0.0, 0.0, 0, 1.0, 50)
    assert (f.bid_price, f.ask_price) == (100, 100)
    wide = Tape(*(np.array([x]) for x in (99, 100, 200, 0, 0.0, 0)))
    f = match(np, wide, 0, 0.0, 0.0, 0, 1.0, 50)
    assert (f.bid_price, f.ask_price) == (99, 100)


def test_replay_adds_up_to_cash_plus_inventory():
    tape = fake_tape()
    starts = back_to_back(tape, P.n_steps)
    e = replay(fixed(0.5, 0.7), tape, starts, P, UNIT_BP)
    unit = tape.mid[starts] * UNIT_BP * 1e-4
    cash = 0.0
    for i in range(P.n_steps):
        row = starts + i
        bid = np.minimum(np.floor(tape.mid[row] - 0.5 * unit), tape.ask[row] - 1)
        ask = np.maximum(np.ceil(tape.mid[row] + 0.7 * unit), tape.bid[row] + 1)
        cash = cash + e.ask_filled[i] * ask - e.bid_filled[i] * bid
    final = cash + e.inventory[-1] * tape.mid[starts + P.n_steps]
    np.testing.assert_allclose(e.pnl, final / unit)
    assert e.bid_filled.any() and e.ask_filled.any()


def test_not_quoting_earns_nothing():
    tape = fake_tape()
    e = replay(fixed(3.0, 3.0), tape, back_to_back(tape, P.n_steps), P, UNIT_BP)
    assert not e.pnl.any()


def test_training_and_testing_play_by_the_same_rules():
    tape = fake_tape()
    starts = back_to_back(tape, P.n_steps)
    config = PPOConfig(sees_signal=True)
    params = init_params(jax.random.key(0), config)
    params = params._replace(log_std=jnp.full(2, -jnp.inf))  # no exploration
    batch = replay_rollout(
        jax.random.key(1), params, jax.tree.map(jnp.asarray, tape), starts, P, UNIT_BP, config
    )
    e = replay(make_policy(params, P, config), tape, starts, P, UNIT_BP)
    np.testing.assert_allclose(batch.reward.sum(0), e.score, atol=2e-3)


def test_training_on_a_tape_runs():
    config = PPOConfig(n_updates=2, n_envs=32, n_minibatches=4, sees_signal=True)
    run = jax.jit(train_on_tape, static_argnums=(2, 3, 4))
    params, scores = run(
        jax.random.key(0), jax.tree.map(jnp.asarray, fake_tape()), P, UNIT_BP, config
    )
    assert np.isfinite(scores).all()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(params))


def test_episodes_do_not_overlap():
    starts = back_to_back(fake_tape(), P.n_steps)
    assert (np.diff(starts) >= P.n_steps).all()


def test_move_flow_is_recovered():
    rates = np.array([0.6, 0.3, 0.1])
    assert fit_move_flow(rates, move_after_fill(rates, 0.8)) == pytest.approx(0.8, abs=0.01)


def test_the_simulator_moves_the_price_against_fills_as_calibrated():
    p = P._replace(move_flow=0.8, q_max=1000)
    shocks = draw_shocks(np.random.default_rng(0), p.n_steps, 5000)
    e = simulate(fixed(1.0, 1.0), p, shocks)
    move = np.diff(e.mid, axis=0)
    against = np.concatenate([move[e.ask_filled], -move[e.bid_filled]]).mean() / p.sigma
    expected = move_after_fill(np.array([p.A * np.exp(-p.k)]), 0.8)[0]
    assert against == pytest.approx(expected, abs=0.02)
