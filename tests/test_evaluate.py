import numpy as np
import pytest

from robust_mm.baselines.quotes import glft
from robust_mm.envs.numpy_env import View, draw_shocks, simulate
from robust_mm.params import MarketParams
from robust_mm.solver.evaluate import expected_score
from robust_mm.solver.optimal import solve

P = MarketParams()


def test_optimal_quotes_score_the_solved_value():
    s = solve(P)
    assert expected_score(s.bid_distance, s.ask_distance, P) == pytest.approx(s.score, abs=1e-9)


def test_matches_simulation():
    policy = glft(0.1, P)
    q = np.arange(-P.q_max, P.q_max + 1)
    bid, ask = (np.tile(side, (P.n_steps, 1)) for side in policy(View(0, q)))
    score = simulate(policy, P, draw_shocks(np.random.default_rng(0), P.n_steps, 20_000)).score
    assert abs(score.mean() - expected_score(bid, ask, P)) < 4 * score.std() / np.sqrt(20_000)
