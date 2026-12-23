import numpy as np
import pytest

from robust_mm.baselines.quotes import glft
from robust_mm.envs.numpy_env import Push, View, draw_shocks, simulate
from robust_mm.params import MarketParams
from robust_mm.solver.evaluate import expected_score, worst_case_score
from robust_mm.solver.optimal import solve
from robust_mm.solver.worst_case import solve_worst_case

P = MarketParams()
SMALL = MarketParams(n_steps=30, q_max=5)
GRID = np.linspace(0, 3, 61)


def table(policy, p):
    q = np.arange(-p.q_max, p.q_max + 1)
    rows = [policy(View(i, q)) for i in range(p.n_steps)]
    return tuple(np.stack(side) for side in zip(*rows, strict=True))


def test_without_an_attack_it_is_the_usual_optimum():
    assert solve_worst_case(SMALL, 0.0, GRID).score == pytest.approx(solve(SMALL, GRID).score)


def test_solved_value_is_the_worst_case_score_of_its_own_policy():
    s = solve_worst_case(SMALL, 10.0, GRID)
    assert worst_case_score(s.bid_distance, s.ask_distance, SMALL, 10.0) == pytest.approx(s.score)


def test_it_defends_better_than_the_usual_optimum_and_costs_something():
    usual, robust = solve(SMALL, GRID), solve_worst_case(SMALL, 10.0, GRID)
    scores = {
        name: (
            expected_score(s.bid_distance, s.ask_distance, SMALL),
            worst_case_score(s.bid_distance, s.ask_distance, SMALL, 10.0),
        )
        for name, s in (("usual", usual), ("robust", robust))
    }
    assert scores["robust"][1] > scores["usual"][1]
    assert scores["robust"][0] < scores["usual"][0]


def test_no_attack_beats_the_worst_case():
    bid, ask = table(glft(0.1, P), P)
    worst = worst_case_score(bid, ask, P, 5.0)
    rng = np.random.default_rng(0)
    for drift in (5.0, -5.0, rng.uniform(-5, 5, bid.shape), rng.choice([-5, 5], bid.shape)):
        assert expected_score(bid, ask, P, drift) >= worst


def test_simulated_attack_matches_the_exact_score():
    policy = glft(0.1, P)
    shocks = draw_shocks(np.random.default_rng(0), P.n_steps, 20_000)
    score = simulate(policy, P, shocks, lambda view: Push(-10.0 * np.sign(view.inventory))).score
    drift = -10.0 * np.sign(np.arange(-P.q_max, P.q_max + 1)) * np.ones((P.n_steps, 1))
    exact = expected_score(*table(policy, P), P, drift)
    assert abs(score.mean() - exact) < 4 * score.std() / np.sqrt(score.size)
