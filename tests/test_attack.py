import numpy as np
import pytest

from robust_mm.baselines.quotes import glft
from robust_mm.envs.numpy_env import Push, View, draw_shocks, fill_probability, simulate
from robust_mm.params import MarketParams
from robust_mm.solver.attack import Attack, best_possible_score, follow, worst_attack
from robust_mm.solver.evaluate import expected_score, worst_case_score
from robust_mm.solver.optimal import solve
from robust_mm.solver.worst_case import solve_worst_case

P = MarketParams()
SMALL = MarketParams(n_steps=30, q_max=5)
GRID = np.linspace(0, 3, 31)


def table(policy, p):
    q = np.arange(-p.q_max, p.q_max + 1)
    rows = [policy(View(i, q)) for i in range(p.n_steps)]
    return tuple(np.stack(side) for side in zip(*rows, strict=True))


def test_a_tilt_moves_orders_without_creating_them():
    far = np.array(8.0)  # so far away that chances are proportional to the number of orders
    plain = 2 * fill_probability(far, P)
    both = fill_probability(far, P, tilt=0.5) + fill_probability(far, P, tilt=-0.5)
    assert both == pytest.approx(plain, rel=1e-3)
    assert fill_probability(far, P, tilt=0.5) > fill_probability(far, P)


def test_without_limits_it_matches_the_simpler_solutions():
    bid, ask = table(glft(0.1, P), P)
    assert worst_attack(bid, ask, P, Attack(0.0)).score == pytest.approx(
        expected_score(bid, ask, P)
    )
    assert worst_attack(bid, ask, P, Attack(10.0)).score == pytest.approx(
        worst_case_score(bid, ask, P, 10.0)
    )


def test_simulating_the_worst_attack_gives_its_exact_score():
    policy, attack = glft(0.1, P), Attack(10.0, tilt=0.5, budget=0.5)
    plan = worst_attack(*table(policy, P), P, attack)
    shocks = draw_shocks(np.random.default_rng(0), P.n_steps, 20_000)
    planned, used = follow(plan, P), []

    def push(view):
        chosen = planned(view)
        used.append(chosen.drift != 0)
        return chosen

    score = simulate(policy, P, shocks, push).score
    assert abs(score.mean() - plan.score) < 4 * score.std() / np.sqrt(score.size)
    assert np.sum(used, axis=0).max() <= attack.pushes(P)

    # A simple attack with the same limits does less damage.
    def simple(view):
        early = view.step < attack.pushes(P)
        side = np.sign(view.inventory)
        return Push(-10.0 * side * early, -0.5 * side)

    assert simulate(policy, P, shocks, simple).score.mean() > plan.score


def test_more_freedom_does_more_damage():
    bid, ask = table(glft(0.1, P), P)
    attacks = [Attack(10.0, 0.0, 0.5), Attack(10.0, 0.5, 0.5), Attack(10.0, 0.5, 1.0)]
    scores = [worst_attack(bid, ask, P, a).score for a in attacks]
    assert scores[0] > scores[1] > scores[2]


def test_best_possible_score_matches_the_solvers_and_is_never_beaten():
    usual, robust = solve(SMALL, GRID), solve_worst_case(SMALL, 10.0, GRID)
    assert best_possible_score(SMALL, Attack(0.0), GRID) == pytest.approx(usual.score, abs=1e-3)
    assert best_possible_score(SMALL, Attack(10.0), GRID) == pytest.approx(robust.score, abs=1e-3)
    attack = Attack(10.0, tilt=0.5, budget=0.5)
    best = best_possible_score(SMALL, attack, GRID)
    for s in (usual, robust):
        assert worst_attack(s.bid_distance, s.ask_distance, SMALL, attack).score < best
