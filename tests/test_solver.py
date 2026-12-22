import numpy as np
import pytest

from robust_mm.baselines.quotes import avellaneda_stoikov, glft, symmetric
from robust_mm.envs.numpy_env import draw_shocks, fill_probability, simulate
from robust_mm.params import MarketParams
from robust_mm.solver.optimal import solve


@pytest.fixture(scope="module")
def solution():
    return solve(MarketParams())


def test_matches_a_search_over_every_pair_of_quotes():
    # Small enough to try every bid with every ask, so this does not rely on the
    # one-side-at-a-time search used by the solver.
    p = MarketParams(n_steps=20, q_max=4)
    grid = np.linspace(0, 3, 31)
    prob = fill_probability(grid, p)
    q = np.arange(-4, 5)
    value = np.zeros(9)
    for _ in range(p.n_steps):
        after = value - p.phi * q**2 * p.dt
        value = np.empty(9)
        for j in range(9):
            pb = prob[:, None] * (j < 8)
            pa = prob[None, :] * (j > 0)
            up, down = after[min(j + 1, 8)], after[max(j - 1, 0)]
            total = (
                pb * grid[:, None]
                + pa * grid[None, :]
                + pb * (1 - pa) * up
                + pa * (1 - pb) * down
                + (pb * pa + (1 - pb) * (1 - pa)) * after[j]
            )
            value[j] = total.max()
    np.testing.assert_allclose(solve(p, grid).value[0], value, atol=1e-12)


def test_simulated_score_matches_the_solved_value(solution):
    p = MarketParams()
    shocks = draw_shocks(np.random.default_rng(0), p.n_steps, 20_000)
    score = simulate(solution.policy(), p, shocks).score
    assert abs(score.mean() - solution.score) < 4 * score.std() / np.sqrt(score.size)


def test_no_baseline_beats_the_optimum(solution):
    p = MarketParams()
    shocks = draw_shocks(np.random.default_rng(1), p.n_steps, 10_000)
    best = simulate(solution.policy(), p, shocks).score
    for make_policy in (symmetric, avellaneda_stoikov, glft):
        gap = best - simulate(make_policy(0.1, p), p, shocks).score
        assert gap.mean() > 4 * gap.std() / np.sqrt(gap.size)


def test_quotes_shift_far_less_than_as_and_are_mirror_images(solution):
    middle = solution.q_max
    skew = (solution.bid_distance[0, middle + 3] - solution.bid_distance[0, middle - 3]) / 6
    assert skew == pytest.approx(0.057, abs=0.005)  # Avellaneda-Stoikov shifts by 0.4
    np.testing.assert_allclose(solution.bid_distance, solution.ask_distance[:, ::-1], atol=0.011)


def test_quote_grid_is_wide_enough(solution):
    # Only near the inventory cap, which episodes do not reach, do the best quotes sit at
    # the edge of the grid. A wider grid must therefore leave the score unchanged.
    wider = solve(MarketParams(), np.linspace(0, 10, 1001))
    assert wider.score == pytest.approx(solution.score, abs=1e-6)
