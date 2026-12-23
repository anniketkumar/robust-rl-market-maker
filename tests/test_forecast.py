import numpy as np
import pytest

from robust_mm.data.features import Samples
from robust_mm.models.forecast import NetworkConfig, correlation, fit_linear, fit_network, r_squared


def day(seed, rule, n=20_000):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    volatility = rng.uniform(1, 3, n)
    y = volatility[:, None] * (rule(x)[:, None] + rng.standard_normal((n, 2)))
    return Samples(x, y, volatility, np.arange(n))


def test_linear_fit_finds_a_straight_line():
    def rule(x):
        return 0.5 * x[:, 0] - 0.2 * x[:, 1]

    new = day(1, rule)
    forecast = fit_linear([day(0, rule)])(new)
    perfect = np.repeat((new.volatility * rule(new.features))[:, None], 2, axis=1)
    assert r_squared(forecast, new.target) == pytest.approx(
        r_squared(perfect, new.target), abs=0.01
    )


def test_network_finds_what_a_straight_line_cannot():
    def rule(x):
        return x[:, 0] * x[:, 1]

    train, new = [day(0, rule), day(1, rule)], day(2, rule)
    config = NetworkConfig(epochs=30, batch=512)
    assert r_squared(fit_linear(train)(new), new.target).max() < 0.01
    assert r_squared(fit_network(train, 0, config)(new), new.target).min() > 0.3


def test_scores():
    y = np.random.default_rng(0).standard_normal((1000, 2))
    np.testing.assert_allclose(r_squared(np.zeros_like(y), y), 0)
    np.testing.assert_allclose(r_squared(y, y), 1)
    np.testing.assert_allclose(correlation(-2 * y, y), -1)
