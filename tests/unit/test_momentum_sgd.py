import numpy as np
import pytest

from optimization_lab.algorithms.stochastic.momentum_sgd import MomentumSGD
from optimization_lab.algorithms.stochastic.sgd import SGD


class LeastSquaresFiniteSum:
    """f(x) = mean_i 0.5 * (x - target_i)^2."""

    def __init__(self, targets):
        self.targets = np.asarray(targets, dtype=np.float64)

    @property
    def sample_count(self):
        return int(self.targets.size)

    def value(self, x):
        residual = np.asarray(x)[0] - self.targets
        return float(0.5 * np.mean(residual**2))

    def gradient(self, x):
        return np.array([np.mean(np.asarray(x)[0] - self.targets)])

    def sample_gradient(self, x, indices):
        return np.array([np.mean(np.asarray(x)[0] - self.targets[indices])])


def test_momentum_sgd_converges_on_full_batch_least_squares():
    objective = LeastSquaresFiniteSum([1.0, 2.0, 3.0, 4.0])
    result = MomentumSGD(
        learning_rate=0.1, momentum=0.8, batch_size=4,
        max_iterations=500, tolerance=1e-6, seed=7
    ).minimize(objective, [10.0])
    assert result.success
    np.testing.assert_allclose(result.x, [2.5], atol=1e-5)
    assert result.gradient_norm <= 1e-6


def test_zero_momentum_matches_sgd_exactly():
    objective = LeastSquaresFiniteSum([0.0, 2.0, 4.0, 6.0, 8.0])
    common = {
        "learning_rate": 0.03,
        "batch_size": 2,
        "max_iterations": 80,
        "tolerance": 0.0,
        "seed": 123,
    }
    plain = SGD(**common).minimize(objective, [9.0])
    momentum = MomentumSGD(momentum=0.0, **common).minimize(objective, [9.0])
    np.testing.assert_array_equal(momentum.x, plain.x)
    assert momentum.fun == plain.fun
    assert momentum.gradient_norm == plain.gradient_norm
    assert momentum.iterations == plain.iterations
    assert momentum.function_evaluations == plain.function_evaluations
    assert momentum.gradient_evaluations == plain.gradient_evaluations


def test_momentum_sgd_is_reproducible_for_same_seed():
    objective = LeastSquaresFiniteSum([1.0, 2.0, 3.0, 4.0])
    optimizer = MomentumSGD(
        learning_rate=0.02, momentum=0.7, batch_size=2,
        max_iterations=100, seed=42
    )
    first = optimizer.minimize(objective, [8.0])
    second = optimizer.minimize(objective, [8.0])
    np.testing.assert_array_equal(first.x, second.x)
    assert first.fun == second.fun


def test_momentum_sgd_stationary_point_does_not_sample():
    objective = LeastSquaresFiniteSum([2.0, 2.0, 2.0])
    result = MomentumSGD(seed=1).minimize(objective, [2.0])
    assert result.success
    assert result.iterations == 0
    assert result.gradient_evaluations == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"batch_size": 0},
        {"max_iterations": -1},
        {"tolerance": -1.0},
        {"seed": 1.5},
    ],
)
def test_invalid_momentum_sgd_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        MomentumSGD(**kwargs)


def test_batch_size_cannot_exceed_sample_count():
    objective = LeastSquaresFiniteSum([1.0, 2.0])
    with pytest.raises(ValueError):
        MomentumSGD(batch_size=3).minimize(objective, [0.0])
