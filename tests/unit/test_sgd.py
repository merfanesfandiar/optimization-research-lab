import numpy as np
import pytest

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


def test_sgd_converges_on_finite_sum_least_squares():
    objective = LeastSquaresFiniteSum([1.0, 2.0, 3.0, 4.0])
    result = SGD(
        learning_rate=0.05, batch_size=4, max_iterations=2_000,
        tolerance=1e-6, seed=7
    ).minimize(objective, [10.0])
    assert result.success
    np.testing.assert_allclose(result.x, [2.5], atol=1e-5)
    assert result.gradient_norm <= 1e-6


def test_sgd_is_reproducible_for_same_seed():
    objective = LeastSquaresFiniteSum([1.0, 2.0, 3.0, 4.0])
    optimizer = SGD(learning_rate=0.02, batch_size=2, max_iterations=100, seed=42)
    first = optimizer.minimize(objective, [8.0])
    second = optimizer.minimize(objective, [8.0])
    np.testing.assert_array_equal(first.x, second.x)
    assert first.fun == second.fun
    assert first.gradient_evaluations == second.gradient_evaluations


def test_sgd_different_seeds_can_produce_different_trajectories():
    objective = LeastSquaresFiniteSum([0.0, 2.0, 4.0, 6.0])
    first = SGD(learning_rate=0.03, batch_size=1, max_iterations=20, seed=1)
    second = SGD(learning_rate=0.03, batch_size=1, max_iterations=20, seed=2)
    result_first = first.minimize(objective, [10.0])
    result_second = second.minimize(objective, [10.0])
    assert not np.array_equal(result_first.x, result_second.x)


def test_full_batch_sgd_matches_gradient_descent_update():
    objective = LeastSquaresFiniteSum([1.0, 3.0, 5.0])
    result = SGD(
        learning_rate=0.1, batch_size=3, max_iterations=1, tolerance=0.0, seed=3
    ).minimize(objective, [0.0])
    np.testing.assert_allclose(result.x, [0.3])


def test_sgd_handles_stationary_initial_point_without_sampling():
    objective = LeastSquaresFiniteSum([2.0, 2.0, 2.0])
    result = SGD(seed=1).minimize(objective, [2.0])
    assert result.success
    assert result.iterations == 0
    assert result.gradient_evaluations == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"batch_size": 0},
        {"max_iterations": -1},
        {"tolerance": -1.0},
        {"seed": 1.5},
    ],
)
def test_invalid_sgd_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SGD(**kwargs)


def test_batch_size_cannot_exceed_sample_count():
    objective = LeastSquaresFiniteSum([1.0, 2.0])
    with pytest.raises(ValueError):
        SGD(batch_size=3).minimize(objective, [0.0])
