"""Tests for mini-batch stochastic Adam and AdamW."""

import numpy as np
import pytest

from optimization_lab.algorithms.stochastic.adam import Adam, AdamW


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


def test_full_batch_adam_reduces_least_squares_objective():
    objective = LeastSquaresFiniteSum([1.0, 2.0, 3.0, 4.0])
    initial = np.array([10.0])
    result = Adam(
        learning_rate=0.05, batch_size=4, max_iterations=2_000,
        tolerance=1e-5, seed=7
    ).minimize(objective, initial)

    assert result.fun < objective.value(initial)
    np.testing.assert_allclose(result.x, [2.5], atol=2e-3)
    assert result.function_evaluations == result.iterations + 2
    assert result.gradient_evaluations == result.iterations + 2


def test_stochastic_adam_is_reproducible_for_same_seed():
    objective = LeastSquaresFiniteSum([0.0, 2.0, 4.0, 6.0, 8.0])
    optimizer = Adam(
        learning_rate=0.02, batch_size=2, max_iterations=100,
        tolerance=0.0, seed=42
    )
    first = optimizer.minimize(objective, [9.0])
    second = optimizer.minimize(objective, [9.0])

    np.testing.assert_array_equal(first.x, second.x)
    assert first.fun == second.fun
    assert first.gradient_evaluations == second.gradient_evaluations


def test_stochastic_adam_different_seeds_can_change_trajectory():
    objective = LeastSquaresFiniteSum([0.0, 2.0, 4.0, 6.0, 8.0])
    first = Adam(
        learning_rate=0.02, batch_size=1, max_iterations=30,
        tolerance=0.0, seed=1
    ).minimize(objective, [9.0])
    second = Adam(
        learning_rate=0.02, batch_size=1, max_iterations=30,
        tolerance=0.0, seed=2
    ).minimize(objective, [9.0])

    assert not np.array_equal(first.x, second.x)


def test_adamw_applies_decoupled_weight_decay_on_first_step():
    objective = LeastSquaresFiniteSum([0.0, 0.0])
    initial = np.array([2.0])
    learning_rate = 0.1
    weight_decay = 0.2
    result = AdamW(
        learning_rate=learning_rate, beta1=0.8, beta2=0.9,
        weight_decay=weight_decay, batch_size=2,
        max_iterations=1, tolerance=0.0, seed=3
    ).minimize(objective, initial)

    expected = (1.0 - learning_rate * weight_decay) * initial - learning_rate
    np.testing.assert_allclose(result.x, expected)


def test_adam_has_no_weight_decay_parameter():
    with pytest.raises(TypeError):
        Adam(weight_decay=0.1)


def test_stochastic_adam_stationary_point_does_not_sample():
    objective = LeastSquaresFiniteSum([2.0, 2.0, 2.0])
    result = Adam(seed=1).minimize(objective, [2.0])

    assert result.success
    assert result.iterations == 0
    assert result.gradient_evaluations == 1


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"learning_rate": 0.0}, ValueError),
        ({"beta1": 1.0}, ValueError),
        ({"beta2": -0.1}, ValueError),
        ({"epsilon": 0.0}, ValueError),
        ({"batch_size": 0}, ValueError),
        ({"max_iterations": -1}, ValueError),
        ({"max_iterations": 1.5}, TypeError),
        ({"tolerance": -1.0}, ValueError),
        ({"seed": 1.5}, TypeError),
    ],
)
def test_stochastic_adam_rejects_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        Adam(**kwargs)


def test_stochastic_adam_rejects_batch_larger_than_dataset():
    objective = LeastSquaresFiniteSum([1.0, 2.0])
    with pytest.raises(ValueError, match="batch_size"):
        Adam(batch_size=3).minimize(objective, [0.0])


def test_adamw_rejects_negative_weight_decay():
    with pytest.raises(ValueError, match="weight_decay"):
        AdamW(weight_decay=-0.1)
