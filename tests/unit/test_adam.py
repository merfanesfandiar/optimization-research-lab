"""Tests for deterministic Adam and AdamW."""

import numpy as np
import pytest

from optimization_lab.algorithms.deterministic.adam import Adam, AdamW
from optimization_lab.functions.quadratic import Quadratic


def test_adam_reduces_quadratic_objective() -> None:
    objective = Quadratic(np.diag([1.0, 4.0]), np.array([1.0, -2.0]))
    initial = np.array([4.0, 3.0])
    result = Adam(
        learning_rate=0.05, max_iterations=2_000, tolerance=1e-5
    ).minimize(objective, initial)

    assert result.fun < objective.value(initial)
    assert np.linalg.norm(result.x - objective.minimizer()) < 2e-3
    assert result.function_evaluations == result.iterations + 1
    assert result.gradient_evaluations == result.iterations + 1


def test_adam_first_update_matches_bias_corrected_formula() -> None:
    objective = Quadratic(np.eye(2), np.zeros(2))
    initial = np.array([2.0, -1.0])
    learning_rate = 0.1
    beta1 = 0.8
    beta2 = 0.9
    epsilon = 1e-8

    result = Adam(
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        max_iterations=1,
        tolerance=0.0,
    ).minimize(objective, initial)

    gradient = initial
    first = (1.0 - beta1) * gradient
    second = (1.0 - beta2) * np.square(gradient)
    expected = initial - learning_rate * (
        (first / (1.0 - beta1))
        / (np.sqrt(second / (1.0 - beta2)) + epsilon)
    )
    np.testing.assert_allclose(result.x, expected)


def test_adamw_applies_decoupled_weight_decay() -> None:
    objective = Quadratic(np.eye(2), np.zeros(2))
    initial = np.array([2.0, -1.0])
    learning_rate = 0.1
    weight_decay = 0.2
    beta1 = 0.8
    beta2 = 0.9
    epsilon = 1e-8

    result = AdamW(
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        weight_decay=weight_decay,
        max_iterations=1,
        tolerance=0.0,
    ).minimize(objective, initial)

    gradient = initial
    adaptive_step = gradient / (np.abs(gradient) + epsilon)
    expected = (
        (1.0 - learning_rate * weight_decay) * initial
        - learning_rate * adaptive_step
    )
    np.testing.assert_allclose(result.x, expected)


def test_adam_has_no_weight_decay() -> None:
    objective = Quadratic(np.eye(2), np.zeros(2))
    initial = np.array([1.0, 2.0])
    result = Adam(
        learning_rate=0.1, max_iterations=1, tolerance=0.0
    ).minimize(objective, initial)
    expected = initial - 0.1 * initial / (np.abs(initial) + 1e-8)
    np.testing.assert_allclose(result.x, expected)


def test_adam_returns_converged_at_stationary_point() -> None:
    objective = Quadratic(np.eye(2), np.zeros(2))
    result = Adam().minimize(objective, np.zeros(2))

    assert result.status == "converged"
    assert result.iterations == 0
    assert result.gradient_norm == 0.0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"learning_rate": 0.0}, ValueError),
        ({"beta1": 1.0}, ValueError),
        ({"beta2": -0.1}, ValueError),
        ({"epsilon": 0.0}, ValueError),
        ({"max_iterations": -1}, ValueError),
        ({"max_iterations": 1.5}, TypeError),
        ({"tolerance": -1.0}, ValueError),
    ],
)
def test_adam_rejects_invalid_parameters(kwargs: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        Adam(**kwargs)


def test_adamw_rejects_negative_weight_decay() -> None:
    with pytest.raises(ValueError, match="weight_decay"):
        AdamW(weight_decay=-0.1)
