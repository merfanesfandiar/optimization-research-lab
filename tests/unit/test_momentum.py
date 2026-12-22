import numpy as np
import pytest

from optimization_lab.algorithms.deterministic.gradient_descent import GradientDescent
from optimization_lab.algorithms.deterministic.momentum import Momentum
from optimization_lab.functions.quadratic import Quadratic


def test_zero_momentum_matches_gradient_descent():
    objective = Quadratic([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0])
    x0 = np.array([3.0, -2.0])

    gd = GradientDescent(learning_rate=0.1, max_iterations=8, tolerance=0.0)
    momentum = Momentum(
        learning_rate=0.1, momentum=0.0, max_iterations=8, tolerance=0.0
    )

    gd_result = gd.minimize(objective, x0)
    momentum_result = momentum.minimize(objective, x0)

    np.testing.assert_allclose(momentum_result.x, gd_result.x)
    assert momentum_result.fun == pytest.approx(gd_result.fun)
    assert momentum_result.iterations == gd_result.iterations


def test_momentum_converges_on_positive_definite_quadratic():
    objective = Quadratic([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0])
    result = Momentum(
        learning_rate=0.1,
        momentum=0.5,
        max_iterations=2_000,
        tolerance=1e-8,
    ).minimize(objective, np.zeros(2))

    assert result.success
    np.testing.assert_allclose(result.x, objective.minimizer(), atol=1e-7)
    assert result.gradient_norm <= 1e-8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"momentum": float("nan")},
        {"max_iterations": -1},
        {"max_iterations": 1.5},
        {"tolerance": -1.0},
    ],
)
def test_invalid_hyperparameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        Momentum(**kwargs)


def test_initial_stationary_point_converges_without_updates():
    objective = Quadratic([[2.0]], [0.0])
    result = Momentum().minimize(objective, np.zeros(1))

    assert result.success
    assert result.iterations == 0
    assert result.function_evaluations == 1
    assert result.gradient_evaluations == 1
