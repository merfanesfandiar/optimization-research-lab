import numpy as np
import pytest

from optimization_lab.algorithms.deterministic.newton import Newton
from optimization_lab.functions.quadratic import Quadratic
from optimization_lab.functions.rosenbrock import Rosenbrock


def test_newton_converges_on_positive_definite_quadratic():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0])
    result = Newton(tolerance=1e-10).minimize(objective, np.array([4.0, -3.0]))

    assert result.success
    np.testing.assert_allclose(result.x, objective.minimizer(), atol=1e-9)
    assert result.gradient_norm <= 1e-10
    assert result.hessian_evaluations == result.iterations


def test_newton_converges_on_rosenbrock_from_standard_initial_point():
    objective = Rosenbrock(dimension=2)
    result = Newton(max_iterations=300, tolerance=1e-7).minimize(
        objective, np.array([-1.2, 1.0])
    )

    assert result.success, (result.status, result.gradient_norm, result.fun)
    np.testing.assert_allclose(result.x, np.ones(2), atol=1e-5)
    assert result.fun < 1e-10


def test_newton_damps_indefinite_hessian_to_get_descent_direction():
    optimizer = Newton(initial_damping=1e-6, max_damping=100.0)
    hessian = np.diag([-2.0, 4.0])
    gradient = np.array([1.0, 1.0])

    direction = optimizer._direction(hessian, gradient)

    assert direction is not None
    assert float(gradient @ direction) < 0.0
    shifted = hessian + 10.0 * np.eye(2)
    assert np.linalg.eigvalsh(shifted).min() > 0.0


def test_newton_returns_converged_at_stationary_initial_point():
    objective = Quadratic([[2.0]], [0.0])
    result = Newton().minimize(objective, np.zeros(1))

    assert result.success
    assert result.iterations == 0
    assert result.hessian_evaluations == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": -1},
        {"tolerance": -1.0},
        {"initial_damping": 0.0},
        {"max_damping": 1e-8, "initial_damping": 1e-6},
        {"damping_multiplier": 1.0},
        {"armijo": 0.0},
        {"backtracking_factor": 1.0},
        {"max_line_search_iterations": 0},
        {"minimum_step": 0.0},
    ],
)
def test_invalid_newton_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        Newton(**kwargs)
