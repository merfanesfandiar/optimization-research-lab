import numpy as np
import pytest

from optimization_lab.algorithms.deterministic.bfgs import BFGS
from optimization_lab.algorithms.deterministic.lbfgs import LBFGS
from optimization_lab.functions.quadratic import Quadratic
from optimization_lab.functions.rosenbrock import Rosenbrock


def test_lbfgs_converges_on_positive_definite_quadratic():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0])
    result = LBFGS(tolerance=1e-9, history_size=5).minimize(objective, [4.0, -3.0])
    assert result.success
    np.testing.assert_allclose(result.x, objective.minimizer(), atol=1e-7)
    assert result.gradient_norm <= 1e-9


def test_lbfgs_converges_on_rosenbrock():
    objective = Rosenbrock(2)
    result = LBFGS(max_iterations=5_000, tolerance=1e-7).minimize(
        objective, [-1.2, 1.0]
    )
    assert result.success, (result.status, result.gradient_norm, result.fun)
    np.testing.assert_allclose(result.x, np.ones(2), atol=1e-5)
    assert result.fun < 1e-10


def test_lbfgs_matches_bfgs_on_quadratic_solution():
    objective = Quadratic([[6.0, 2.0], [2.0, 5.0]], [2.0, -1.0])
    initial = np.array([3.0, -4.0])
    bfgs = BFGS(tolerance=1e-9).minimize(objective, initial)
    lbfgs = LBFGS(tolerance=1e-9, history_size=10).minimize(objective, initial)
    assert bfgs.success and lbfgs.success
    np.testing.assert_allclose(lbfgs.x, bfgs.x, atol=1e-7)
    assert abs(lbfgs.fun - bfgs.fun) < 1e-12


def test_two_loop_recursion_without_history_is_steepest_descent():
    gradient = np.array([3.0, -4.0])
    direction = LBFGS._two_loop_recursion(gradient, [], [], [])
    np.testing.assert_allclose(direction, -gradient)


def test_two_loop_recursion_uses_curvature_pairs():
    gradient = np.array([2.0, 1.0])
    s_history = [np.array([1.0, 0.0])]
    y_history = [np.array([2.0, 0.0])]
    direction = LBFGS._two_loop_recursion(
        gradient, s_history, y_history, [0.5]
    )
    np.testing.assert_allclose(direction, [-1.0, -0.5])


def test_lbfgs_handles_stationary_initial_point():
    objective = Quadratic([[2.0]], [0.0])
    result = LBFGS().minimize(objective, [0.0])
    assert result.success
    assert result.iterations == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": -1},
        {"tolerance": -1.0},
        {"history_size": 0},
        {"armijo": 0.0},
        {"backtracking_factor": 1.0},
        {"max_line_search_iterations": 0},
        {"minimum_step": 0.0},
        {"curvature_tolerance": -1.0},
    ],
)
def test_invalid_lbfgs_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        LBFGS(**kwargs)
