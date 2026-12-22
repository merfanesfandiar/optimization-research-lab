import numpy as np
import pytest

from optimization_lab.algorithms.deterministic.bfgs import BFGS
from optimization_lab.functions.quadratic import Quadratic
from optimization_lab.functions.rosenbrock import Rosenbrock


def test_bfgs_converges_on_positive_definite_quadratic():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0])
    result = BFGS(tolerance=1e-9).minimize(objective, [4.0, -3.0])

    assert result.success
    np.testing.assert_allclose(result.x, objective.minimizer(), atol=1e-7)
    assert result.gradient_norm <= 1e-9


def test_bfgs_converges_on_rosenbrock():
    objective = Rosenbrock(2)
    result = BFGS(max_iterations=5_000, tolerance=1e-7).minimize(
        objective, [-1.2, 1.0]
    )

    assert result.success, (result.status, result.gradient_norm, result.fun)
    np.testing.assert_allclose(result.x, np.ones(2), atol=1e-5)
    assert result.fun < 1e-10


def test_bfgs_handles_stationary_initial_point():
    objective = Quadratic([[2.0]], [0.0])
    result = BFGS().minimize(objective, [0.0])

    assert result.success
    assert result.iterations == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": -1},
        {"tolerance": -1.0},
        {"armijo": 0.0},
        {"backtracking_factor": 1.0},
        {"max_line_search_iterations": 0},
        {"minimum_step": 0.0},
        {"curvature_tolerance": -1.0},
    ],
)
def test_invalid_bfgs_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        BFGS(**kwargs)
