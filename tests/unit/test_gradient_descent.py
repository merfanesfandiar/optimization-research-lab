import numpy as np

from optimization_lab.algorithms.deterministic.gradient_descent import GradientDescent
from optimization_lab.functions.quadratic import Quadratic


def test_gradient_descent_converges_on_well_conditioned_quadratic():
    objective = Quadratic([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0])
    result = GradientDescent(learning_rate=0.2, max_iterations=500, tolerance=1e-8).minimize(
        objective, np.zeros(2)
    )

    assert result.success
    np.testing.assert_allclose(result.x, objective.minimizer(), atol=1e-7)
    assert result.gradient_norm <= 1e-8
    assert result.function_evaluations == result.iterations + 1
    assert result.gradient_evaluations == result.iterations + 1


def test_gradient_descent_reports_iteration_limit():
    objective = Quadratic([[10.0]], [1.0])
    result = GradientDescent(learning_rate=0.01, max_iterations=1, tolerance=0.0).minimize(
        objective, np.zeros(1)
    )
    assert result.status == "max_iterations"
    assert result.iterations == 1
