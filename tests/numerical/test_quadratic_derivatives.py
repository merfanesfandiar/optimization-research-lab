import numpy as np

from optimization_lab.functions.quadratic import Quadratic


def test_quadratic_gradient_matches_central_finite_difference():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, -2.0])
    x = np.array([0.3, -0.7])
    h = 1e-6
    numerical = np.empty_like(x)

    for index in range(x.size):
        direction = np.zeros_like(x)
        direction[index] = h
        numerical[index] = (
            objective.value(x + direction) - objective.value(x - direction)
        ) / (2.0 * h)

    np.testing.assert_allclose(objective.gradient(x), numerical, rtol=1e-6, atol=1e-7)


def test_quadratic_hessian_is_constant():
    objective = Quadratic([[2.0, 0.5], [0.5, 5.0]], [1.0, 2.0])
    np.testing.assert_allclose(objective.hessian([0.0, 0.0]), objective.matrix)
    np.testing.assert_allclose(objective.hessian([3.0, -4.0]), objective.matrix)
