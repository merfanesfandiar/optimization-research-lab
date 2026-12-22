import numpy as np
import pytest

from optimization_lab.functions.rosenbrock import Rosenbrock


def test_rosenbrock_value_at_global_minimizer_is_zero():
    objective = Rosenbrock(dimension=4)
    np.testing.assert_allclose(objective.value(np.ones(4)), 0.0, atol=1e-14)
    np.testing.assert_allclose(objective.gradient(np.ones(4)), np.zeros(4), atol=1e-12)


def test_rosenbrock_gradient_matches_central_finite_difference():
    objective = Rosenbrock(dimension=3)
    x = np.array([-1.2, 0.8, 1.5])
    h = 1e-6
    numerical = np.empty_like(x)

    for index in range(x.size):
        direction = np.zeros_like(x)
        direction[index] = h
        numerical[index] = (
            objective.value(x + direction) - objective.value(x - direction)
        ) / (2.0 * h)

    np.testing.assert_allclose(objective.gradient(x), numerical, rtol=1e-5, atol=1e-5)


def test_rosenbrock_hessian_matches_finite_difference_of_gradient():
    objective = Rosenbrock(dimension=3)
    x = np.array([-0.7, 1.1, 0.4])
    h = 1e-6
    numerical = np.empty((3, 3))

    for index in range(3):
        direction = np.zeros(3)
        direction[index] = h
        numerical[:, index] = (
            objective.gradient(x + direction) - objective.gradient(x - direction)
        ) / (2.0 * h)

    np.testing.assert_allclose(objective.hessian(x), numerical, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dimension", [0, 1, -2])
def test_rosenbrock_rejects_dimensions_below_two(dimension):
    with pytest.raises(ValueError):
        Rosenbrock(dimension)
