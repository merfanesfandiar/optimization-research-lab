import numpy as np
import pytest

from optimization_lab.functions.quadratic import Quadratic


def test_quadratic_value_gradient_and_hessian():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0], 5.0)
    x = np.array([2.0, -1.0])

    assert objective.value(x) == pytest.approx(0.5 * x @ objective.matrix @ x - objective.vector @ x + 5.0)
    np.testing.assert_allclose(objective.gradient(x), objective.matrix @ x - objective.vector)
    np.testing.assert_allclose(objective.hessian(x), objective.matrix)


def test_positive_definite_quadratic_has_expected_minimizer():
    objective = Quadratic([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0])
    x_star = objective.minimizer()

    np.testing.assert_allclose(objective.gradient(x_star), np.zeros(2), atol=1e-12)
    assert objective.is_positive_definite
    assert objective.condition_number >= 1.0


@pytest.mark.parametrize("matrix, vector", [
    ([[1.0, 2.0]], [1.0]),
    ([[1.0, 0.0], [0.0, 1.0]], [1.0]),
    ([[1.0, 2.0], [0.0, 1.0]], [1.0, 2.0]),
])
def test_invalid_quadratic_inputs_raise(matrix, vector):
    with pytest.raises(ValueError):
        Quadratic(matrix, vector)


def test_indefinite_quadratic_does_not_claim_unique_minimizer():
    objective = Quadratic([[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0])
    assert not objective.is_positive_definite
    with pytest.raises(ValueError):
        objective.minimizer()
