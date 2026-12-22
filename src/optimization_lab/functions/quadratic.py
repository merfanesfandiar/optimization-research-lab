"""Quadratic objective with analytic derivatives."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]


class Quadratic:
    r"""Represent f(x) = 1/2 x.T A x - b.T x + c.

    A must be symmetric. Positive definiteness is not required for evaluating
    the function, but it is required for a unique unconstrained minimizer.
    """

    def __init__(self, matrix: ArrayLike, vector: ArrayLike, constant: float = 0.0):
        a = np.asarray(matrix, dtype=np.float64)
        b = np.asarray(vector, dtype=np.float64)

        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("matrix must be a square 2D array")
        if b.ndim != 1 or b.shape[0] != a.shape[0]:
            raise ValueError("vector must be 1D and match matrix dimension")
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError("matrix and vector must contain only finite values")
        if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
            raise ValueError("matrix must be symmetric")
        if not np.isfinite(constant):
            raise ValueError("constant must be finite")

        self.matrix = np.array(a, copy=True)
        self.vector = np.array(b, copy=True)
        self.constant = float(constant)
        self.matrix.setflags(write=False)
        self.vector.setflags(write=False)

    @property
    def dimension(self) -> int:
        return int(self.vector.size)

    def _validate_x(self, x: ArrayLike) -> Vector:
        point = np.asarray(x, dtype=np.float64)
        if point.ndim != 1 or point.shape != self.vector.shape:
            raise ValueError(f"x must have shape ({self.dimension},)")
        if not np.all(np.isfinite(point)):
            raise ValueError("x must contain only finite values")
        return point

    def value(self, x: ArrayLike) -> float:
        point = self._validate_x(x)
        return float(0.5 * point @ self.matrix @ point - self.vector @ point + self.constant)

    def gradient(self, x: ArrayLike) -> Vector:
        point = self._validate_x(x)
        return self.matrix @ point - self.vector

    def hessian(self, x: ArrayLike | None = None) -> Matrix:
        if x is not None:
            self._validate_x(x)
        return np.array(self.matrix, copy=True)

    @property
    def is_positive_definite(self) -> bool:
        try:
            np.linalg.cholesky(self.matrix)
            return True
        except np.linalg.LinAlgError:
            return False

    @property
    def condition_number(self) -> float:
        return float(np.linalg.cond(self.matrix))

    def minimizer(self) -> Vector:
        """Return the unique minimizer; raise if A is not positive definite."""
        if not self.is_positive_definite:
            raise ValueError("a unique minimizer requires a positive-definite matrix")
        return np.linalg.solve(self.matrix, self.vector)
