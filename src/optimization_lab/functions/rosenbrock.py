"""Rosenbrock's banana function with analytic derivatives."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]


class Rosenbrock:
    r"""The n-dimensional Rosenbrock function.

    f(x) = sum_{i=1}^{n-1} [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2].

    Its global minimizer is the all-ones vector, where f(x) = 0.
    """

    def __init__(self, dimension: int = 2) -> None:
        if not isinstance(dimension, int) or isinstance(dimension, bool):
            raise TypeError("dimension must be an integer")
        if dimension < 2:
            raise ValueError("Rosenbrock dimension must be at least 2")
        self.dimension = dimension

    def _validate_x(self, x: ArrayLike) -> Vector:
        point = np.asarray(x, dtype=np.float64)
        if point.ndim != 1 or point.shape != (self.dimension,):
            raise ValueError(f"x must have shape ({self.dimension},)")
        if not np.all(np.isfinite(point)):
            raise ValueError("x must contain only finite values")
        return point

    def value(self, x: ArrayLike) -> float:
        point = self._validate_x(x)
        residual = point[1:] - point[:-1] ** 2
        return float(np.sum(100.0 * residual**2 + (1.0 - point[:-1]) ** 2))

    def gradient(self, x: ArrayLike) -> Vector:
        point = self._validate_x(x)
        gradient = np.zeros_like(point)
        residual = point[1:] - point[:-1] ** 2
        gradient[:-1] += -400.0 * point[:-1] * residual
        gradient[:-1] += -2.0 * (1.0 - point[:-1])
        gradient[1:] += 200.0 * residual
        return gradient

    def hessian(self, x: ArrayLike) -> Matrix:
        point = self._validate_x(x)
        hessian = np.zeros((self.dimension, self.dimension), dtype=np.float64)
        for index in range(self.dimension - 1):
            hessian[index, index] += (
                1200.0 * point[index] ** 2 - 400.0 * point[index + 1] + 2.0
            )
            hessian[index, index + 1] += -400.0 * point[index]
            hessian[index + 1, index] += -400.0 * point[index]
            hessian[index + 1, index + 1] += 200.0
        return hessian
