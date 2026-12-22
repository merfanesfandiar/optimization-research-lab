"""Interfaces for differentiable optimization objectives."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]


class Objective(Protocol):
    """A scalar objective with an available gradient."""

    def value(self, x: Vector) -> float:
        """Evaluate the objective at x."""

    def gradient(self, x: Vector) -> Vector:
        """Evaluate the gradient at x."""


class SecondOrderObjective(Objective, Protocol):
    """An objective that additionally exposes its Hessian."""

    def hessian(self, x: Vector) -> Matrix:
        """Evaluate the Hessian at x."""


class FiniteSumObjective(Objective, Protocol):
    """Finite-sum objective with mini-batch gradient support.

    Represents f(x) = (1/N) * sum_i loss_i(x). sample_gradient must
    return the arithmetic mean gradient for the supplied sample indices.
    """

    @property
    def sample_count(self) -> int:
        """Number of component functions or examples in the finite sum."""

    def sample_gradient(self, x: Vector, indices: NDArray[np.int64]) -> Vector:
        """Return the mean gradient over the requested sample indices."""
