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
