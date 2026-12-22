"""Structured optimization results."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
OptimizationStatus = Literal[
    "converged", "max_iterations", "non_finite", "line_search_failed"
]


@dataclass(frozen=True)
class OptimizationResult:
    """Final point and diagnostics from an optimization run."""

    x: Vector
    fun: float
    gradient_norm: float
    iterations: int
    function_evaluations: int
    gradient_evaluations: int
    status: OptimizationStatus
    hessian_evaluations: int = 0

    @property
    def success(self) -> bool:
        """Whether the stopping criterion was satisfied."""
        return self.status == "converged"
