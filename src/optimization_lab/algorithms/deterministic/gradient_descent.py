"""Basic gradient descent with a fixed learning rate."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import Objective
from optimization_lab.core.results import OptimizationResult


class GradientDescent:
    """Gradient descent stopped by the Euclidean gradient norm."""

    def __init__(
        self,
        learning_rate: float = 1e-2,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        self.learning_rate = float(learning_rate)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)

    def minimize(self, objective: Objective, x0: ArrayLike) -> OptimizationResult:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite one-dimensional vector")

        function_evaluations = 1
        gradient_evaluations = 0
        value = float(objective.value(x))
        gradient = np.asarray(objective.gradient(x), dtype=np.float64)
        gradient_evaluations += 1

        if gradient.shape != x.shape:
            raise ValueError("objective gradient must have the same shape as x")
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return OptimizationResult(x, value, float("inf"), 0,
                                     function_evaluations, gradient_evaluations,
                                     "non_finite")

        norm = float(np.linalg.norm(gradient))
        if norm <= self.tolerance:
            return OptimizationResult(x, value, norm, 0, function_evaluations,
                                     gradient_evaluations, "converged")

        for iteration in range(1, self.max_iterations + 1):
            x = x - self.learning_rate * gradient
            value = float(objective.value(x))
            function_evaluations += 1
            gradient = np.asarray(objective.gradient(x), dtype=np.float64)
            gradient_evaluations += 1

            if gradient.shape != x.shape:
                raise ValueError("objective gradient must have the same shape as x")
            if not np.isfinite(value) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(gradient)):
                return OptimizationResult(x, value, float("inf"), iteration,
                                         function_evaluations, gradient_evaluations,
                                         "non_finite")
            norm = float(np.linalg.norm(gradient))
            if norm <= self.tolerance:
                return OptimizationResult(x, value, norm, iteration,
                                         function_evaluations, gradient_evaluations,
                                         "converged")

        return OptimizationResult(x, value, norm, self.max_iterations,
                                 function_evaluations, gradient_evaluations,
                                 "max_iterations")
