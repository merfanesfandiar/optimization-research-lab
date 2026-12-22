"Heavy-ball momentum for smooth deterministic objectives."

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import Objective
from optimization_lab.core.results import OptimizationResult


class Momentum:
    """Gradient descent with Polyak's heavy-ball momentum.

    v_(k+1) = beta * v_k + grad f(x_k)
    x_(k+1) = x_k - learning_rate * v_(k+1)

    Velocity starts at zero. The stopping criterion is the Euclidean
    gradient norm.
    """

    def __init__(
        self,
        learning_rate: float = 1e-2,
        momentum: float = 0.9,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be finite and in [0, 1)")
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an integer")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")

        self.learning_rate = float(learning_rate)
        self.momentum = float(momentum)
        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)

    def minimize(self, objective: Objective, x0: ArrayLike) -> OptimizationResult:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite one-dimensional vector")

        velocity = np.zeros_like(x)
        function_evaluations = 1
        gradient_evaluations = 1
        value = float(objective.value(x))
        gradient = np.asarray(objective.gradient(x), dtype=np.float64)

        if gradient.shape != x.shape:
            raise ValueError("objective gradient must have the same shape as x")
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return OptimizationResult(
                x, value, float("inf"), 0,
                function_evaluations, gradient_evaluations, "non_finite"
            )

        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm <= self.tolerance:
            return OptimizationResult(
                x, value, gradient_norm, 0,
                function_evaluations, gradient_evaluations, "converged"
            )

        for iteration in range(1, self.max_iterations + 1):
            velocity = self.momentum * velocity + gradient
            x = x - self.learning_rate * velocity
            value = float(objective.value(x))
            function_evaluations += 1
            gradient = np.asarray(objective.gradient(x), dtype=np.float64)
            gradient_evaluations += 1

            if gradient.shape != x.shape:
                raise ValueError("objective gradient must have the same shape as x")
            if (
                not np.isfinite(value)
                or not np.all(np.isfinite(x))
                or not np.all(np.isfinite(velocity))
                or not np.all(np.isfinite(gradient))
            ):
                return OptimizationResult(
                    x, value, float("inf"), iteration,
                    function_evaluations, gradient_evaluations, "non_finite"
                )

            gradient_norm = float(np.linalg.norm(gradient))
            if gradient_norm <= self.tolerance:
                return OptimizationResult(
                    x, value, gradient_norm, iteration,
                    function_evaluations, gradient_evaluations, "converged"
                )

        return OptimizationResult(
            x, value, gradient_norm, self.max_iterations,
            function_evaluations, gradient_evaluations, "max_iterations"
        )
