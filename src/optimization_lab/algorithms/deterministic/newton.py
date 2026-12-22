"""Damped Newton optimization with Armijo backtracking."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import SecondOrderObjective
from optimization_lab.core.results import OptimizationResult


class Newton:
    r"""Damped Newton method with an Armijo backtracking line search.

    Solve (H(x) + damping I) p = -grad f(x), selecting the smallest damping
    level in the sequence 0, initial_damping, ... that makes the shifted
    Hessian positive definite. Backtrack from step 1 until the Armijo
    sufficient-decrease condition is satisfied.
    """

    def __init__(
        self,
        max_iterations: int = 1_000,
        tolerance: float = 1e-8,
        initial_damping: float = 1e-6,
        max_damping: float = 1e12,
        damping_multiplier: float = 10.0,
        armijo: float = 1e-4,
        backtracking_factor: float = 0.5,
        max_line_search_iterations: int = 50,
        minimum_step: float = 1e-14,
    ) -> None:
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an integer")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        if not np.isfinite(initial_damping) or initial_damping <= 0:
            raise ValueError("initial_damping must be finite and positive")
        if not np.isfinite(max_damping) or max_damping < initial_damping:
            raise ValueError("max_damping must be finite and >= initial_damping")
        if not np.isfinite(damping_multiplier) or damping_multiplier <= 1:
            raise ValueError("damping_multiplier must be finite and greater than 1")
        if not 0 < armijo < 0.5:
            raise ValueError("armijo must be in (0, 0.5)")
        if not 0 < backtracking_factor < 1:
            raise ValueError("backtracking_factor must be in (0, 1)")
        if (
            not isinstance(max_line_search_iterations, int)
            or isinstance(max_line_search_iterations, bool)
            or max_line_search_iterations < 1
        ):
            raise ValueError("max_line_search_iterations must be a positive integer")
        if not np.isfinite(minimum_step) or not 0 < minimum_step <= 1:
            raise ValueError("minimum_step must be in (0, 1]")

        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)
        self.initial_damping = float(initial_damping)
        self.max_damping = float(max_damping)
        self.damping_multiplier = float(damping_multiplier)
        self.armijo = float(armijo)
        self.backtracking_factor = float(backtracking_factor)
        self.max_line_search_iterations = max_line_search_iterations
        self.minimum_step = float(minimum_step)

    def _direction(self, hessian: np.ndarray, gradient: np.ndarray) -> np.ndarray | None:
        identity = np.eye(gradient.size)
        damping = 0.0

        while True:
            shifted = hessian + damping * identity
            try:
                np.linalg.cholesky(shifted)
                direction = np.linalg.solve(shifted, -gradient)
                if np.all(np.isfinite(direction)) and float(gradient @ direction) < 0:
                    return direction
            except np.linalg.LinAlgError:
                pass

            damping = (
                self.initial_damping
                if damping == 0.0
                else damping * self.damping_multiplier
            )
            if damping > self.max_damping:
                return None

    def minimize(
        self, objective: SecondOrderObjective, x0: ArrayLike
    ) -> OptimizationResult:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite one-dimensional vector")

        value = float(objective.value(x))
        function_evaluations = 1
        gradient = np.asarray(objective.gradient(x), dtype=np.float64)
        gradient_evaluations = 1
        hessian_evaluations = 0

        if gradient.shape != x.shape:
            raise ValueError("objective gradient must have the same shape as x")
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return OptimizationResult(
                x, value, float("inf"), 0, function_evaluations,
                gradient_evaluations, "non_finite", hessian_evaluations
            )

        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm <= self.tolerance:
            return OptimizationResult(
                x, value, gradient_norm, 0, function_evaluations,
                gradient_evaluations, "converged", hessian_evaluations
            )

        for iteration in range(1, self.max_iterations + 1):
            hessian = np.asarray(objective.hessian(x), dtype=np.float64)
            hessian_evaluations += 1
            if (
                hessian.shape != (x.size, x.size)
                or not np.all(np.isfinite(hessian))
                or not np.allclose(hessian, hessian.T, rtol=1e-9, atol=1e-11)
            ):
                return OptimizationResult(
                    x, value, gradient_norm, iteration - 1, function_evaluations,
                    gradient_evaluations, "non_finite", hessian_evaluations
                )

            direction = self._direction(hessian, gradient)
            if direction is None:
                return OptimizationResult(
                    x, value, gradient_norm, iteration - 1, function_evaluations,
                    gradient_evaluations, "line_search_failed", hessian_evaluations
                )

            directional_derivative = float(gradient @ direction)
            step = 1.0
            accepted = False

            for _ in range(self.max_line_search_iterations):
                if step < self.minimum_step:
                    break
                candidate = x + step * direction
                candidate_value = float(objective.value(candidate))
                function_evaluations += 1
                if np.isfinite(candidate_value) and candidate_value <= (
                    value + self.armijo * step * directional_derivative
                ):
                    accepted = True
                    break
                step *= self.backtracking_factor

            if not accepted:
                return OptimizationResult(
                    x, value, gradient_norm, iteration - 1, function_evaluations,
                    gradient_evaluations, "line_search_failed", hessian_evaluations
                )

            x = candidate
            value = candidate_value
            gradient = np.asarray(objective.gradient(x), dtype=np.float64)
            gradient_evaluations += 1

            if gradient.shape != x.shape or not np.all(np.isfinite(gradient)):
                return OptimizationResult(
                    x, value, float("inf"), iteration, function_evaluations,
                    gradient_evaluations, "non_finite", hessian_evaluations
                )

            gradient_norm = float(np.linalg.norm(gradient))
            if gradient_norm <= self.tolerance:
                return OptimizationResult(
                    x, value, gradient_norm, iteration, function_evaluations,
                    gradient_evaluations, "converged", hessian_evaluations
                )

        return OptimizationResult(
            x, value, gradient_norm, self.max_iterations, function_evaluations,
            gradient_evaluations, "max_iterations", hessian_evaluations
        )
