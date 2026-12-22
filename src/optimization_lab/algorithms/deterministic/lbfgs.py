"""Limited-memory BFGS optimization with Armijo backtracking."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import Objective
from optimization_lab.core.results import OptimizationResult


class LBFGS:
    """L-BFGS using bounded curvature history and the two-loop recursion."""

    def __init__(
        self,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
        history_size: int = 10,
        armijo: float = 1e-4,
        backtracking_factor: float = 0.5,
        max_line_search_iterations: int = 50,
        minimum_step: float = 1e-14,
        curvature_tolerance: float = 1e-10,
    ) -> None:
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an integer")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        if not isinstance(history_size, int) or isinstance(history_size, bool) or history_size < 1:
            raise ValueError("history_size must be a positive integer")
        if not np.isfinite(armijo) or not 0 < armijo < 0.5:
            raise ValueError("armijo must be in (0, 0.5)")
        if not np.isfinite(backtracking_factor) or not 0 < backtracking_factor < 1:
            raise ValueError("backtracking_factor must be in (0, 1)")
        if not isinstance(max_line_search_iterations, int) or isinstance(max_line_search_iterations, bool) or max_line_search_iterations < 1:
            raise ValueError("max_line_search_iterations must be a positive integer")
        if not np.isfinite(minimum_step) or not 0 < minimum_step <= 1:
            raise ValueError("minimum_step must be in (0, 1]")
        if not np.isfinite(curvature_tolerance) or curvature_tolerance < 0:
            raise ValueError("curvature_tolerance must be finite and non-negative")

        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)
        self.history_size = history_size
        self.armijo = float(armijo)
        self.backtracking_factor = float(backtracking_factor)
        self.max_line_search_iterations = max_line_search_iterations
        self.minimum_step = float(minimum_step)
        self.curvature_tolerance = float(curvature_tolerance)

    @staticmethod
    def _two_loop_recursion(
        gradient: np.ndarray,
        s_history: list[np.ndarray],
        y_history: list[np.ndarray],
        rho_history: list[float],
    ) -> np.ndarray:
        """Apply the limited-memory inverse-Hessian approximation to -gradient."""
        q = gradient.copy()
        coefficients = [0.0] * len(s_history)

        for index in range(len(s_history) - 1, -1, -1):
            coefficient = rho_history[index] * float(s_history[index] @ q)
            coefficients[index] = coefficient
            q -= coefficient * y_history[index]

        if s_history:
            latest_s = s_history[-1]
            latest_y = y_history[-1]
            denominator = float(latest_y @ latest_y)
            scale = float(latest_s @ latest_y) / denominator if denominator > 0 else 1.0
            if not np.isfinite(scale) or scale <= 0:
                scale = 1.0
        else:
            scale = 1.0

        result = scale * q
        for index in range(len(s_history)):
            coefficient = rho_history[index] * float(y_history[index] @ result)
            result += s_history[index] * (coefficients[index] - coefficient)

        return -result

    def minimize(self, objective: Objective, x0: ArrayLike) -> OptimizationResult:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite one-dimensional vector")

        value = float(objective.value(x))
        function_evaluations = 1
        gradient = np.asarray(objective.gradient(x), dtype=np.float64)
        gradient_evaluations = 1
        if gradient.shape != x.shape:
            raise ValueError("objective gradient must have the same shape as x")
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return OptimizationResult(
                x, value, float("inf"), 0, function_evaluations,
                gradient_evaluations, "non_finite"
            )

        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm <= self.tolerance:
            return OptimizationResult(
                x, value, gradient_norm, 0, function_evaluations,
                gradient_evaluations, "converged"
            )

        s_history: list[np.ndarray] = []
        y_history: list[np.ndarray] = []
        rho_history: list[float] = []

        for iteration in range(1, self.max_iterations + 1):
            direction = self._two_loop_recursion(
                gradient, s_history, y_history, rho_history
            )
            if not np.all(np.isfinite(direction)) or float(gradient @ direction) >= 0:
                s_history.clear()
                y_history.clear()
                rho_history.clear()
                direction = -gradient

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
                    gradient_evaluations, "line_search_failed"
                )

            candidate_gradient = np.asarray(
                objective.gradient(candidate), dtype=np.float64
            )
            gradient_evaluations += 1
            if candidate_gradient.shape != x.shape or not np.all(np.isfinite(candidate_gradient)):
                return OptimizationResult(
                    candidate, candidate_value, float("inf"), iteration,
                    function_evaluations, gradient_evaluations, "non_finite"
                )

            displacement = candidate - x
            gradient_change = candidate_gradient - gradient
            curvature = float(displacement @ gradient_change)
            curvature_scale = float(
                np.linalg.norm(displacement) * np.linalg.norm(gradient_change)
            )
            if (
                np.isfinite(curvature)
                and curvature > 0.0
                and curvature > self.curvature_tolerance * curvature_scale
            ):
                if len(s_history) == self.history_size:
                    s_history.pop(0)
                    y_history.pop(0)
                    rho_history.pop(0)
                s_history.append(displacement.copy())
                y_history.append(gradient_change.copy())
                rho_history.append(1.0 / curvature)

            x = candidate
            value = candidate_value
            gradient = candidate_gradient
            gradient_norm = float(np.linalg.norm(gradient))
            if gradient_norm <= self.tolerance:
                return OptimizationResult(
                    x, value, gradient_norm, iteration, function_evaluations,
                    gradient_evaluations, "converged"
                )

        return OptimizationResult(
            x, value, gradient_norm, self.max_iterations, function_evaluations,
            gradient_evaluations, "max_iterations"
        )
