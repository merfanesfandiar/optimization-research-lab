"""Mini-batch stochastic Adam and AdamW optimizers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import FiniteSumObjective
from optimization_lab.core.results import OptimizationResult


class _StochasticAdamBase:
    """Shared mini-batch Adam implementation."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        batch_size: int = 1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
        seed: int | None = None,
        weight_decay: float = 0.0,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(beta1) or not 0 <= beta1 < 1:
            raise ValueError("beta1 must be finite and in [0, 1)")
        if not np.isfinite(beta2) or not 0 <= beta2 < 1:
            raise ValueError("beta2 must be finite and in [0, 1)")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an integer")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TypeError("seed must be an integer or None")
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")

        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.batch_size = batch_size
        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)
        self.seed = seed
        self.weight_decay = float(weight_decay)

    def minimize(
        self, objective: FiniteSumObjective, x0: ArrayLike
    ) -> OptimizationResult:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite one-dimensional vector")

        sample_count = objective.sample_count
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count < 1
        ):
            raise ValueError("objective.sample_count must be a positive integer")
        if self.batch_size > sample_count:
            raise ValueError("batch_size cannot exceed objective.sample_count")

        value = float(objective.value(x))
        function_evaluations = 1
        full_gradient = np.asarray(objective.gradient(x), dtype=np.float64)
        gradient_evaluations = 1
        if full_gradient.shape != x.shape:
            raise ValueError("objective gradient must have the same shape as x")
        if not np.isfinite(value) or not np.all(np.isfinite(full_gradient)):
            return OptimizationResult(
                x, value, float("inf"), 0, function_evaluations,
                gradient_evaluations, "non_finite"
            )

        gradient_norm = float(np.linalg.norm(full_gradient))
        if gradient_norm <= self.tolerance:
            return OptimizationResult(
                x, value, gradient_norm, 0, function_evaluations,
                gradient_evaluations, "converged"
            )

        first_moment = np.zeros_like(x)
        second_moment = np.zeros_like(x)
        rng = np.random.default_rng(self.seed)

        for iteration in range(1, self.max_iterations + 1):
            indices = rng.choice(sample_count, size=self.batch_size, replace=False)
            batch_gradient = np.asarray(
                objective.sample_gradient(x, indices), dtype=np.float64
            )
            gradient_evaluations += 1
            if (
                batch_gradient.shape != x.shape
                or not np.all(np.isfinite(batch_gradient))
            ):
                return OptimizationResult(
                    x, value, float("inf"), iteration - 1, function_evaluations,
                    gradient_evaluations, "non_finite"
                )

            first_moment = (
                self.beta1 * first_moment + (1.0 - self.beta1) * batch_gradient
            )
            second_moment = (
                self.beta2 * second_moment
                + (1.0 - self.beta2) * np.square(batch_gradient)
            )
            corrected_first = first_moment / (1.0 - self.beta1**iteration)
            corrected_second = second_moment / (1.0 - self.beta2**iteration)
            adaptive_step = corrected_first / (
                np.sqrt(corrected_second) + self.epsilon
            )
            x = (
                (1.0 - self.learning_rate * self.weight_decay) * x
                - self.learning_rate * adaptive_step
            )
            if not np.all(np.isfinite(x)):
                return OptimizationResult(
                    x, float("nan"), float("inf"), iteration,
                    function_evaluations, gradient_evaluations, "non_finite"
                )

        value = float(objective.value(x))
        function_evaluations += 1
        full_gradient = np.asarray(objective.gradient(x), dtype=np.float64)
        gradient_evaluations += 1
        if (
            not np.isfinite(value)
            or full_gradient.shape != x.shape
            or not np.all(np.isfinite(full_gradient))
        ):
            return OptimizationResult(
                x, value, float("inf"), self.max_iterations,
                function_evaluations, gradient_evaluations, "non_finite"
            )

        gradient_norm = float(np.linalg.norm(full_gradient))
        status = "converged" if gradient_norm <= self.tolerance else "max_iterations"
        return OptimizationResult(
            x, value, gradient_norm, self.max_iterations,
            function_evaluations, gradient_evaluations, status
        )


class Adam(_StochasticAdamBase):
    """Mini-batch Adam without weight decay."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        batch_size: int = 1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            learning_rate, beta1, beta2, epsilon, batch_size,
            max_iterations, tolerance, seed, weight_decay=0.0
        )


class AdamW(_StochasticAdamBase):
    """Mini-batch Adam with decoupled weight decay."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 1e-2,
        batch_size: int = 1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            learning_rate, beta1, beta2, epsilon, batch_size,
            max_iterations, tolerance, seed, weight_decay=weight_decay
        )
