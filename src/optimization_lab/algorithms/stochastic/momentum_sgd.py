"""Mini-batch stochastic gradient descent with Heavy-Ball momentum."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from optimization_lab.core.objective import FiniteSumObjective
from optimization_lab.core.results import OptimizationResult


class MomentumSGD:
    """Mini-batch SGD with Polyak-style momentum.

    v_(k+1) = momentum * v_k + batch_gradient(x_k)
    x_(k+1) = x_k - learning_rate * v_(k+1)

    Each mini-batch is sampled uniformly without replacement. The velocity
    starts at zero. Stopping is based only on full-gradient diagnostics at
    the initial and final points, not on a noisy mini-batch gradient.
    """

    def __init__(
        self,
        learning_rate: float = 1e-2,
        momentum: float = 0.9,
        batch_size: int = 1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be finite and in [0, 1)")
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

        self.learning_rate = float(learning_rate)
        self.momentum = float(momentum)
        self.batch_size = batch_size
        self.max_iterations = max_iterations
        self.tolerance = float(tolerance)
        self.seed = seed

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

        velocity = np.zeros_like(x)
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

            velocity = self.momentum * velocity + batch_gradient
            x = x - self.learning_rate * velocity
            if not np.all(np.isfinite(x)) or not np.all(np.isfinite(velocity)):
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
