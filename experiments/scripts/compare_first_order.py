"""Reproducible GD vs heavy-ball comparison on SPD quadratics."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from optimization_lab.algorithms.deterministic.gradient_descent import GradientDescent
from optimization_lab.algorithms.deterministic.momentum import Momentum
from optimization_lab.functions.quadratic import Quadratic


def build_problem(dimension: int, condition_number: float) -> tuple[Quadratic, np.ndarray]:
    """Build a diagonal SPD quadratic with a prescribed spectral condition number."""
    eigenvalues = np.geomspace(1.0, condition_number, num=dimension)
    matrix = np.diag(eigenvalues)
    minimizer = np.ones(dimension, dtype=np.float64)
    vector = matrix @ minimizer
    return Quadratic(matrix, vector), np.zeros(dimension, dtype=np.float64)


def run_experiment(
    condition_numbers: list[float],
    dimension: int,
    tolerance: float,
    max_iterations: int,
    repeats: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []

    for condition_number in condition_numbers:
        objective, x0 = build_problem(dimension, condition_number)
        mu = float(np.min(np.linalg.eigvalsh(objective.matrix)))
        lipschitz = float(np.max(np.linalg.eigvalsh(objective.matrix)))
        sqrt_mu = np.sqrt(mu)
        sqrt_lipschitz = np.sqrt(lipschitz)

        gd_learning_rate = 1.0 / lipschitz
        hb_learning_rate = 4.0 / (sqrt_lipschitz + sqrt_mu) ** 2
        hb_momentum = (
            (sqrt_lipschitz - sqrt_mu) / (sqrt_lipschitz + sqrt_mu)
        ) ** 2

        algorithms = [
            (
                "gradient_descent",
                {"learning_rate": gd_learning_rate},
                GradientDescent(
                    learning_rate=gd_learning_rate,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                ),
            ),
            (
                "heavy_ball",
                {
                    "learning_rate": hb_learning_rate,
                    "momentum": hb_momentum,
                },
                Momentum(
                    learning_rate=hb_learning_rate,
                    momentum=hb_momentum,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                ),
            ),
        ]

        optimum_value = objective.value(objective.minimizer())
        for algorithm_name, parameters, optimizer in algorithms:
            for repeat in range(repeats):
                start = time.perf_counter()
                result = optimizer.minimize(objective, x0)
                elapsed = time.perf_counter() - start
                records.append(
                    {
                        "algorithm": algorithm_name,
                        "dimension": dimension,
                        "condition_number": condition_number,
                        "learning_rate": parameters["learning_rate"],
                        "momentum": parameters.get("momentum", ""),
                        "repeat": repeat,
                        "status": result.status,
                        "iterations": result.iterations,
                        "function_evaluations": result.function_evaluations,
                        "gradient_evaluations": result.gradient_evaluations,
                        "runtime_seconds": elapsed,
                        "final_gradient_norm": result.gradient_norm,
                        "objective_gap": result.fun - optimum_value,
                        "python_version": platform.python_version(),
                        "numpy_version": np.__version__,
                    }
                )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=20)
    parser.add_argument(
        "--conditions", type=float, nargs="+", default=[1.0, 10.0, 100.0, 1000.0]
    )
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/raw/first_order_comparison.csv"),
    )
    args = parser.parse_args()

    if args.dimension < 1:
        parser.error("--dimension must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if any(condition < 1 or not np.isfinite(condition) for condition in args.conditions):
        parser.error("all condition numbers must be finite and at least 1")
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and non-negative")
    if args.max_iterations < 0:
        parser.error("--max-iterations must be non-negative")

    records = run_experiment(
        args.conditions, args.dimension, args.tolerance, args.max_iterations, args.repeats
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} runs to {args.output}")
    print(json.dumps({
        "dimension": args.dimension,
        "condition_numbers": args.conditions,
        "tolerance": args.tolerance,
        "max_iterations": args.max_iterations,
        "repeats": args.repeats,
    }, indent=2))


if __name__ == "__main__":
    main()
