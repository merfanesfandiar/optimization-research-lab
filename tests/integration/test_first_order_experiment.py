import numpy as np
import pytest

from experiments.scripts.compare_first_order import build_problem, run_experiment


def test_build_problem_has_requested_condition_and_known_minimizer():
    objective, x0 = build_problem(dimension=4, condition_number=100.0)

    assert objective.dimension == 4
    assert objective.condition_number == pytest.approx(100.0)
    np.testing.assert_array_equal(x0, np.zeros(4))
    np.testing.assert_allclose(objective.minimizer(), np.ones(4))


def test_comparison_records_both_methods_and_preserves_run_metadata():
    records = run_experiment(
        condition_numbers=[1.0, 10.0],
        dimension=3,
        tolerance=1e-6,
        max_iterations=2_000,
        repeats=2,
    )

    assert len(records) == 8
    assert {row["algorithm"] for row in records} == {
        "gradient_descent", "heavy_ball"
    }
    assert {row["condition_number"] for row in records} == {1.0, 10.0}
    assert {row["repeat"] for row in records} == {0, 1}
    assert all(
        row["status"] in {"converged", "max_iterations", "non_finite"}
        for row in records
    )
