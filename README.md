# Optimization Research Laboratory

A research-oriented optimization library and reproducible benchmarking environment for studying numerical optimization algorithms.

## Project status

**Phase 1 — numerical foundation:** initial implementation in progress.

The first milestone establishes:
- a small, explicit objective-function interface;
- immutable optimization result records;
- a gradient-descent baseline with validated inputs and convergence diagnostics;
- a quadratic benchmark with analytic derivatives and known minimizers;
- unit and numerical derivative tests;
- a reproducible Python development and CI setup.

Planned algorithm families include Gradient Descent, Momentum, SGD, Newton, BFGS, L-BFGS, Adam, and AdamW. Planned benchmark functions include quadratic, Rosenbrock, Himmelblau, and Rastrigin.

## Scientific principles

- Keep algorithm definitions and assumptions explicit.
- Distinguish Adam from AdamW, including decoupled weight decay.
- Treat non-positive-definite Hessians deliberately in second-order methods.
- Record function/gradient evaluations, runtime, convergence status, and failure cases.
- Use independent random seeds for stochastic experiments.
- Preserve configurations and raw experiment results; do not silently discard divergent runs.
- Avoid novelty claims unless supported by evidence.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run tests

```bash
pytest
```

## Quick start

```python
import numpy as np

from optimization_lab.algorithms.deterministic.gradient_descent import GradientDescent
from optimization_lab.functions.quadratic import Quadratic

objective = Quadratic(
    matrix=np.array([[4.0, 0.0], [0.0, 2.0]]),
    vector=np.array([8.0, 4.0]),
)
result = GradientDescent(learning_rate=0.1, max_iterations=500).minimize(
    objective, np.zeros(2)
)

print(result.x)
print(result.fun)
print(result.status)
```

## Repository layout

```text
src/optimization_lab/   Core interfaces, algorithms, and benchmark functions
tests/                  Unit and numerical correctness tests
docs/                   Design and reproducibility documentation
experiments/            Experiment configurations and scripts (planned)
cpp/                    Selected C++ numerical backend (planned)
```

## Roadmap

1. Core objective/result interfaces and deterministic baseline.
2. First-order deterministic algorithms and convergence diagnostics.
3. Second-order methods with safeguards.
4. Stochastic algorithms and reproducible data objectives.
5. Benchmark runner, raw result schemas, and analysis.
6. Selected C++ implementations and cross-backend validation.
7. Research report, documentation, and expanded CI.

## License

The project license has not yet been selected.
