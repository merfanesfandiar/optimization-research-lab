# Optimization Research Laboratory

A research-oriented optimization library and reproducible benchmarking environment for studying numerical optimization algorithms.

## Project status

**Phase 1 — numerical foundation:** initial implementation in progress.

The first milestone establishes:
- a small, explicit objective-function interface;
- immutable optimization result records;
- deterministic Gradient Descent, Heavy-Ball Momentum, safeguarded Damped Newton, and BFGS implementations with convergence diagnostics;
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

## Damped Newton method\n\nThe second-order implementation uses diagonal Hessian damping and Armijo backtracking. It is tested on quadratic and Rosenbrock objectives. See [Newton method details](docs/algorithms/newton.md).\n\n## BFGS\n\nBFGS builds an inverse-Hessian approximation from gradient differences and uses Armijo backtracking. See [BFGS method details](docs/algorithms/bfgs.md).\n\n## First-order comparison experiment\n\nCompare fixed-step Gradient Descent and Heavy-Ball Momentum on positive-definite quadratic problems with controlled condition numbers:\n\n\`\`\`bash\npython experiments/scripts/compare_first_order.py\n\`\`\`\n\nThe experiment writes raw per-run CSV records (including non-converged runs) to `experiments/results/raw/first_order_comparison.csv`. See [benchmark methodology](docs/benchmarks.md) for parameter choices and interpretation cautions.\n\n## Repository layout

```text
src/optimization_lab/   Core interfaces, algorithms, and benchmark functions
tests/                  Unit and numerical correctness tests
docs/                   Design and reproducibility documentation
experiments/            Experiment configurations and scripts (planned)
cpp/                    Selected C++ numerical backend (planned)
```

## Roadmap

1. Core objective/result interfaces and deterministic baseline.
2. First-order deterministic algorithms and controlled quadratic comparisons.\n3. Safeguarded second-order Newton method.
3. Second-order methods with safeguards.
4. Stochastic algorithms and reproducible data objectives.
5. Benchmark runner, raw result schemas, and analysis.
6. Selected C++ implementations and cross-backend validation.
7. Research report, documentation, and expanded CI.

## License

The project license has not yet been selected.


## L-BFGS

L-BFGS approximates inverse-Hessian products using a bounded history of curvature pairs, requiring O(mn) memory rather than O(n²). See [L-BFGS method details](docs/algorithms/lbfgs.md).


## Stochastic Gradient Descent

The finite-sum SGD implementation supports reproducible sample-wise and mini-batch updates through the `FiniteSumObjective` protocol. It reports full-objective diagnostics and records stochastic gradient calls. See [SGD method details](docs/algorithms/sgd.md).


## Stochastic Gradient Descent with Momentum

MomentumSGD adds a Heavy-Ball velocity term to the finite-sum mini-batch SGD
implementation. It supports reproducible sampling and full-gradient endpoint
diagnostics; setting momentum to zero reproduces SGD's update path exactly.
See [MomentumSGD method details](docs/algorithms/momentum_sgd.md).

## Deterministic Adam and AdamW

The deterministic Adam and AdamW implementations use full gradients, bias-corrected
first and second moments, and full-gradient stopping diagnostics. AdamW applies
decoupled weight decay; plain Adam does not expose a weight-decay parameter.
See [Adam and AdamW method details](docs/algorithms/adam.md).

## Stochastic Adam and AdamW

Mini-batch Adam and AdamW use seeded uniform sampling without replacement and
full-gradient diagnostics at the initial and final points. AdamW applies
decoupled weight decay independently of the sampled gradient. See
[stochastic Adam and AdamW details](docs/algorithms/stochastic_adam.md).
