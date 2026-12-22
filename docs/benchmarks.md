# First-Order Quadratic Comparison

## Research question

How does heavy-ball momentum compare with fixed-step gradient descent as the
condition number of a positive-definite quadratic increases?

## Problem family

For each requested condition number, construct

```text
f(x) = 1/2 x^T A x - b^T x
A = diag(geomspace(1, condition_number, dimension))
x_star = ones(dimension)
b = A x_star
x_0 = zeros(dimension)
```

Thus the eigenvalues of A are known, the minimizer is known exactly up to
floating-point arithmetic, and the spectral condition number is prescribed.

## Parameter policy

Gradient descent uses alpha = 1 / lambda_max.

Heavy-ball uses the classical strongly-convex quadratic parameters:

```text
alpha = 4 / (sqrt(lambda_max) + sqrt(lambda_min))^2
beta  = ((sqrt(lambda_max) - sqrt(lambda_min))
         / (sqrt(lambda_max) + sqrt(lambda_min)))^2
```

These are theoretically motivated parameters for the quadratic setting;
they are not claimed to be universally optimal on non-quadratic objectives.

## Run

After installing the package with development dependencies:

```bash
python experiments/scripts/compare_first_order.py
```

The default run evaluates condition numbers 1, 10, 100, and 1000, uses
dimension 20, gradient-norm tolerance 1e-8, and performs three repeats per
algorithm and condition number.

Override settings with command-line arguments:

```bash
python experiments/scripts/compare_first_order.py --dimension 50 --conditions 10 100 1000 --repeats 5
```

## Recorded data

The CSV records algorithm, dimension, condition number, hyperparameters,
repeat index, termination status, iteration count, function and gradient
evaluations, runtime, final gradient norm, objective gap, and software
versions. Non-converged runs remain in the output.

Runtime is reported as an observational measurement, not a hardware-independent
complexity result. Iteration and evaluation counts are more reproducible for
this deterministic setup.

## Interpretation cautions

- Equal stopping criteria do not imply equal computational cost per iteration.
- The prescribed parameters are specific to the quadratic spectrum.
- Repeats of deterministic runs mainly characterize runtime variability;
  they are not independent stochastic samples.
- Do not claim momentum is faster from a single condition or timing run.
- Inspect convergence status and objective gap alongside iteration counts.
