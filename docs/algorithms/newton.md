# Damped Newton Method

## Newton direction

For a twice differentiable objective, the classical Newton direction solves

```text
H(x_k) p_k = -grad f(x_k)
```

The implementation uses a safeguarded variant. It searches for a nonnegative
diagonal shift lambda such that H(x_k) + lambda I is positive definite, then
solves

```text
(H(x_k) + lambda I) p_k = -grad f(x_k)
```

The undamped Newton direction is retained when the Hessian is already positive
definite. Otherwise the shift is increased geometrically until Cholesky
factorization succeeds and the computed direction is finite and descending.

## Armijo backtracking

Starting from t = 1, the line search repeatedly multiplies t by a fixed
backtracking factor until

```text
f(x_k + t p_k) <= f(x_k) + c1 * t * grad f(x_k)^T p_k
```

is satisfied. The method reports `line_search_failed` if no acceptable step
is found within the configured limits.

## Diagnostics

The result records function, gradient, and Hessian evaluation counts.
Backtracking trial evaluations are included in the function evaluation count.

## Verification objectives

- Quadratic: analytic minimizer and constant positive-definite Hessian.
- Rosenbrock: non-quadratic curved valley with analytic gradient and Hessian.
- Indefinite-Hessian direction test: verifies that diagonal damping can
  recover a positive-definite shifted system and a descent direction.

## Scope and limitations

This is a damped Newton method with a simple diagonal-shift strategy, not a
full trust-region method. The safeguards improve robustness but do not
establish global convergence for arbitrary nonconvex functions. A finite
iteration limit and line-search failure are explicit outcomes, not successful
convergence.
