# Stochastic Gradient Descent with Momentum

## Update rule

For the finite-sum objective

\[
f(x)=\frac{1}{N}\sum_{i=1}^{N} f_i(x),
\]

MomentumSGD samples a mini-batch \(B_k\) uniformly without replacement and
forms its mean gradient

\[
\widehat{g}_k=\frac{1}{|B_k|}\sum_{i\in B_k}\nabla f_i(x_k).
\]

It then applies the Heavy-Ball recurrence

\[
v_{k+1}=\beta v_k+\widehat{g}_k,\qquad
x_{k+1}=x_k-\eta v_{k+1},
\]

with zero initial velocity. The mini-batch estimator is unbiased when the
indices are sampled uniformly.

## Implementation choices

- Sampling uses NumPy's `default_rng(seed)` and is reproducible for a fixed
  seed and execution environment.
- Sampling is without replacement inside each mini-batch.
- `batch_size=1` gives sample-wise updates; `batch_size=N` gives full-batch
  momentum.
- The velocity is not reset between mini-batches.
- Convergence is assessed using the full gradient only at the initial and
  final points. A noisy mini-batch gradient is not used as a stopping signal.
- Gradient evaluation counts include every mini-batch gradient call and both
  full-gradient diagnostics (when the run reaches final diagnostics).
- With `momentum=0`, the implementation follows the same update path and
  random sampling sequence as the project's SGD implementation.

## Limitations

This implementation uses a fixed learning rate and a fixed update budget.
It does not implement learning-rate schedules, variance reduction, or
adaptive momentum. Those variants should be evaluated separately rather than
silently folded into this algorithm.

## Tests

Unit tests cover full-batch convergence, reproducibility, parameter validation,
stationary initial points, and exact equivalence with SGD when momentum is zero.
