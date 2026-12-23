# Stochastic Adam and AdamW

## Scope

These implementations optimize finite-sum objectives using mini-batch gradients.
They share the Adam moment updates with the deterministic implementations, but
sample a fresh mini-batch at every iteration.

## Mini-batch gradient

For a finite-sum objective

\[
f(x)=\frac{1}{N}\sum_{i=1}^{N} f_i(x),
\]

the optimizer samples a subset \(B_t\) uniformly without replacement and
uses its mean gradient:

\[
g_t=\frac{1}{|B_t|}\sum_{i\in B_t}\nabla f_i(x_t).
\]

Under uniform sampling, this is an unbiased estimator of the full gradient.

## Adam update

The first and second moments are updated using the sampled gradient:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
\]

Bias correction and the adaptive update are

\[
\widehat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},
\qquad
x_{t+1}=x_t-\alpha
\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\]

All operations on vectors are elementwise except for the sampling and gradient
evaluation themselves.

## AdamW update

AdamW applies decoupled weight decay:

\[
x_{t+1}=(1-\alpha\lambda)x_t-\alpha
\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\]

The decay term is not included in the sampled gradient or moment estimates.
Plain Adam has no weight-decay parameter.

## Sampling, stopping, and accounting

- Sampling is uniform without replacement within each mini-batch.
- A NumPy random generator is initialized from the optional seed.
- The initial and final objective values and full gradients are evaluated.
- Intermediate updates use only mini-batch gradients.
- The stopping criterion is checked at the initial point and after the full
  iteration budget; noisy mini-batch norms do not trigger early termination.
- Gradient evaluation counts include initial/final full gradients and each
  mini-batch gradient evaluation.
- Function evaluation counts include the initial and final objective calls.

This fixed-budget policy makes the stochastic trajectory and final diagnostics
explicit. It also means the optimizer can finish with status `max_iterations`
even if an intermediate iterate briefly had a small full gradient.

## Limitations

The variance of the mini-batch estimator depends on batch size and the data.
Adam's adaptive scaling does not remove gradient noise, and a fixed learning
rate can lead to oscillation or poor final accuracy. Repeated runs with
independent seeds are needed for meaningful stochastic benchmark comparisons.
Weight decay should be treated as an experimental parameter and not conflated
with L2 regularization.

## Tests

Unit tests cover full-batch behavior, seeded reproducibility, seed-dependent
trajectories, the first AdamW update, stationary-point handling, evaluation
counts, and parameter validation.
