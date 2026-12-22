# Stochastic Gradient Descent

The SGD implementation operates on finite-sum objectives

f(x) = (1/N) sum_i loss_i(x).

The objective implements the `FiniteSumObjective` protocol: `sample_count`
reports N and `sample_gradient(x, indices)` returns the arithmetic mean
gradient over the selected indices.

## Update

At each iteration, a mini-batch B_k is sampled uniformly without replacement
from the N examples. The update is

x_(k+1) = x_k - eta * (1/|B_k|) sum_(i in B_k) grad loss_i(x_k).

Uniform mini-batch sampling makes the batch gradient an unbiased estimator
of the full finite-sum gradient. Sampling uses NumPy's `default_rng(seed)`
so runs can be reproduced.

## Diagnostics and stopping

The implementation evaluates the full objective and full gradient at the
initial point and after the final update. The returned objective value and
gradient norm therefore describe the actual finite-sum objective, not the
last noisy mini-batch. The tolerance is checked at the initial and final
points; this fixed-iteration baseline does not stop early based on noisy
mini-batch norms.

`gradient_evaluations` counts both mini-batch gradient calls and full
gradient calls. `function_evaluations` counts full objective evaluations.

## Batch size

- batch_size = 1 gives sample-wise SGD.
- 1 < batch_size < N gives mini-batch SGD.
- batch_size = N gives full-batch gradient descent updates.

## Limitations

This baseline uses a fixed learning rate and a fixed number of updates.
Convergence depends on objective properties, learning rate, and sampling
variance. Learning-rate schedules and momentum variants are separate
extensions and should be compared experimentally rather than silently mixed
into this baseline.
