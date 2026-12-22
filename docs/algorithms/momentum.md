# Heavy-Ball Momentum

## Update rule

Given a differentiable objective f and an initial point x_0, the implementation
uses the heavy-ball recurrence:

- v_(k+1) = beta v_k + grad f(x_k)
- x_(k+1) = x_k - alpha v_(k+1)
- v_0 = 0

Here alpha is the learning rate and beta is the momentum coefficient in [0, 1).
When beta = 0, the update reduces exactly to fixed-step gradient descent.

## Interpretation

The velocity accumulates past gradients. This can reduce zig-zagging in
directions with different curvature, but it does not guarantee improvement for
arbitrary learning-rate and momentum choices. Poor hyperparameters can cause
oscillation or divergence.

## Current implementation scope

- deterministic, full-gradient objective;
- fixed learning rate;
- zero initial velocity;
- Euclidean gradient-norm stopping criterion;
- function and gradient evaluation counts;
- explicit non-finite termination status.

The implementation does not yet include line search, adaptive schedules,
gradient clipping, or stochastic mini-batches.

## Verification

The unit tests check equivalence to gradient descent when beta = 0,
convergence on a positive-definite quadratic for a stable parameter choice,
rejection of invalid hyperparameters, and handling of a stationary initial
point. These tests verify implementation behavior; they are not a universal
convergence guarantee.
