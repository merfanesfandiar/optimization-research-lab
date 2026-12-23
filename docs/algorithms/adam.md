# Adam and AdamW

## Scope

The deterministic implementations use the full objective gradient at every
iteration. They are intended for controlled comparisons with first-order
methods such as gradient descent and momentum.

## Adam

Adam maintains exponential moving averages of the gradient and its elementwise
square:

\[
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,
\qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2.
\]

The initial moments are zero, so Adam applies bias correction:

\[
\widehat m_t = \frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t = \frac{v_t}{1-\beta_2^t}.
\]

The parameter update is

\[
x_{t+1} = x_t -
\alpha\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\]

The square, square root, and division are elementwise. The implementation uses
the Euclidean norm of the full gradient for its stopping criterion.

## AdamW

AdamW uses the same moment estimates but applies decoupled weight decay:

\[
x_{t+1} = (1-\alpha\lambda)x_t -
\alpha\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\]

Weight decay is therefore not folded into the gradient supplied to Adam. The
plain `Adam` class has no weight-decay parameter; use `AdamW` when decoupled
weight decay is intended.

## Implementation and diagnostics

- Moment vectors start at zero and bias correction uses the one-based iteration.
- Every iteration evaluates the objective and full gradient at the new point.
- Function and gradient evaluation counts include the initial diagnostic.
- Stopping is based on the full-gradient norm, not parameter displacement.
- Non-finite iterates or diagnostics return the `non_finite` status.
- The algorithms do not use line search or automatic learning-rate adaptation.

## Limitations

A fixed learning rate can be sensitive to scaling and conditioning. Adam's
adaptive coordinate-wise scaling does not guarantee fast convergence on every
smooth objective, and the default parameters are not universally optimal.
Weight decay changes the optimization problem and should be treated as an
experimental factor rather than a harmless implementation detail.

## Tests

Unit tests check the bias-corrected first update, decoupled AdamW weight decay,
stationary-point handling, objective reduction, evaluation counts, and invalid
parameter rejection.
