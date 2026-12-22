# L-BFGS

L-BFGS (limited-memory BFGS) approximates inverse-Hessian products without
constructing or storing a dense inverse-Hessian matrix.

## Curvature history

At iteration k, define s_k = x_(k+1) - x_k and
y_k = grad f(x_(k+1)) - grad f(x_k), with rho_k = 1 / (y_k^T s_k).

Only the most recent history_size valid pairs are retained. A pair is accepted
when its curvature is positive and sufficiently large relative to
||s_k|| ||y_k||. Unreliable pairs are skipped.

## Two-loop recursion

Given the current gradient g, two passes over the stored pairs compute the
approximate inverse-Hessian product:

1. Traverse newest to oldest, subtracting y components and recording scalar
   coefficients.
2. Scale the intermediate vector by gamma I, where gamma = (s^T y)/(y^T y)
   from the newest pair. Use identity scaling when history is empty or the
   scale is invalid.
3. Traverse oldest to newest to reconstruct the product.

The search direction is the negative of this product. If it is non-finite or
not a descent direction, the history is cleared and steepest descent is used.

## Globalization and stopping

An Armijo backtracking line search starts from step length 1. The method stops
when the gradient norm is at most the configured tolerance, the iteration
limit is reached, or the line search fails. Function and gradient evaluations
are counted explicitly.

## Memory and computational cost

For dimension n and history size m, stored curvature vectors require O(mn)
memory. The two-loop recursion costs O(mn) arithmetic per iteration. Unlike
full BFGS, L-BFGS does not allocate an n-by-n inverse-Hessian approximation.

## Limitations

L-BFGS remains sensitive to line-search behavior, scaling, and nonconvex
curvature. Skipping unreliable curvature pairs avoids unstable updates but
does not guarantee convergence for arbitrary nonconvex objectives.
