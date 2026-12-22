# BFGS

BFGS is a quasi-Newton method. It builds an approximation to the inverse
Hessian using successive displacements and gradient differences, rather than
evaluating the Hessian explicitly.

Let s_k = x_{k+1} - x_k and y_k = grad f(x_{k+1}) - grad f(x_k).
With rho_k = 1 / (y_k^T s_k), the inverse-Hessian update is

H_{k+1} = (I - rho_k s_k y_k^T) H_k
          (I - rho_k y_k s_k^T) + rho_k s_k s_k^T.

The implementation initializes H_0 to the identity and uses p_k = -H_k grad f(x_k).
An Armijo backtracking line search chooses the step length.

The update is applied only when the curvature condition is sufficiently
positive. If the curvature information is unreliable, the update is skipped
and the inverse-Hessian approximation is reset to identity. A non-descent or
non-finite direction also triggers an identity reset and steepest-descent
fallback.

## Diagnostics and limitations

Function and gradient evaluations are counted. The method does not compute
the true Hessian. Armijo backtracking provides sufficient decrease but is
not a strong-Wolfe line search. BFGS is not guaranteed to converge globally
for arbitrary nonconvex objectives.
