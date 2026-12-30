# Eigenvalues closest to a shift

New after version 0.3.0. `eigen.near` finds the `k` eigenvalues closest to a
real number `sigma` for a real symmetric or complex Hermitian matrix or pencil
`A v = λ M v`.

```python
import numpy as np
from scipy.sparse import diags
from schurilu import eigen

A = diags(np.arange(1., 101.))
w, V = eigen.near(A, 3, 42.25)
np.testing.assert_allclose(w, [41., 42., 43.])
np.testing.assert_allclose(A @ V, V * w, atol=1e-8)
```

Eigenvalues are returned in ascending order. `eigvecs=False` leaves out the
vectors. `M` must be positive definite, and the vectors then satisfy
`Vᴴ M V = I`.

## The shift

`sigma` can lie anywhere, also on an eigenvalue. The null space of a graph
Laplacian is one example:

```python
n = 50
L = diags([-np.ones(n - 1), np.r_[1., np.full(n - 2, 2.), 1.], -np.ones(n - 1)],
          [-1, 0, 1])
r = eigen.near(L, 3, 0.)
np.testing.assert_allclose(r.eigenvalues, 2. - 2.*np.cos(np.arange(3)*np.pi/n), atol=1e-12)
```

If `A - sigma M` is singular up to rounding errors and the solves lose all
their digits, the shift moves by a small multiple of these errors.
`info["shift_solver"]["moved_by"]` reports the distance.

## Functions and your own solver

Sparse and dense matrices need one LU factorization. When `A` or `M` is a function or
a `LinearOperator`, pass a function that solves `(A - z M) x = rhs`, and for a
plain function `A` also `n`:

```python
d = np.arange(1., 101.)
r = eigen.near(lambda x: d*x, 3, 42.25, n=100, solve_shift=lambda z, rhs: rhs/(d - z))
np.testing.assert_allclose(r.eigenvalues, [41., 42., 43.])
```

Your solver needs a nonsingular shifted matrix. Each solve must reach the
relative residual `shift_tol`, by default `1e-8`, and `near` raises a
`ValueError` when one does not. The eigenvalues need more digits than that, so
`near` calls your solver up to three more times with the residual as right-hand
side until it falls below `1e-12`. A single precision LU with `shift_tol=1e-4`
gives the same eigenvalues as a double precision one.

For a complex pencil pass `hermitian=True`. The shift stays real, the
right-hand sides are complex.

## Accuracy and cost

Every returned pair satisfies `‖A x − λ M x‖ ≤ tol`. Without `tol` the limit is
`1e-8 |λ| ‖M x‖`, or `1e-12 ‖A‖ ‖x‖` for eigenvalues close to zero. The distance
`|λ - sigma|` replaces `|λ|` where it is smaller, down to `1e-12 |λ|`. `‖A‖`
stands for `‖A z‖ / ‖z‖` with a random vector `z`. Pairs above the limit are left
out with a warning, and `info["converged"]` is false.

`m` is the number of Lanczos steps between restarts, with `k <= m < n`. At most
`maxiter * m` solves are used, not counting the corrections of your own solver.
A second search with a new random vector looks for further copies of a repeated
eigenvalue and for closer eigenvalues that the first one missed.
`check_multiplicity=False` skips it and saves up to half of the solves.

| `info` entry | Meaning |
|---|---|
| `converged`, `nconv`, `tol` | Result of the residual test and the largest limit in use |
| `status` | `"converged"`, `"budget_exhausted"`, or `"residual_rejected"` when rounding errors keep a residual above its limit |
| `matvecs`, `restarts` | Products with `(A - sigma M)^-1 M` and restarts |
| `refinement_solves` | Products spent on pairs whose first residual was above the limit |
| `inverse_tol`, `inverse_scale_exponent` | Relative accuracy of the Lanczos search and the power of two that scales its products |
| `searches` | Lanczos searches. Eigenvalues much closer to `sigma` than the rest get their own |
| `shift_solver` | Method, number of solves with corrections, largest relative residual and `moved_by` |

[`eigen.eigs`](eigs.md) with `sigma` does the same for nonsymmetric matrices, and
[`eigen.extreme`](extreme.md) finds the ends of the spectrum without a
factorization.

## References

- T. Ericsson and A. Ruhe, The spectral transformation Lanczos method for the
  numerical solution of large sparse generalized symmetric eigenvalue problems,
  *Math. Comp.* 35 (1980), 1251–1268.
- K. Wu and H. Simon, Thick-restart Lanczos method for large symmetric
  eigenvalue problems, *SIAM J. Matrix Anal. Appl.* 22 (2000), 602–616.
