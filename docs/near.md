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

If the LU factorization of `A - sigma M` breaks down there, the shift moves by
a few rounding errors. `info["shift_solver"]["moved_by"]` reports the distance.

## Functions and your own solver

Sparse and dense matrices need one sparse LU. When `A` or `M` is a function or
a `LinearOperator`, pass a function that solves `(A - z M) x = rhs`, and for a
plain function `A` also `n`:

```python
d = np.arange(1., 101.)
r = eigen.near(lambda x: d*x, 3, 42.25, n=100, solve_shift=lambda z, rhs: rhs/(d - z))
np.testing.assert_allclose(r.eigenvalues, [41., 42., 43.])
```

Your solver needs a nonsingular shifted matrix. Each solve must reach the
relative residual `shift_tol`, by default `1e-8`, and `near` raises a
`ValueError` when one does not. Close to an eigenvalue the solution is large,
and a sparse LU may leave a residual of the size of its rounding errors.

For a complex pencil pass `hermitian=True`. The shift stays real, the
right-hand sides are complex.

## Accuracy and cost

Every returned pair satisfies `‖A x − λ M x‖ ≤ tol`. Without `tol` the limit is
`1e-8 |λ| ‖M x‖`, or `1e-12 ‖A‖ ‖x‖` for eigenvalues close to zero. The distance
`|λ - sigma|` replaces `|λ|` where it is smaller, down to `1e-12 |λ|`. Pairs
above the limit are left out with a warning, and `info["converged"]` is false.

`m` is the number of Lanczos steps between restarts, with `k <= m < n`. At most
`maxiter * m` solves are used. A second search with a new random vector looks
for further copies of a repeated eigenvalue. `check_multiplicity=False` skips
it and saves about half of the solves.

| `info` entry | Meaning |
|---|---|
| `converged`, `nconv`, `tol` | Result of the residual test and the largest limit in use |
| `matvecs`, `restarts` | Solves and restarts |
| `searches` | Lanczos searches. Eigenvalues much closer to `sigma` than the rest get their own |
| `shift_solver` | Method, number of solves, largest relative residual and `moved_by` |

[`eigen.eigs`](eigs.md) with `sigma` does the same for nonsymmetric matrices, and
[`eigen.extreme`](extreme.md) finds the ends of the spectrum without a
factorization.

## References

- T. Ericsson and A. Ruhe, The spectral transformation Lanczos method for the
  numerical solution of large sparse generalized symmetric eigenvalue problems,
  *Math. Comp.* 35 (1980), 1251–1268.
- K. Wu and H. Simon, Thick-restart Lanczos method for large symmetric
  eigenvalue problems, *SIAM J. Matrix Anal. Appl.* 22 (2000), 602–616.
