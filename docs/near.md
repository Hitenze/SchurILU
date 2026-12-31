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

If `A - sigma M` is singular up to rounding errors, `near` adds two rounding
errors of each row to its diagonal before the factorization. The returned pairs
are still tested with `A` itself. `info["shift_solver"]["moved_by"]` reports how
far this moves the eigenvalues in the search. Next to very stiff parts that can
exceed the gaps between the closest eigenvalues, also when `A - sigma M` is not
singular. `near` then computes up to 31 more pairs to find out which ones are the
closest, and corrects the result by two steps with `A` if it has changed the
diagonal. When the stiffness differs by `1e7` or more this can take up to 3 times
the solves, and up to 12 times from `1e13` on. If the order stays open within the
rounding errors of `A`, `info["converged"]` is false. That also happens for a
shift whose distance from the spectrum is more than about `1e10` times the width of the
spectrum, because all eigenvalues are then at the same distance up to rounding
errors, and for masses that differ by more than about `1e290`. Farther than about `1e7` times the width the search needs more digits and up to
10 times the solves. For the ends of the spectrum use
[`eigen.extreme`](extreme.md) instead of a far shift.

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
`ValueError` when one does not. Close to an eigenvalue, where the solution is
large, a residual of the size of the rounding errors is enough. The eigenvalues
need more digits than that, so `near` calls your solver up to three more times
with the residual as right-hand side until it falls below `1e-12`. A single
precision LU with `shift_tol=1e-4` gives the same eigenvalues as a double
precision one.

When `A` or `M` is a function, `near` cannot tell how rounding errors in its rows
move the eigenvalues. Next to unconnected parts that are about `1e13` times
stiffer a closer eigenvalue can then be missing from the result without a
warning. Sparse and dense matrices get the test of the order described above also
with your own solver.

For a complex pencil pass `hermitian=True`. The shift stays real, the
right-hand sides are complex.

## Accuracy and cost

Every returned pair satisfies `‖A x − λ M x‖ ≤ tol`. Without `tol` the limit is
`1e-8 |λ| ‖M x‖`. For eigenvalues close to zero it is `1e-12` times the larger
of `‖|A| |x|‖` and `|sigma| ‖|M| |x|‖`, where `|A|`, `|M|` and `|x|` hold
absolute values. A few huge entries of `A` do not loosen this limit for
eigenvectors that are small there. When more than half of the rows are huge, they
do, because the rounding errors in these rows can be as large. For sparse and dense
matrices a second test therefore divides each entry of the residual by the size of its
row, and the result must stay below `1e-4`. From a stiffness of about `1e12` on it
also leaves out pairs that are right to a few digits. The distance
`|λ - sigma|` or the width of the spectrum replaces `|λ|` where it is smaller, down to
`1e-12 |λ|`, and the second limit stays below `1e-6` times that width, or ten rounding
errors if they are larger. The width is estimated with one random vector. Pairs above a
limit are left out with a warning, and `info["converged"]` is false.

`m` is the number of Lanczos steps between restarts, with `k <= m < n`. At most
`maxiter * m` solves are used, not counting the corrections of your own solver
and a few that test the factorization.
A second search with a new random vector looks for further copies of a repeated
eigenvalue and for closer eigenvalues that the first one missed.
`check_multiplicity=False` skips it and saves up to half of the solves.

| `info` entry | Meaning |
|---|---|
| `converged`, `nconv`, `tol` | Result of the residual test and the largest limit in use |
| `status` | `"converged"`, `"budget_exhausted"`, `"residual_rejected"` when rounding errors keep a residual above its limit, or `"order_open"` when rounding errors leave open which eigenvalues are the closest |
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
