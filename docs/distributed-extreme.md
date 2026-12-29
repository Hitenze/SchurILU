# Extreme eigenpairs

Use `schurilu.eigen.extreme` for serial problems and
`schurilu.eigen.mpi.extreme` for operators distributed over a
[RowLayout](distributed.md). Both use thick-restart Lanczos for real
standard problems and LOBPCG for generalized, constrained, preconditioned,
block-started and complex problems. Use `which="SA"` for the smallest algebraic eigenvalues,
in ascending order, or `which="LA"` for the largest, in descending order.

```python
import numpy as np
from scipy.sparse.linalg import LinearOperator
from schurilu import eigen

d = np.r_[np.zeros(3), np.arange(1., 48.)]
A = LinearOperator((len(d), len(d)), matvec=lambda x: d*x, dtype=float)
result = eigen.extreme(A, k=3, m=15, tol=1e-9)
assert result.converged
w, V = result
np.testing.assert_allclose(w, 0., atol=1e-9)
```

Explicit dense and sparse matrices undergo symmetry and finiteness checks.
A matrix-free operator must implement a symmetric map in float64 or
a Hermitian map in complex128.
Declare `is_symmetric=False` when the map is known to be nonsymmetric.
A false declaration or a lack of symmetry can invalidate the algorithm.

For MPI use the same arguments on each rank, except that the operator
and the optional starting vector `v0` each hold local rows.

```python
import numpy as np
from schurilu import distributed as dist, eigen

rows = dist.RowLayout.from_global_size(51)
d = np.maximum(0., np.arange(rows.start, rows.stop) - 2.)
A = dist.RowOperator(rows, lambda x: d*x)
r = eigen.mpi.extreme(A, k=3, m=15, tol=1e-9)
assert r.converged
assert r.local_eigenvectors.shape == (rows.nloc, 3)
np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-9)
# Call this on every rank only if root needs a complete copy.
V_root = r.gather_vectors(root=0)
```

The MPI solver takes its communicator from `A.layout`. Random directions
derive from `seed` and global row numbers, so changing the partition does
not change them. Rounding in reductions may still change the iterations.
The tridiagonal or restart projection is solved on rank zero. Krylov
vectors and the final eigenvectors remain distributed. The MPI result
unpacks as `(eigenvalues, local_eigenvectors)`.

## Stopping and budgets for TRLan

- By default a pair needs `‖Av − λMv‖₂ <= 1e-8 |λ| ‖Mv‖₂`, or
  `1e-12 ‖A‖ ‖v‖₂` for an eigenvalue close to zero. The search estimates ‖A‖
  from its products. A positive `tol` sets an absolute limit in the
  original units and `info["tol"]` holds the largest limit in use. Both TRLan
  and LOBPCG use float64 machine epsilon when `tol=0`. `nconv` counts directly
  verified pairs. `converged` also requires that the requested search has
  completed. Always inspect `converged` and `info["reason"]`, particularly for
  a repeated eigenvalue.
- A small residual bounds the distance to some eigenvalue. With `k=1` and
  eigenvalues closer than about `1e-6` in relative terms, the result can be a
  neighbor of the extreme one. Request a few more pairs or a smaller `tol`.
- The product budget is `m * maxiter`, including independent searches for
  missed directions, plus `k` for the final direct residuals.
  `info["ritz_converged"]` records how many leading Ritz pairs passed the
  inner solver's test.
- `check_multiplicity=True` requests the probabilistic check in
  [TRLan](eigen.md). Disable this option for a residual-only search.
  Direct residuals alone cannot certify that the returned spectrum contains
  every wanted direction of a repeated eigenspace.
- By default `m` is `max(2*k, min(20, n//2))` capped at `n-1` for `k<n`.
  It bounds the new Lanczos steps in each cycle. For short cycles the
  basis grows across cycles until it can hold the requested vectors and
  an expansion direction, plus a guard when checking multiplicity.
  Except for a scalar operator, `k == n` or `m >= n` requires
  `allow_dense=True`. The dense path uses quadratic storage on every
  rank. The iterative path stores local rows of the basis and a replicated
  projection. Large values of `k` or `m` can also make this storage quadratic.

## Hermitian pencils, constraints and preconditioning

LOBPCG solves `A X = M X Λ` with Hermitian `A` and a positive definite
Hermitian mass matrix `M`. Omit `M` for the identity. The solver forms
the small Rayleigh–Ritz pencil using conjugate inner products and
returns `M`-orthonormal vectors. Supply a preconditioner as an inverse
action on residuals, using a matrix, `matvec`, `solve` or a callable.
Declare `accepts_blocks=True` to have `solve` accept a residual block
of shape `(n, active)` including the one-column case.

```python
import numpy as np
import scipy.sparse as sp
from schurilu import eigen

# Exclude the nullspace and compute the double eigenvalue at one.
mass = np.geomspace(1., 1.e6, 18)
M = sp.diags(mass)
d = np.r_[0., 1., 1., np.arange(3., 18.)]
A = sp.diags(mass*d)
fixed = np.eye(len(d))[:, 0]
r = eigen.extreme(A, 2, M=M, constraints=fixed,
                  preconditioner=lambda v: v/mass, maxiter=150)
assert r.converged
w, X = r
np.testing.assert_allclose(w, 1.)
np.testing.assert_allclose(X.conj().T @ (M @ X), np.eye(2), atol=1e-11)
```

In MPI, pass `A` and `M` on compatible row layouts, local rows of
`v0` and `constraints`, and a preconditioner acting on local rows.
A plain local matrix or solve callback applies a block Jacobi step.
A row operator can exchange remote data. Only small projected matrices,
factorizations and decisions on ranks and active columns are replicated.
For a real operator and complex input, the driver applies the operator
separately to real and imaginary parts.

- Select `method="lobpcg"` explicitly for a real standard problem.
  LOBPCG accepts up to `k` initial columns. It scales each column
  independently, drops dependent columns and fills missing directions
  with seeded random vectors. With `check_multiplicity=True` and a start of
  rank `r`, the first `k+r` pairs must converge as far as the space permits.
  The supplied columns can be exact eigenvectors away from the wanted end,
  and these extra pairs keep the search going.
- With a mass matrix the default test also needs
  `|vᴴr| <= max(1e-8 |λ|, 1e-12 θ) ‖v‖_M` for `v = D⁻¹r`, where `r` is the
  residual, `D` the diagonal of `M` and `θ` the largest Ritz value in magnitude.
  The 2-norm alone hides errors in the light entries of an `M` with very
  uneven masses. Without a preconditioner the search directions are `D⁻¹r`.
  A few products estimate `D` for a matrix-free `M`. An explicit `tol` only
  tests `‖r‖₂`, so scale such a problem or keep the default.
- Constraints define an excluded subspace in the `M` inner product.
  Supply a known invariant subspace for deflation. Dependent columns count
  once in `info["constraint_rank"]`. A general constraint
  can yield stationary vectors only for the projected problem. In that
  case `info["reason"]` is `"projected_only"`, `converged` is false and
  `info["projected_residuals"]` gives the constrained residuals.
- `maxiter` bounds subspace updates. Zero requests the initial projection.
  Converged columns add no search directions and are only updated in every
  20th step. The solver verifies `residuals` with fresh products using
  `‖A x − λ M x‖₂`. The counters `matvecs`, `info["mass_products"]` and
  `info["preconditioner_products"]` count individual columns.
- The trial space can grow to three times the working block width.
  `m` and `tr_factor` only apply to TRLan. For an explicit mass matrix
  with at most 200 rows a dense Cholesky check runs at setup. On larger
  or matrix-free problems the positivity tests only cover encountered
  directions. The driver rejects non-Hermitian projected operators and
  checks the returned metric with fresh products. The largest entry of
  `Xᴴ M X − I` and of the products with the constraints appears in
  `info["orthogonality_error"]`.
  Matrix-free checks cannot certify the operator on unvisited directions.
  Supply a positive definite metric even when no error is raised.
  A singular preconditioner can stall the search and produce
  `info["reason"] == "rank_deficient"`.

The implementation follows the locally optimal block method in
[A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001)](https://doi.org/10.1137/S1064827500366124).
