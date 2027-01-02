# Extreme eigenpairs

New after version 0.3.0. `schurilu.eigen.extreme` computes the smallest or
largest eigenvalues of a symmetric or Hermitian operator and their
eigenvectors. It uses thick-restart Lanczos (TRLan) for real standard
problems and LOBPCG for generalized, constrained, preconditioned,
block-started and complex problems. Use `which="SA"` for the smallest
algebraic eigenvalues, in ascending order, or `which="LA"` for the largest,
in descending order.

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

## Stopping and budgets for TRLan

- By default `‖Av − λMv‖₂` must be at most `1e-8 |λ| ‖Mv‖₂` or
  `1e-14 ‖A‖ ‖v‖₂`, whichever is larger. The search estimates ‖A‖ from its
  products. Eigenvalues that lie close together far from zero need a smaller
  limit. There the range `w` of the computed Ritz values replaces `|λ|`, and the
  second limit is at most `1e-4 w ‖Mv‖₂` or `10 eps ‖A‖ ‖v‖₂`, whichever is
  larger. Subtract a common offset from `A` if these rounding errors are too large.
- Products with larger rounding errors, such as `L⁻¹KL⁻ᴴv` or those of an
  ill-conditioned `M`, can keep a residual above its limit. The search then
  measures the rounding error of a product. A pair counts as converged once its
  residual no longer falls and is within 30 of these errors, but at most
  `1e-12 |λ| ‖Mv‖₂`, `1e-14 ‖A‖ ‖v‖₂` or `1e-8 w ‖Mv‖₂`, whichever is largest.
  An `A` with an iterative solver inside may stay above that. Pass a `tol` that
  its accuracy allows.
- A positive `tol` sets an absolute limit in the original units and
  `info["tol"]` holds the largest limit in use. Both TRLan and LOBPCG use float64 machine epsilon when `tol=0`. `nconv` counts directly
  verified pairs. `converged` also requires that the requested search has
  completed. Always inspect `converged` and `info["reason"]`, particularly for
  a repeated eigenvalue.
- A small residual bounds the distance to some eigenvalue. With `k=1` and
  eigenvalues closer than about `1e-6` in relative terms, the result can be a
  neighbor of the extreme one. Request a few more pairs or a smaller `tol`.
- The product budget is `m * maxiter`, including independent searches for
  missed directions, plus `k` for the final direct residuals, and three more for
  a dense solve that measures rounding errors.
  `info["ritz_converged"]` records how many leading Ritz pairs passed the
  inner solver's test.
- A single starting vector may see only one direction of a repeated
  eigenspace. With `check_multiplicity=True` TRLan searches for missed
  directions from a fresh random start when it computes several pairs or
  is given `v0`, and repeats the search if the leading eigenvalues change.
  The check is probabilistic and costs extra products. Set it to `False` for
  a residual-only search.
- By default `m` is `max(2*k, min(20, n//2))` capped at `n-1` for `k<n`.
  It bounds the new Lanczos steps in each cycle. For short cycles the
  basis grows across cycles until it can hold the requested vectors and
  an expansion direction, plus a guard when checking multiplicity.
  Except for a scalar operator, `k == n` or `m >= n` requires
  `allow_dense=True`, because it forms the operator as a dense matrix.

`eigen.trlan(matvec, n, nev)` is the method itself, for a function that
applies a real symmetric operator. It takes `rng` instead of `seed` and
returns a `TRLanResult` with the same checked `residuals`, `nconv` and
`converged`. For `m >= n` it forms the dense matrix without asking.

```python
r = eigen.trlan(lambda x: d*x, len(d), nev=3, which="LA", m=15)
assert r.converged
np.testing.assert_allclose(r.eigenvalues, [47., 46., 45.])
```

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
  `|vᴴr| <= max(1e-8 |λ|, 1e-14 θ) ‖v‖_M`, with the same changes for close eigenvalues, for `v = D⁻¹r`, where `r` is the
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

## Distributed matrices

`extreme` also takes a [distributed matrix](distributed.md). Call it on all processes:

```python
# mpiexec -n 4 python example.py
from scipy import sparse
from schurilu import distributed as dist, eigen

T = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(30, 30))
K = sparse.kronsum(T, T).tocsr()
rows = dist.RowLayout.from_global_size(900)
A = dist.matrix(K[rows.rows], layout=rows)
r = eigen.extreme(A, k=4)
assert r.converged and r.eigenvectors.shape == (rows.nloc, 4)
V = rows.gather(r.eigenvectors)    # all rows on process 0, None on the others
```

`v0`, `constraints` and the eigenvectors hold the rows of each process. `M` is a distributed
matrix with the same rows, and a [distributed preconditioner](distributed-preconditioners.md)
or a function of the local rows can serve as `preconditioner`. The matrix takes NumPy vectors,
so a matrix on a GPU is not accepted. Random directions do not depend on the number of
processes. With `allow_dense=True` every process stores the dense matrix.

The implementation follows the locally optimal block method in
[A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001)](https://doi.org/10.1137/S1064827500366124),
TRLan the one in
[K. Wu and H. Simon, SIAM J. Matrix Anal. Appl. 22 (2000)](https://doi.org/10.1137/S0895479898334605).
