# General eigenproblems with Krylov–Schur

Use `eigen.eigs` for a square, possibly nonsymmetric matrix or linear
operator. Use `eigen.mpi.eigs` for a [row-distributed operator](distributed.md).
Both drivers use restarted Arnoldi with an ordered Schur decomposition of
the small projected problem. The `schurilu.arnoldi` routine used in GeMSLR
keeps its existing interface.

```python
import numpy as np
import scipy.sparse as sp
from schurilu import eigen

A = sp.block_diag((np.array([[3., -8.], [6., 3.]]),
                   sp.diags(np.linspace(-1., 2., 100))), format="csr")
r = eigen.eigs(A, k=1, left=True, tol=1e-9)
assert r.converged
w, X = r
assert len(w) == 2  # the leading conjugate pair
np.testing.assert_allclose(A @ X, X*w, atol=1e-9)
Y = r.left_eigenvectors
np.testing.assert_allclose(A.T @ Y, Y*w.conj(), atol=1e-9)
Q = r.schur_vectors
np.testing.assert_allclose(A @ Q, Q @ r.info["schur_form"], atol=1e-9)
```

## Ordering and workspace

| `which` | Selection |
|---|---|
| `LM` or `SM` | Largest or smallest magnitude |
| `LR` or `SR` | Largest or smallest real part |
| `LI` or `SI` | Largest or smallest imaginary part. Real arithmetic uses the absolute imaginary part and offers `SI` only with `m=n` |

The driver accepts upper- and lowercase codes. A real operator with a
real starting vector and real or absent shift uses
real arithmetic in the iteration. Reordering preserves both members of a
complex conjugate pair. The solver returns `k+1` pairs when a two-by-two
block crosses the cutoff. Complex input, start or shift uses a complex
Schur form with individually ordered eigenvalues.

For matrix-free products, implement `matvec(x)` or `A @ x` for one
vector. Add `matmat(X)` for a block action. An operator with only `@`
can declare `accepts_blocks=True` to receive two-dimensional arrays.

The driver uses LAPACK `trexc` where SciPy provides the wrapper. Older
versions including SciPy 1.6 use sorted Schur decompositions of adjacent
blocks of order at most four. Both paths transform the Schur vectors
and apply the same checks on the original eigenproblem.

`m` bounds the subspace dimension. It defaults to `min(n, max(24, 3*k+4))`
and must be at least `min(n, k+2)`. Each rank holds `O(n_local m)` vector
entries and `O(m²)` small dense workspace. The full basis at `m=n`
has quadratic cost and still obtains the operator only through products.
Requesting `k=n` for `n>1` requires `allow_dense=True`.

Every restarted search uses `k` independent Arnoldi chains to help resolve
repeated eigenspaces. A supplied `v0` adds one chain. Narrow workspaces
carry unused residual directions into later cycles. `info["block_width"]`
reports the chain count. Numerical breakdowns trigger fresh random
directions and are counted in `info["breakdowns"]`.

An exact initial eigenvector can obscure a more extreme eigenvalue.
When a restarted search with `v0` passes all residual checks in the first
cycle or after a breakdown, the solver repeats the search with random
starts within the remaining budget. `info["start_recheck"]` records
whether this happened. With no cycles left, the driver reports
`start_unverified`. No residual test can certify spectral completeness.
For clusters, compare subspaces across seeds or larger workspaces.

## Left vectors and diagnostics

`left=True` runs an independent search on the adjoint. Schur ordering
targets the conjugates of converged right Ritz values to resolve ties,
including in shifted searches. The driver then matches the two lists
one-to-one and checks the left residuals against the conjugates of the
right Ritz values. Matrix-free operators provide `H` or
`rmatvec`. For a simple eigenvalue the condition estimate is
`1 / |yᴴ x|` for unit left and right eigenvectors. This estimate depends
on the choice of basis in a repeated eigenspace. Near a defective matrix,
eigenvectors can be nearly parallel even with small residuals. Inspect the
orthonormal `schur_vectors`, the reduced `info["schur_form"]` and the
column norms `info["schur_residuals"]` of `A Q - Q T`.

`maxiter` bounds cycles per side. The `info` fields `right_steps` and
`left_steps` count Arnoldi products or inverse solves and each obeys
`arnoldi_budget_per_side = m * maxiter`. `matvecs` includes additional
verification products and counts real and imaginary calls separately for
a real black box.

The default residual limit is `1e-8 |λ|`, or `1e-14 ‖A‖` (`1e-12 ‖A‖`
with `sigma`) for an eigenvalue
close to zero, with ‖A‖ estimated from the products of the search. A given
`tol` is an absolute limit. `info["tol"]` holds the largest limit in use.
`info["verified_residuals"]` counts pairs with all requested eigenvector
residuals within it. `nconv` caps that count at the estimated
numerical rank of each requested eigenvector matrix. For this diagnostic
the driver discards singular values at or below `4 * sqrt(eps)` times
the largest. `info` reports `eigenvector_rank` and `eigenvector_condition`
for the right basis and the same fields prefixed by `left_` on request.
The rank test can flag a very ill-conditioned diagonalizable matrix.
`ill_conditioned_eigenvectors` means the residuals pass but the vectors
are nearly dependent. `converged` also requires Schur residuals
within that limit and `schur_orthogonality_error` at most `1e-8` (largest entry
of `QᴴQ - I` in magnitude). On an unfinished search inspect `info["reason"]`
and the true residual arrays. Interior values can be slow to resolve
with `SM`.

Small residuals do not show that the pairs are the requested ones. After the
first search the driver keeps the selection and repeats the search in its
complement from new random directions. It also resolves the next Ritz value
up to its distance from the selection. `selection_unverified` means that
`maxiter` ended this check. The check is probabilistic for matrices with
very ill-conditioned eigenvectors. Do not set `m` much below its default there.

The eigenvalues of a real matrix with the smallest absolute imaginary part lie
inside the spectrum, where a converged pair does not rule out a better one.
Use `sigma` for a target, or convert the matrix to complex to select the most
negative imaginary parts with `SI`.

## Shifted search

Set `sigma` and keep `which="LM"` to find the eigenvalues nearest a real
or complex target. Dense and sparse explicit matrices use a reusable LU
factorization of `A - sigma I`, including its adjoint solve when requested.
A shift on an eigenvalue can be singular. Matrix-free and distributed
problems require `solve_shift(z, b)` solving `(A - zI)x = b`. A requested
left search with custom solves also needs `solve_adjoint_shift(z, b)`
for `(Aᴴ - zI)x = b`, called with `z=conj(sigma)`. Both callbacks receive
a one-dimensional vector and return a vector of identical shape.

Each shifted solve must meet `shift_tol` on the relative residual of the
linear system. The driver extracts eigenpairs from the original operator
on the selected subspace. `info` includes `shift_solves`, `factorizations`
and `shift_max_relative_residual`. The factorization count covers built-in
LU calls. External callbacks manage their own factor reuse.

## Local rows with MPI

All ranks use the same options, including `seed`. Only local rows of
`v0`, the matrix action and both sides of a shifted solve are needed.

```python
import numpy as np
from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

rows = RowLayout.from_global_size(50)
d = np.arange(rows.start, rows.stop) + 0.2j
A = RowOperator(rows, lambda x: d*x, rmatvec=lambda x: d.conj()*x, dtype=complex)
r = eigen.mpi.eigs(A, 2, sigma=4.3+0.1j, left=True,
                   solve_shift=lambda z, b: b/(d-z),
                   solve_adjoint_shift=lambda z, b: b/(d.conj()-z))
assert r.converged
assert r.local_eigenvectors.shape == (rows.nloc, 2)
np.testing.assert_allclose(r.eigenvalues, [4.+0.2j, 5.+0.2j])
X_on_root = r.gather_vectors(root=0)
```

`local_schur_vectors` and `local_left_eigenvectors` follow the same row
layout. When needed, call `gather_schur_vectors` or `gather_left_vectors`
collectively. The driver accepts standard square problems in float64 or
complex128. General singular matrix pencils and infinite eigenvalues are
outside this interface.

The restart follows [G. W. Stewart, SIAM J. Matrix Anal. Appl. 23
(2002)](https://doi.org/10.1137/S0895479800371529).
