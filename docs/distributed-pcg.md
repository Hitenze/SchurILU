# PCG over distributed rows

Use `schurilu.distributed.pcg` with a Hermitian positive definite operator
and its [row layout](distributed.md). Supply only the local rows of the
right-hand sides and initial guesses. Each rank gets the corresponding rows
of the solution and identical status codes.

```python
import numpy as np
from schurilu import distributed as dist

rows = dist.RowLayout.from_global_size(101)
d = np.arange(rows.start, rows.stop) + 1.
A = dist.RowOperator(rows, lambda v: d*v, matmat=lambda X: d[:, None]*X)
B = rows.random(seed=4, columns=3)
history = []
X, info = dist.pcg(A, B, M=lambda v: v/d, method="pseudo",
                   tol=1e-10, callback=history.append)
assert np.all(info == 0)
assert np.max(rows.column_norms(A @ X - B)) < 1e-10
```

For a vector or a one-column input the solver returns a vector and an
integer status. For a block each column has its own status. A zero status
requires that the recomputed norm of `b - A @ x` is at most
`max(atol, tol * norm(b))`. `atol` defaults to zero. For a zero right-hand
side with a nonzero initial guess, set `atol` or start from zero, since
`tol` alone asks for an exact solution. Both tolerances may be
a real scalar or one real value per right-hand side. A positive status
is the iteration count at the limit, or one for an unsolved initial guess
with `maxiter=0`.
A negative status `-i` signals breakdown at iteration `i`, for example
nonpositive curvature or an update outside the range of the solution
dtype. A failed update leaves the last finite iterate in place on every
rank. Other columns continue independently.

Each iteration uses collective reductions for inner products and stopping
criteria. Callbacks run on every rank after each iteration and receive a
scalar or an array of global residual norms, keeping the final values for
finished columns. Recurrence norms are used between direct residual checks.

In single precision, the direct check multiplies the local rows of
`dist.matrix` and `RowOperator.from_local_matrix` in double precision, as
the serial solver does. The products of your own callback are rounded to the
dtype of the operator. With a single-precision callback the residual is only
known up to this rounding, so choose `tol` well above
`eps * norm(A) * norm(x) / norm(b)`.

Explicit rows with entries near the smallest or largest floating point
numbers are scaled by a power of two during the iteration.
A callback has to return products within the range of its dtype.

## Choosing a block method

- `method="auto"` uses a scalar recurrence for one right-hand side and
  true block CG for two or more columns. This follows the serial PCG API.
- `method="block"` shares a search space among active right-hand sides.
  A rank-revealing factorization removes dependent directions. All columns receive the Galerkin update, including
  exact duplicates. The driver checks converged columns against the
  original system and removes verified solutions immediately.
- `method="pseudo"` batches products with active columns and keeps the
  Krylov recurrences independent. Use this mode when individual scalar
  iteration histories matter, including for PCG snapshots.

Set `block_size` to limit the width of each true block. The default is 8.
After initial convergence checks the driver divides the active columns
into balanced groups up to this width. Groups run in sequence. Each group
gets its own `maxiter` budget and invokes the callback after each iteration.
The callback always receives one residual norm per original column, even
for groups that have already finished or have yet to start. With
`method="pseudo"`, a `block_size` argument is invalid.

For true block CG, direct residual checks apply the operator to contiguous
slices of the original block up to `block_size` columns wide. A slice can
include columns already solved. This preserves the product width when
remaining columns are checked. Rounding errors in a single vector
product can differ from those in the block action, especially in FP32.

```python
shared = []
X, info = dist.pcg(A, B, method="block", block_size=3, tol=1e-9,
                   callback=shared.append)
assert np.all(info == 0)
assert np.all(rows.column_norms(B - A @ X) <= 1e-9*rows.column_norms(B))
```

The true block recurrence is the one of the serial solver, Dubrulle's
DR-BCG. It replaces the residual block by an orthonormal basis in the inner
product of the preconditioner, so it keeps its short iteration counts for
ill-conditioned matrices and nearly dependent residuals. Small matrices are
factored on rank zero and broadcast. Residual columns are scaled
independently, and inner products accumulate in double precision. A
column that fails its convergence check stays in the block until the other
columns are done. The block then restarts from the true residuals. For
independent PCG only the affected recurrence restarts. If the matrix or the
preconditioner is not positive definite on the block, the remaining columns
switch to independent recurrences with the remaining budget. This isolates
failing columns. If the matrix is singular and a column is outside its range, the
residual of this column grows until rounding errors would spoil the others. The
column then leaves the block and iterates alone after the others are done, with
further calls of the callback.

## Preconditioners and execution

A preconditioner should apply its approximate inverse via `solve` and can
declare `accepts_blocks=True` to process several columns at once. Supply a
fixed positive definite Hermitian preconditioner. A
rank-local function can apply, for example, a block Jacobi preconditioner,
and [`dist.block_jacobi`](distributed-preconditioners.md) builds one from a
SchurILU factorization.
Preconditioners with global coupling must perform the required exchanges
and use the same layout as the operator. A preconditioner declaring a
`shape` must be square, with the global dimension for a distributed
`layout` or the local dimension for a rank-local preconditioner.

If the operator takes tensors on a PyTorch device, so do `pcg` and `M`, and
`"auto"` and `"pseudo"` both run independent recurrences there. `"block"`,
`pcg_snapshots` and `lanczos_tridiagonal` need an operator on NumPy arrays and
raise `NotImplementedError` for one on a device. The optional `backend`
argument selects the usual SchurILU backend context for local operations.
All ranks must agree on options, including callback presence and whether
a preconditioner supports blocks. Exceptions in local callbacks propagate
collectively. Callbacks that communicate internally must also follow the
collective rules in the row-layout guide.
