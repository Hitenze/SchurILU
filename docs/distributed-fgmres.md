# FGMRES over distributed rows

`si.fgmres`, `si.fgmrez` and `si.solve` take a [`RowOperator`](distributed.md)
with the same call as a matrix on one process. Every rank passes its rows of `b`
and `x0` and gets its rows of `x`. `info` is the same on all ranks.

```python
import numpy as np
import schurilu as si
from schurilu import distributed as dist
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
rows = dist.RowLayout.from_global_size(A.shape[0])
op = dist.RowOperator.from_local_matrix(rows, A[rows.rows])
M = si.ilut(A[rows.rows][:, rows.rows], droptol=1e-2, lfil=10)
b = rows.random(seed=0)
x, info = si.fgmres(op, b, M=M, tol=1e-8, restart=30)
assert info == 0 and rows.norm(b - op @ x) <= 1e-8 * rows.norm(b)
```

`M` above factors the diagonal block of each rank, which gives block Jacobi. Any
function or `solve` method that maps local rows to local rows can be `M`. One
with a `layout` may communicate, and must then do so on all ranks.

`si.pcg` takes a `RowOperator` too and calls
[`distributed.pcg`](distributed-pcg.md).

## Iteration

Tolerances, `maxiter`, `restart`, `info` and the callback have the meaning of the
serial solver, and with the same `M` the iteration counts are the same up to
rounding. `info=0` requires the recomputed residual to meet the tolerance.

The new vector is orthogonalized twice by classical Gram-Schmidt. All inner
products of a pass share one global sum, so a step takes two sums, or three if
the second pass still removes much of the vector. The serial solver uses
modified Gram-Schmidt, which would need one sum per basis vector. The projected
problem is solved in double precision on every rank.

An exception in `M` on one rank travels with the next sum, and all ranks raise an
exception of the same type, as described for [collective calls](distributed.md#collective-calls).

## Several right-hand sides

For `b` of shape `(n_local, k)` each column has its own recurrence and takes the
steps of a separate solve. The columns share the products and the global sums, so
the number of sums per step does not grow with `k`. `M` gets the columns as one
block if it has `accepts_blocks = True` or is a SchurILU factor.

`method="auto"` and `method="pseudo"` select this solver. `method="block"` and
the options `block_size` and `deflation` raise `NotImplementedError` for two or
more columns.
