# FGMRES over distributed rows

`si.fgmres`, `si.fgmrez` and `si.solve` take a [distributed matrix](distributed.md)
or another `RowOperator` with the same call as a matrix on one process. Every rank passes its rows of `b`
and `x0` and gets its rows of `x`. `info` is the same on all ranks.

```python
import numpy as np
import schurilu as si
from schurilu import distributed as dist
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
rows = dist.RowLayout.from_global_size(A.shape[0])
op = dist.matrix(A[rows.rows])
M = si.ilut(op.diag, droptol=1e-2, lfil=10)
b = rows.random(seed=0)
x, info = si.fgmres(op, b, M=M, tol=1e-8, restart=30)
assert info == 0 and rows.norm(b - op @ x) <= 1e-8 * rows.norm(b)
```

`M` above factors `diag`, the diagonal block of each rank, which gives block Jacobi. Any
function or `solve` method that maps local rows to local rows can be `M`. One
with a `layout` may communicate, and must then do so on all ranks.
`dist.block_jacobi`, `dist.ras` and `dist.schur` build such
[preconditioners](distributed-preconditioners.md) from the SchurILU factorizations.

`si.pcg` takes a `RowOperator` too and calls
[`distributed.pcg`](distributed-pcg.md).

With a matrix on a PyTorch device, `b`, `x0`, `x` and the vectors of `M` are
tensors on this device, see [Tensors](usage.md#tensors).

## Iteration

Tolerances, `maxiter`, `restart`, `info` and the callback have the meaning of the
serial solver, and with the same `M` the iteration counts are the same up to
rounding. `info=0` requires the recomputed residual to meet the tolerance.

The new vector is orthogonalized twice by classical Gram-Schmidt. All inner
products of a pass share one global sum, so a step takes two sums, or three if
the second pass still removes much of the vector. The serial solver uses
modified Gram-Schmidt, which would need one sum per basis vector. The projected
problem is solved in double precision on every rank.

A column that does not converge returns the best of its iterates at the ends of
the cycles. The last one can be much worse if `A` is singular and `b` is outside
its range, or if `M` is far from an inverse. Once the residual has grown by
1/eps, 4.5e15 in double precision, the column stops before `maxiter` with the
number of its steps as `info`. A nearly singular `A` also allows a huge `x` whose
residual looks small by rounding only. If a second evaluation finds it larger than
that of `x0`, `x0` is returned. The callback reports the residual of the current
iterate, which can be larger than that of the `x` returned at `maxiter`.

An exception in `M` on one rank travels with the next sum, and all ranks raise an
exception of the same type, as described for [collective calls](distributed.md#collective-calls).

## Several right-hand sides

For `b` of shape `(n_local, k)` each column has its own recurrence and takes the
steps of a separate solve. Up to 8 columns advance together and share the products
and the global sums, and the next group follows. `M` gets the columns of a group as one
block if it has `accepts_blocks = True` or is a SchurILU factor. A column stores
`restart + 1` vectors, and `restart` more with `M`. With a callback all `k`
columns advance together, as in the serial solver, and all bases are stored at once.

`method="auto"` and `method="pseudo"` select this solver. `method="block"` and
the options `block_size` and `deflation` use the block method of the serial solver if
one process owns all rows. On several processes they raise `NotImplementedError` for
two or more columns.
