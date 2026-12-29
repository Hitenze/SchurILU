# Distributed rows

New after version 0.3.0. Install `schurilu[distributed]` and an MPI runtime. Launch the same script on every
process with, for example, `mpiexec -n 4 python example.py`. Importing
`schurilu.distributed` alone leaves MPI uninitialized.

```python
import numpy as np
from mpi4py import MPI
from schurilu.distributed import RowLayout, RowOperator

rows = RowLayout.from_global_size(11, comm=MPI.COMM_WORLD)
d = np.arange(rows.start, rows.stop, dtype=float) + 1
A = RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X)
B = rows.random(seed=12, columns=3)
C = A @ B
G = rows.dot(B, C)
C_root = rows.gather(C)
if rows.rank == 0:
    assert C_root.shape == (11, 3)
```

## Ownership

Use `RowLayout.from_local_size(len(local_points), comm)` when each rank
already owns its points. Alternatively, pass the same sequence of row
counts to `RowLayout(counts, comm)` on every rank. Zero rows are allowed.
The global ordering concatenates successive ranks. An evenly distributed
layout from `from_global_size(n)` starts rank `i` at `floor(i*n/size)`.
The caller owns the communicator and must keep it alive. The default
communicator is `MPI.COMM_WORLD`.

| Member | Meaning |
|---|---|
| `n`, `nloc`, `rows` | Global and local row counts and the local slice in global coordinates |
| `rank`, `size`, `comm` | Rank number, process count and MPI intracommunicator |
| `counts`, `offsets` | Per-rank lengths and boundaries, including the final global size |
| `local(X)` | Copy local rows from a complete vector or block without communication |
| `random(seed, columns)` | Local rows of a uniform PCG64 array for a shared seed. Omit `columns` for a vector |
| `scatter(X, root)` | Distribute a full array from root. Other ranks may pass `None` |
| `gather(x, root)`, `allgather(x)` | Collect rows on root, returning `None` elsewhere, or on every rank |
| `sum(x)`, `max(x)` | Reduce a scalar or identically shaped numeric arrays as `np.sum` and `np.max` would. Small integers are summed in 64 bits, and a NaN on any rank is a NaN in the maximum, which takes real inputs |
| `dot(X,Y)` | Global Hermitian inner product or Gram matrix |
| `norm(X)`, `column_norms(X)` | Global Euclidean or Frobenius norm, or a norm per column |

## Local operators

The operator's `shape` is global. All products receive and return **local**
rows of a vector or block. Use `column_layout` to specify a different input
distribution for a rectangular operator. `A.H` uses the adjoint callback
`rmatvec` and optional `rmatmat`. `A.T` is the transpose. Without a block
callback, the operator applies the single-vector callback once per column.
A block of width one stays two-dimensional.

`RowOperator.from_local_matrix(rows, A_local)` accepts dense or sparse
local rows with global column numbers. This reference adapter collects the
entire input vector or block on every rank. Supply a communicating callback
for selective exchanges or matrix-free evaluation. The called function must
return a numeric, finite result and can reuse its output buffer.

## Collective calls

Construct layouts and operators in the same order on every rank. The same
rule applies to products, reductions and explicit data movement. Check
metadata with `rows.require_same(options, "options")` and wrap fallible
local work with `rows.checked("stage", function, *args)`. Alternatively pass
an exception or `None` to `rows.agree(error, "stage")`. The first rank that
failed and the stage are reported to all participants. Each process can
handle the error before starting another collective.

`require_same` compares types and values. Lists, tuples, dictionaries and
arrays are compared entry by entry, a dictionary regardless of its order.
Other objects need an `==` that still holds after pickling.

The reported exception is a new one, for one process as well. It is a
`ValueError`, `TypeError`, `IndexError`, `OverflowError`,
`FloatingPointError`, `MemoryError`, `ImportError`, `NotImplementedError` or
`LinAlgError` if the original has this type, and otherwise a `RuntimeError`,
for example for a `KeyError` or your own exception class. The message names
the original type. On the ranks that failed `__cause__` is their own
original exception.

Inside communicating callbacks, perform checks **before** the next exchange
and complete outstanding sends and receives. A Python error check cannot
recover from a crashed process, a rank skipping a collective, or a callback
that has already left peers blocked in MPI.
