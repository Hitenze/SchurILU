# Matrices and vectors over MPI processes

New after version 0.3.0. Every process owns some consecutive rows of the
matrix and the same rows of each vector.

```python
from mpi4py import MPI
from schurilu import distributed as dist
from schurilu.utils import fd3d

comm = MPI.COMM_WORLD
rows = dist.RowLayout.from_global_size(20**3, comm)
A = dist.matrix(fd3d(20, 20, 20)[rows.rows], comm)
b = rows.random(seed=1)
x, info = dist.pcg(A, b, tol=1e-8)
assert info == 0 and rows.norm(b - A @ x) <= 2e-8 * rows.norm(b)
```

Save it as `example.py` and start it with `mpiexec -n 4 python example.py`.
Importing `schurilu.distributed` alone leaves MPI uninitialized.

For preconditioners see [Preconditioners over MPI rows](distributed-preconditioners.md), for
eigenvalues [`eigen.extreme`](extreme.md#distributed-matrices),
[`eigen.eigs`](eigs.md#distributed-matrices) and [`eigen.evsl`](evsl.md#distributed-matrices).

## Installation

1. Install an MPI library, for example `openmpi-bin` and `libopenmpi-dev` on
   Ubuntu. On a cluster load its MPI module.
2. Install the PyTorch build you need. For CPUs only:
   `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.
   For a GPU follow pytorch.org.
3. `python -m pip install "schurilu[distributed]"` adds mpi4py. It needs
   Python 3.10 or newer. Without threads, `python -m pip install schurilu mpi4py`
   is enough, also on Python 3.8 and 3.9.

PyTorch supplies the threads inside each process. It is loaded only when you
use `schurilu.parallel`.

## Sparse matrices

`dist.matrix(A_local, comm)` takes the rows this process owns, with global
column numbers. The rows of rank 1 follow those of rank 0 and so on. A
process can own no rows. Entries can come in any SciPy format, and repeated
entries are added. The matrix is copied.

Products read from other processes only the entries that the local rows
refer to. Messages travel while the process multiplies its own columns.
Sums are therefore formed in another order than in `A @ x` with SciPy, and
the last digits can differ.

| Member | Meaning |
|---|---|
| `layout` | The `RowLayout` of rows and vectors |
| `diag` | CSR matrix of the local rows and own columns, with local column numbers |
| `offdiag`, `ghosts` | CSR matrix of the other columns, and their sorted global numbers |
| `A @ x`, `A.H @ x`, `A.T @ x` | Products with local rows of a vector or an (n, k) block |
| `exchange(x)` | The rows `ghosts` of x, in the dtype of x |

Don't change `diag` and `offdiag` in place. Build a new matrix instead.

Pass `layout=` to reuse a layout and `column_layout=` for a rectangular
matrix. To distribute a matrix that every process can build, slice it with
`rows.rows` as above. For vectors that start on one process use
`rows.scatter` and `rows.gather`.

## Threads in each process

Wrap the local rows in `schurilu.parallel.SpMV` to multiply on CPU threads:

```python
import torch
import schurilu.parallel as sip

torch.set_num_threads(4)
A = dist.matrix(sip.SpMV(fd3d(20, 20, 20)[rows.rows]), comm)
```

`mpiexec` can bind each process to a single core, and all its threads then
share this core. Give every process as many cores as it has threads:

```bash
mpiexec -n 2 --map-by slot:PE=4 --bind-to core python example.py    # Open MPI
mpiexec -n 2 -bind-to core:4 python example.py                      # MPICH
srun -n 2 -c 4 python example.py                                    # Slurm
```

Processes times threads should not exceed the number of cores.
`len(os.sched_getaffinity(0))` shows how many CPUs a process may use on Linux.

## GPUs

`dist.device(comm)` gives each process one of the visible CUDA devices of its
machine in turn, for example `"cuda:1"`. Start one process per GPU.

```python
A = dist.matrix(sip.SpMV(A_local, device=dist.device(comm)), comm)
```

The products then take and return torch tensors on this device. Rows for other
processes pass through host memory. If your MPI library is built with CUDA
support, `dist.matrix(..., comm, gpu_aware=True)` hands them to MPI directly.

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

## Operators from functions

```python
import numpy as np

rows = dist.RowLayout.from_global_size(11, comm)
d = np.arange(rows.start, rows.stop, dtype=float) + 1
D = dist.RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X)
B = rows.random(seed=12, columns=3)
G = rows.dot(B, D @ B)
```

The operator's `shape` is global. All products receive and return **local**
rows of a vector or block. Use `column_layout` to specify a different input
distribution for a rectangular operator. `A.H` uses the adjoint callback
`rmatvec` and optional `rmatmat`. `A.T` is the transpose. Without a block
callback, the operator applies the single-vector callback once per column.
A block of width one stays two-dimensional.

The called function must return a numeric, finite result and can reuse its
output buffer. With `device="cuda:0"` it takes and returns torch tensors on
this device.

`RowOperator.from_local_matrix(rows, A_local)` accepts dense or sparse
local rows with global column numbers and collects the entire input vector
or block on every rank. It suits dense rows. Use `dist.matrix` for sparse
ones.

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

Your matrix, preconditioner or callback may raise on one process while the
others are in a product or reduction of this package. All of them then raise.

With MPI calls of your own, perform checks **before** the next exchange
and complete outstanding sends and receives. A Python error check cannot
recover from a crashed process, a rank skipping a collective, or a callback
that has already left peers blocked in MPI.

The solvers agree on every failure in work on vectors and matrices, such as
running out of memory. To end the whole program also when one process fails
elsewhere, start it with `mpiexec -n 4 python -m mpi4py script.py`. Otherwise
the other processes wait for the failed one.
