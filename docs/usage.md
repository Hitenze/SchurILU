# Using SchurILU

For matrices spread over MPI processes see [distributed matrices](distributed.md), with
[preconditioners](distributed-preconditioners.md), [FGMRES](distributed-fgmres.md) and
[PCG](distributed-pcg.md). For the smallest or largest eigenpairs of a symmetric or
Hermitian operator see [extreme eigenpairs](extreme.md), for those closest to a given
number [shift-invert Lanczos](near.md), for all in an interval
[spectrum slicing](evsl.md), and for a general matrix [Krylov–Schur](eigs.md). Bounds and
eigenvalue counts are in
[spectral density](spectrum.md). Covariance matrices of point sets are in
[kernel matrices](kernels.md).

## Choosing the kernels

Use `backend="python"` or `backend="cpp"` on individual calls. Factors
retain their backend for `solve`, `__call__` and `to_linear_operator`.
The Krylov solver can use a different backend.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, backend="python")
x, info = si.fgmres(A, b, M=M, backend="auto")
print(M.backend, info, si.factor_nnz(M) / A.nnz)
```

An omitted backend inherits the innermost `with si.use_backend("python"):`
setting in the current thread or async task. Otherwise the process default
applies. `SCHURILU_BACKEND` sets the initial default and `si.set_backend`
changes it. `si.get_backend()` reports the current selection.

Explicit `"auto"` chooses C++ for supported working types when the extension
loads and Python otherwise. It preserves the algorithm and its dropping
parameters. Explicit `"cpp"` raises `ImportError` for a missing extension
and `TypeError` for an unsupported working type. Test availability with
`si.backend.compiled_available()`.

| Method | Implementation |
|---|---|
| `ilu0`, `iluk`, `ilut`, `iluc`, `ilutp`, triangular and two-level solves | Python or C++ |
| `arms` | Python or C++ reduction and solves for ITSOL. The armsC level loop calls the selected ordering, permutation and partial ILUT kernels. |
| `fsai0` | Python or C++ local factorizations and inverse application. Both use the same positive definiteness checks. |
| `GeMSLR` | Python or C++ block extraction, ILU, Schur action and recursive solve. Partitioning is selected separately. |
| `fgmres`, `fgmrez`, `pcg`, `planczos`, `arnoldi` | Python or C++ iterations. SciPy solves the small projected eigenproblems and provides the BLAS and LAPACK routines of block FGMRES. |
| `ddpq`, RCM, AMD, nested dissection, `permute` | Python or C++. RCM uses SciPy in Python mode. |
| k-way and spectral partitioning | k-way requires the extension. Spectral partitioning uses Python and SciPy. |
| `superlu` | SciPy's `spilu` or `splu` |

Pass the sparse matrix and the factor object directly to a C++ Krylov
solver to keep matrix-vector products and supported preconditioner
applications in C++. A Python callable or SciPy `LinearOperator` invokes
Python on each application.

## Parallel CPU preconditioners

The parallel module needs Python 3.10 or newer and PyTorch 2.10 or newer.
Install PyTorch first, then the extra. If you don't need a GPU, use the
CPU build:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "schurilu[parallel]"
```

From a checkout, use `".[parallel]"` in the second line. For a GPU or
another build, install PyTorch as described on pytorch.org first. Pip
keeps the PyTorch you installed. Without the first step, pip on Linux
x86-64 installs the default CUDA build from PyPI, about 5 GB, though the
parallel module uses only the CPU. On macOS, the PyPI build is already
CPU-only.

The base install needs only NumPy and SciPy at runtime. Importing
`schurilu` leaves PyTorch unloaded. Import `schurilu.parallel` to use its
CPU thread pool. SchurILU ships no OpenMP runtime and leaves the process
thread count unchanged. The parallel functions always run the C++ kernels,
so they reject a `backend=` argument with `TypeError`.

```python
import numpy as np
import torch
import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d

torch.set_num_threads(4)
A = fd3d(24, 24, 24)
M = sip.ilut(A, droptol=1e-2, lfil=10, ordering="nd")
B = torch.from_numpy(np.random.default_rng(0).standard_normal((A.shape[0], 8)))
X = M.solve(B)
b = np.random.default_rng(0).standard_normal(A.shape[0])
x, info = si.fgmres(A, b, M=M, tol=1e-8)
```

Set the thread count to at most the number of physical cores. Sparse
products and triangular solves are limited by memory traffic, and two
hardware threads on one core share its caches and bandwidth, so extra
threads beyond the physical cores usually add overhead.

With a parallel preconditioner, the native `pcg`, `fgmres` and `fgmrez` solvers
also use the thread pool for sparse products with `A`, including residual
checks. To use the same kernel without a preconditioner, pass a
`sip.SpMV` object. It takes a snapshot of the matrix. Products support
rectangular matrices, and the solvers require a square system.

```python
op = sip.SpMV(A)
Y = op @ B
x, info = si.fgmres(op, b, tol=1e-8)
```

`si.planczos` also keeps a `sip.SpMV` operator and a parallel preconditioner
in C++.

For large vectors (65,536 entries or more), the C++ FGMRES, FGMREZ and PCG
under `schurilu.parallel` split vectors into fixed blocks of 8,192 entries
for inner products and norms, and combine the partial sums in block order,
so their results do not depend on the thread count. The serial solvers sum
in one piece, so the last bits can differ between the two. Each column of
`method="pseudo"` uses the same sums as a single-vector solve, so it still
equals a separate solve of that column.

For right-hand sides of shape (n, k), the products with `A` and `M` use the
thread pool for every method. Block PCG also splits its row updates and the
sums of its small Gram matrices among threads, adding the partial sums in the
serial order, so `method="block"` gives the serial C++ result at any thread
count. With more than one thread, block FGMRES splits its dense products over
the same threads in fixed blocks of 8,192 rows. Each block calls the BLAS inside
PyTorch (MKL on x86-64, Accelerate on macOS), and the blocks' sums are added in
block order, so repeating a solve with the same thread count gives the same
bits. That BLAS also does the small dense steps and may divide them by thread
count, so another thread count can change the last bits, and block FGMRES
agrees with the serial solver to rounding, not bit for bit. With one thread,
or where PyTorch has no BLAS that SchurILU can call, it uses SciPy's BLAS. In that second case set
`OPENBLAS_NUM_THREADS=1`: idle OpenBLAS threads keep spinning and slow down
PyTorch's threads.
Without a preconditioner, native FGMRES stores a single Krylov basis.
Small products and triangular sweeps with little parallel work run serially.
With one thread, the factorizations call the serial kernels directly and
`M.setup_widths` is empty. Triangular-solve schedules are built on the first
solve that uses more than one thread.

In a child process created with `fork`, PyTorch's thread pool cannot be used.
`schurilu.parallel` then runs every operation serially in the child, with the
same results, also when the child imports `schurilu.parallel` only after the
fork. This needs `import schurilu` in the parent before the fork: a child
forked earlier cannot tell that it was forked, and if the parent had already
used PyTorch's threads, the child can hang in them, as PyTorch's own
operations do. To use threads in worker processes, start them with
`multiprocessing.get_context("spawn")` or `"forkserver"`.

`sip.ilu0`, `sip.iluk` and `sip.ilut` take the usual factor
options and one of three orderings.

| `ordering` | Factorization order |
| --- | --- |
| `"wavefront"` | Keep the original numbering. This is the default. |
| `"multicolor"` | Group a greedy coloring of the undirected nonzero pattern. |
| `"nd"` | Use nested dissection with `leaf_size=64` by default. |

For a partial factorization, only the first `nB` unknowns are reordered.
`M.p` maps factor indices to the original matrix. `M.factor` holds the
ordinary factors of `A[M.p][:, M.p]`. The solve takes and returns vectors
in the original order. Changing the order can change fill and convergence.
The default keeps the arithmetic order within each row. Level schedules
account for fill dependencies. Independent subtrees can run together. The
rows above them (the separators) are split into chains along the elimination
tree; chains of the same height run together, so the separators of a nested
dissection are factored and solved level by level instead of on one thread.
With `ordering="nd"` the ordering itself is also computed on the threads:
pieces split by a separator are ordered independently. The permutation is the
same as `schurilu.nested_dissection(A, leaf_size, backend="cpp")` at any
thread count.
`sip.GeMSLR` also partitions the graph on the threads when it has at least
16,384 vertices. This uses its own k-way method, so `M.factor.p` differs from
`si.GeMSLR` on the same matrix. It depends on the matrix and not on the thread
count. To use the serial partition, pass its `p` and `lev_ptr`.
ILU(0) and triangular solves can group contiguous rows into a single task.
On long wavefronts, each task waits only for blocks it reads.
Multiple right-hand sides are distributed by column. To compare thread
counts, keep the ordering and drop settings fixed and measure setup separately
from repeated solves. Run
`python benchmarks/parallel.py --size 24 --threads 1 4` for a 3D Poisson
example with SpMV, single and batched solves, and a true FGMRES residual check.
Use `--methods plain ilu0` to compare FGMRES with and without ILU(0).

`sip.fsai0` builds local factors independently and applies both sparse
products by row. `sip.arms` and `sip.GeMSLR` keep the hierarchy
ordered and parallelize work inside levels. DD-PQ selection, column pivots
and successive Arnoldi iterations retain their dependencies.

Use `sip.prepare(factor)` to reuse existing native factors, including
ILUC and ILUTP. A partial plan accepts a native Schur solver through
`M.with_schur_solver(sip.ilut(M.factor.S))`. Use
`M.to_linear_operator()` for SciPy.

By default, a plan reads the factor arrays in place and marks the arrays it
uses read-only, so `M.factor` cannot change under it. Writing to one of them
raises `ValueError`. This applies to `sip.prepare(factor)` too, so arrays of
`factor` that the plan uses become read-only. Pass `readonly=False` to
`ilu0`, `iluk`, `ilut`, `fsai0`, `arms`, `GeMSLR` or `prepare` to copy the
factors instead. `M.factor` then stays writable, and later changes to it do
not affect `M`. Results are the same either way. Copying costs extra setup
time and memory, about 7 ms for ILU(0) of a 64³ Poisson matrix. Arrays that
you already hold views of before calling `prepare` stay writable, so keep
those views unchanged or use `readonly=False`.

Coefficient matrices can be SciPy sparse matrices, NumPy arrays, or dense
or CSR CPU tensors. Dense right-hand sides have shape `(n,)` or `(n, k)`.
The output preserves the shape and array family. The working dtype follows
NumPy promotion for float32, float64, complex64 and complex128. ARMS solves
use at least double precision. Tensor inputs must be on the CPU with
`requires_grad=False`. The plans have no autograd rule.

## Matrices on an NVIDIA GPU

Install PyTorch with CUDA support as described on pytorch.org, then
`schurilu[parallel]`. Pass `device="cuda"`, or `"cuda:1"` for the second card,
to put a matrix on a GPU. Everything else stays on the CPU.

```python
import torch
import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d

A = sip.SpMV(fd3d(64, 64, 64), device="cuda")
b = torch.ones(A.shape[0], dtype=torch.float64, device="cuda")
x, info = si.pcg(A, b, M=si.fsai0(A), tol=1e-8)
```

`fgmres`, `fgmrez`, `pcg` and `solve` run on the GPU with such a matrix, see
[Tensors](#tensors). `A @ x` and `M.solve(b)` also work on their own.

Vectors are tensors of shape `(n,)` or `(n, k)` on the device of the matrix,
and the results have the same shape and device. A NumPy array or a tensor on
another device raises an error instead of being copied. The dtype follows the
promotion rules of the CPU version, so a `float32` factor applied to a
`float64` vector computes in double precision. Products and solves don't look
for NaN or Inf, because that would wait for the GPU. Subnormal numbers can become
zero in both, so `float32` vectors below about `1e-35` lose digits. The first use
of a wider dtype keeps a copy of the values in it on the GPU, also for factors.
`torch.autocast` changes no result. If you solve on several CUDA streams, keep
the matrix and the factors until all of them have finished.

| Method | Setup | Solve |
|---|---|---|
| `fsai0` | GPU | two sparse products |
| `ilu0` | GPU, or CPU if the levels are narrow | GPU, by levels |
| `ilut`, `iluk`, `arms` | CPU threads | GPU, by levels |

`fsai0` also checks that the matrix is Hermitian positive definite. Matrices with
at most 64 rows, and those that CG on the GPU does not settle in 500 steps, are
checked on the CPU, some with a sparse LU factorization. A row with `m` entries
left of the diagonal needs a dense block of order `m`, and temporary memory of
three to four times its size.

`A` also keeps the matrix in host memory for the steps on the CPU.
`sip.prepare(M, device="cuda")` copies the factors of this package to the GPU,
also those of `iluc`, `ilutp` and `GeMSLR`, but not those of `superlu`. Factors with
a `solve` of your own work in the solvers on the CPU, and `prepare` raises `TypeError`.

ILU(0) keeps the order of the matrix, so the factors and the iterations are those
of the CPU. The rows of one level are eliminated together. With fewer than 10,000
entries of the matrix per level on average, the factors are computed on the CPU
and moved, which is faster there: a 64³ grid is factored on the CPU, a 96³ grid
on the GPU. The solves still run on the GPU level by level, which is slow for
band matrices and 1D problems: a tridiagonal matrix of order 100,000 needs 6250
steps for each of L and U (`M.levels`). Take `"nd"` or `"multicolor"` there, or
solve on the CPU.
`sip.ilu0(A, ordering="multicolor")` gives a few wide levels, and with them the
fastest setup and solves, but often needs many more iterations. Take it for
matrices from regular grids and compare the total time. `"nd"` often lies in
between.

Steps to a relative residual of `1e-8` with a random right-hand side, FGMRES with
restart 50. The convection adds -0.8 and 0.8 to the off-diagonal entries in one
direction.

| Matrix | Solver | Colors | Original order | Multicolor | Nested dissection |
|---|---|---|---|---|---|
| 7-point Laplacian, 64³ | PCG | 2 | 75 | 117 | 107 |
| Laplacian with convection, 40³ | FGMRES | 2 | 29 | 48 | 41 |
| nos3 | PCG | 10 | 49 | 91 | 75 |
| sherman3 | FGMRES | 4 | 200 | 1195 | 863 |
| saylr4 | FGMRES | 4 | 83 | over 2000 | over 2000 |

A triangular solve takes one sparse product per level. Consecutive small levels
are merged into dense blocks of up to 256 rows, whose inverses are computed at
setup. They take memory, most where the levels are narrow. Compared with the
arrays of the ILU(0) factors on the CPU, those on the GPU take 1.7 times as much
for a 64³ grid in double precision and 8 times for a chain. Factors in single
precision applied to vectors in double precision need a second set of inverses
and take 5 and 18 to 23 times as much.

A block whose inverse has large entries gets a refinement step, or goes back to
levels, so the solves are nearly as accurate as on the CPU. For very
ill-conditioned factors they can lose a few digits more. `M.levels` holds the
remaining steps for L and U. ILUT and ILU(k) factors of 3D problems have hundreds
of levels, and `sip.ilut(A, ordering="nd")` usually has the fewest. Parallel sums
on a GPU have no fixed order, so the last bits can differ from run to run.

`python benchmarks/gpu_kernels.py` compares setup and solve times on the GPU and
on the CPU threads.

## Matrices on an Apple GPU

Pass `device="mps"` on a Mac with Apple silicon. An Apple GPU has only single
precision, so the matrix must be `float32`. For a solution in double precision,
keep `A` and `b` on the CPU and pass the factors through
[`si.mixed`](#preconditioners-in-single-precision):

```python
import numpy as np
import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d

A = fd3d(64, 64, 64)
b = np.ones(A.shape[0])
G = sip.SpMV(A.astype(np.float32), device="mps")
x, info = si.pcg(A, b, M=si.mixed(si.fsai0(G)), tol=1e-10)
```

`pcg` and `fgmres` then iterate on the GPU in single precision, a cycle at a time.
After each cycle the CPU computes `b - A x` in double precision, and the next cycle
solves for a correction of `x`. So the tolerances of double precision are within
reach, and `info=0` means what it does on the CPU.

If single precision is enough, keep the vectors on the GPU as well:

```python
import torch

g = torch.ones(A.shape[0], device="mps")
y, info = si.pcg(G, g, M=si.fsai0(G), tol=1e-4)
```

`g`, `x0` and `y` are `float32` tensors of shape `(n,)` on the GPU, and `M` is a
preconditioner of `G`, a function of such a tensor, or `None`. See
[below](#solvers-on-the-apple-gpu) for what the two ways reach and cost.

Apart from these solvers, the interface is that of the
[NVIDIA GPU](#matrices-on-an-nvidia-gpu), with these differences:

- A matrix, factors or a vector in `float64` or a complex matrix raise `TypeError`
  instead of being rounded. Complex vectors in `complex64` work. An integer matrix
  counts as `float64`, and so does an `int32` or `int64` vector.
- `fsai0` sets up on the CPU, because its checks take double precision.
- `sip.prepare(M, device="mps")` moves factors of `float32` matrices. It refuses
  ARMS and GeMSLR with low-rank corrections, which solve in double precision.
- `M.S` and the `L` of `fsai0` are COO tensors, since PyTorch has no CSR tensors
  there.
- Numbers below `1.2e-38` in magnitude count as zero, also within a solve and as
  reciprocals of pivots above `8.5e37`. `si.mixed` scales the vectors, and so do
  `pcg` and `fgmres` for a `b` and an `x0` on the GPU. A solution with such entries
  comes back with zeros in their place, and `info` tells whether it still meets
  `tol`. Scale a matrix with such entries yourself.

### Solvers on the Apple GPU

`pcg` and `fgmres` take one real right-hand side there. With `G`, a `b` of shape
`(n, k)` raises `NotImplementedError`, and complex vectors, `fgmrez` and `backend=`
raise `TypeError`. So does a `G` whose `matvec` has been replaced, because the solver
works on the stored matrix. With `si.mixed`, a solve with several right-hand sides, a
complex system, `backend=` or an `A` that is not a sparse matrix iterates on the CPU.
Each step then copies a vector to the GPU and back, which is several times slower.

The results differ from those of the CPU in these ways:

- The step count. Each look at the residual norms waits for the GPU, so the solver
  runs up to 10 steps between two looks and can take a few steps more than it needs,
  about 10 where the CPU takes 4. PCG starts a new cycle when the residual has fallen
  by a factor of 10 and keeps its search direction. FGMRES starts one at `restart`,
  or earlier when the residual has fallen by a factor of `1e4`. Well-conditioned
  problems take the steps of the CPU. Others take more: up to 74% in the first table
  below, twice as many for FGMRES with ILU(0) on bcsstk14 (700 against 341 steps to
  `1e-4`), and more than three times as many in one random test with a singular
  matrix (118 against 35).
- The callback gets the norms of a look together, after its steps. The last norm of a
  cycle is that of `b - A x`. If single precision made a cycle useless, its steps
  count, but `x` stays as it was before them.
- With `si.mixed`, the solver on the CPU goes on from the current `x` if the cycles
  make no progress. `info` and the callback count the steps of both.
- With all vectors on the GPU, `y` holds seven digits, and the system is the one with
  the rounded matrix `G`. For bcsstk18, a solve to `1e-4` leaves `3.5e-4` with the
  matrix in double precision. The smallest relative residual lies between `1e-7` for
  a Laplacian on a grid and `1e-3` for the ill-conditioned matrices below, two of
  which do not reach `1e-4`. A solve with such a `tol` ends once rounding `y` would
  undo further progress. `info` is then its number of steps, which can be far below
  `maxiter`. A solution outside the range of `float32` raises `ValueError`.
- For badly scaled matrices, a solve with all vectors on the GPU can end early with
  `info != 0` where single precision on the CPU converges. Scale the matrix, or use
  `si.mixed`. In our tests it converged for the problems that double precision
  solved, given a `maxiter` with room for its additional steps. The one exception was
  PCG for a random matrix that is not symmetric, which reported a breakdown where the
  CPU converged.

Milliseconds and steps of PCG with FSAI(0) for a random right-hand side on an Apple
M4 Pro, to relative residuals of `1e-8` and `1e-4`. The CPU solves in double
precision on 10 threads, with `sip.SpMV(A)` and `sip.prepare`. The last column is
the smallest relative residual with all vectors on the GPU.

| Matrix | Rows | CPU, `1e-8` | `si.mixed`, `1e-8` | CPU, `1e-4` | `si.mixed`, `1e-4` | All on the GPU, `1e-4` | Smallest |
|---|---|---|---|---|---|---|---|
| 7-point Laplacian, 100³ | 1,000,000 | 364 (182) | 232 (182) | 223 (104) | 142 (105) | 104 (105) | `1.5e-7` |
| G3_circuit | 1,585,478 | 4535 (1718) | 2256 (1728) | 1920 (743) | 924 (752) | 890 (752) | `2.3e-5` |
| thermal2 | 1,228,045 | 9502 (2737) | 4549 (3700) | 6465 (1866) | 2324 (1882) | 2278 (1946) | `6.5e-5` |
| ecology2 | 999,999 | 5907 (3425) | 4401 (5379) | 3585 (2230) | 1843 (2239) | not reached | `8.7e-4` |
| apache2 | 715,176 | 3382 (1975) | 1966 (2872) | 1535 (1110) | 773 (1123) | 757 (1180) | `4.5e-5` |
| parabolic_fem | 525,825 | 1640 (1465) | 893 (1656) | 940 (814) | 432 (791) | 437 (866) | `9.3e-6` |
| bcsstk18 | 11,948 | 91 (546) | 56 (616) | 58 (357) | 32 (362) | 35 (379) | `9.1e-5` |
| bcsstk17 | 10,974 | 109 (632) | 122 (1098) | 89 (515) | 64 (527) | not reached | `1.7e-4` |
| bcsstk14 | 1,806 | 6.7 (116) | 16 (132) | 4.7 (82) | 10 (84) | 9.9 (84) | `7.4e-6` |

FGMRES with restart 50 to `1e-8`, the CPU against `si.mixed`:

| Matrix | Rows | Factors | CPU | `si.mixed` |
|---|---|---|---|---|
| 7-point Laplacian, 100³ | 1,000,000 | ILU(0) | 874 (138) | 682 (138) |
| | | ILU(0), multicolor | 1540 (234) | 751 (234) |
| | | ILUT | 503 (61) | 990 (71) |
| torso2 | 115,967 | ILU(0) | 25 (8) | 42 (8) |
| | | ILU(0), multicolor | 19 (10) | 9.9 (10) |
| af23560 | 23,560 | ILUT | 34 (24) | 70 (27) |
| sherman3 | 5,005 | ILU(0) | 17 (200) | 111 (198) |
| | | ILUT | 4.3 (42) | 39 (75) |
| bcsstk14 | 1,806 | ILU(0) | 118 (1447) | 797 (1378) |

For PCG on the matrices with half a million rows or more, `si.mixed` was 1.3 to 2.1
times as fast as the CPU to `1e-8`, and 1.6 to 2.8 times to `1e-4`. Near ten thousand
rows the additional steps decide, and bcsstk14 is faster on the CPU. With all vectors on
the GPU, a solve to `1e-4` took about the time of `si.mixed`, except for the Laplacian.
FGMRES gained on the large grid with ILU(0), and for the two largest matrices with
multicolor ILU(0), whose solves have few levels. It lost with ILUT, whose factors have
many levels, and for the small matrices. A solve that fails also costs more: FGMRES with
ILU(0) for af23560 does not converge, and its 20,000 steps took 11 s on the CPU and 58 s
with `si.mixed`, because the solver on the CPU went on with a copy to the GPU and back
in each step.

## ILU factorizations

Every factorization (`ilu0`, `iluk`, `ilut`, `iluc`, `ilutp`, `fsai0`,
`arms`, `GeMSLR` and `superlu`, and the `sip` versions) first checks `A`
for NaN and Inf, as `scipy.linalg` does. It raises
`ValueError("array must not contain infs or NaNs")`. A finite value that
overflows a requested `float32` or `complex64` dtype raises the same message
with "after conversion to" and the dtype. Pass `check_finite=False` to skip
the check when you know `A` is finite. This saves one pass over the
entries. With NaN or Inf entries, results are then undefined. ILU factors
can contain NaN (with a `RuntimeWarning`), and the ARMS and GeMSLR ordering
steps still reject them.

After factoring, `ilu0`, `iluk`, `ilut`, `iluc` and `ilutp` check the
triangular solves on the factored leading block. The trial right-hand side
uses the pivot magnitudes so that uniform scaling of the matrix cancels
out. If the magnitudes span too wide a range, the check probes large and
small pivots separately. It issues a `RuntimeWarning` if finite factors
produce overflow or excessive growth in the solve.
This usually costs one preconditioner application. `GeMSLR`, `arms` with
`variant="armsc"` and the `sip` versions check the ILU factors they build the
same way. Pass `check_stability=False` to skip it, for example when timing
setup. The factors are the same either way.

Use a square matrix with finite entries. The ILU routines accept SciPy sparse
matrices and dense arrays. They support `float32`, `float64`, `complex64` and
`complex128`. Integer and boolean inputs default to `float64`.

| Factorization and defaults | Fill and dropping |
|---|---|
| `ilu0(A)` | Keep the original sparsity pattern. |
| `iluk(A, lfil=1)` | Keep entries up to the specified level of fill. |
| `ilut(A, droptol=1e-2, lfil=100, drop_fill=True, drop_row=True, row_scale="mean")` | Drop by row threshold and limit the number of entries retained per row. |
| `iluc(A, droptol=1e-2, lfil=100, drop=0)` | Crout ILU limits each column of L and row of U, excluding the diagonal. |
| `ilutp(A, droptol=1e-2, lfil=100, permtol=0.1, mband=None)` | ILUT with threshold column pivoting. Use scalar tolerances and limits or separate `(L, U)` pairs. |

`ilu0`, `iluk` and `ilut` accept `modified=True` to compensate for dropped
entries. They also support partial factorization through `nB`. The default
`nB=None` factors the whole matrix.

### ILUT, Crout ILU and ILUTP

- **ILUT** scales the threshold by the mean magnitude of the original stored
  entries of each row. Explicit zeros count in that mean. An empty row has
  scale zero. By default, ILUT drops small fill as it is created and filters
  the completed row. With `drop_row=False`, the threshold only screens new
  fill, as in hypre. With `drop_fill=False`, small fill can contribute to
  later updates before the row is filtered. The fill limits for the factor,
  coupling and Schur blocks apply independently of these choices, even at
  `droptol=0`.

  The completed row filter compares each lower entry with the threshold
  before division by its pivot (`drop_lower="coefficient"`), as MATLAB's
  `ilu` does with column norms. Multiplying the matrix or one of its rows by a
  constant does not change which entries fall below the threshold.
  `drop_lower="multiplier"` drops multipliers below `droptol` itself, the
  threshold of SPARSKIT's `ilut` and of ILUTP. Those skip a small multiplier
  before it updates the row; `ilut` drops it afterwards. The fill limit ranks
  the surviving multipliers by magnitude.

  Columns of very different size, such as unknowns in different units, weaken
  the factorization with either rule. Scale them to a similar size first.
- **Crout ILU** uses the pivot-based rule `drop=0` (alias `"itsol"`).
  Rule `1` uses row and column averages. Rules `2`, `3` and `4` use inverse
  norm estimates. Use `drop="matlab", lfil=None` for original row and column
  2-norms and unlimited fill. Ties at the fill limit favor smaller indices.
  The keyword `symmetrize_pattern=True` adds explicit zeros at missing
  transpose positions.
- **ILUTP** searches the remaining row by default. Set `permtol=0` or
  `mband=0` to disable column swaps. For `M = ilutp(A)`, the factors approximate
  `A[:, M.perm]`. The `solve` method undoes the permutation. Inspect `M.npivots`
  for column swaps and `M.nzero_pivots` for replaced pivots.
  These replacements also appear in `M.n_pivot_replaced` and `M.first_pivot_replaced`.

The same `droptol` means different things to the three methods. With `t`
its value, an entry is dropped when its magnitude is below:

| Method | Entry of L | Entry of U |
|---|---|---|
| `ilut` | `t * row_mean / abs(pivot)` | `t * row_mean` |
| `ilut`, `row_scale="l2"` | `t * row_norm / abs(pivot)` | `t * row_norm` |
| `ilut`, `drop_lower="multiplier"` | `t` | `t * row_mean` |
| `iluc`, `drop=0` | `0.9 * t` | `0.9 * t * abs(pivot)` |
| `iluc`, `drop=1` | `0.9 * t * column_mean / abs(pivot)` | `0.9 * t * row_mean` |
| `iluc`, `drop="matlab"` | `t * column_norm / abs(pivot)` | `t * row_norm` |
| `ilutp` | `t` | `t * row_mean` |

L holds multipliers, that is, entries after division by the pivot of their
column. The means and 2-norms are those of the original row or column. Only
`iluc` with `drop=1` takes them from the working row and column, with the
pivot included.
Rules `2`, `3` and `4` tighten rule `0` where the inverse factors are large.

### Pivot handling

`ilu0`, `iluk` and `ilut` detect pivots below
`max(tiny, eps * row_max)` in magnitude. The replacement magnitude is
`(1e-4 + t) * row_mean`, bounded below by that floor. Here `t` is zero
for ILU(0) and ILU(k), or the leading block's drop tolerance for ILUT.
In an all-zero row the pivot becomes `0.03 * mean`, where `mean` is the mean
magnitude of all stored entries of `A`, or 1 if they are all zero, and `mean`
replaces `row_max`. `GeMSLR` and `arms(variant="armsc")` factor blocks and
take the mean over the block. If the block is zero, they use the median magnitude of
the nonzero entries of the whole matrix instead, which a few huge entries do not
change. A nonpositive or nonfinite replacement size defaults to one before applying the
floor. Nonzero pivots retain their sign or complex phase. Exact zeros receive a
positive real value.

Modified ILU(0) raises tiny pivots only to the floor to preserve near-zero
row sums. These routines warn once per factorization with replacements.
Check `M.n_pivot_replaced` and `M.first_pivot_replaced` (zero-based, `-1` if
none).

Crout ILU, ILUTP and ARMS replace a pivot if it is zero or so small that its
reciprocal overflows. Crout ILU also replaces two kinds of small pivots. One is
below `16 * eps` times the sum of the magnitudes of the terms it was computed
from, so that it can be the rounding error of a zero. The other is so small that
elimination with it would bury the entries of a later row and of a later column
of `A` under rounding errors. Other small pivots stay, also in badly scaled
matrices. The new magnitude is `1e-4 + t` times the mean
magnitude of the entries of the row (Crout ILU: of the entries right of and
below the pivot, or `0.03` times the mean of the other entries of the row and
column if these are all zero). An all-zero row of ILUTP gets the same pivot as
in ILUT. In the leading blocks of ARMS it is `1e-4 + t` itself when
`scale=True`, since scaled rows have size about one. These methods count and
warn in the same way. For ARMS the counts cover all levels.

### Schur complements and ILUResult

The following example uses ddPQ to select a leading block of size `nB`.
The public permutations map each new position to the original row or column.

```python
from schurilu import ddpq, ilut
from schurilu.utils import fd3d

A = fd3d(12, 12)
p, q, nB = ddpq(A, tol=0.8, scan="matlab")
M = ilut(A[p][:, q], nB=nB, droptol=(1e-3, 1e-3, 1e-4))
L_B, U_B = M.to_complete()
print(nB, M.S.shape)
```

`ddpq` defaults to `tol=0.1` and skips empty rows. The example uses a higher
threshold to leave a nonempty Schur complement. The default `scan="matlab"`
visits columns in sorted order. With `scan="c"`, the first maximum moves to
the front.

For partial ILU, `iluk.lfil`, `ilut.droptol` and `ilut.lfil` accept separate
values for `(B, E/F, S)`. Two values `(x, y)` expand to `(x, y, x)`.

- `ILUResult.L` and `.U` omit the diagonal. L has implicit unit diagonal.
  `D[:nB]` holds the reciprocal pivots of U. `to_complete()` restores both
  diagonals and returns the two leading `nB × nB` triangular factors.
- When `nB < n`, `E` and `F` contain the transformed coupling blocks
  `E_orig @ inv(U_B)` and `inv(L_B) @ F_orig`. `S` is the approximate Schur
  complement. These three attributes are `None` for full factorizations.
- A partial `solve(b)` applies the triangular solves to the leading block
  and passes the remaining components through unchanged.

Use `M.with_schur_solver(solver, p=p, q=q)` to apply the full two-level
preconditioner in the original ordering. The solver acts on a reduced
right-hand side and may be a factor with `solve`, a callable, an inverse
matrix or a `LinearOperator`. With a symmetric permutation supply only
`p`. Omit both permutations for the original ordering.

For `A[p][:, q]`, split `b[p]` into `b_B` and `b_C`. The preconditioner
computes `z = solve(L_B, b_B)`, `y = solver(b_C - E @ z)` and
`x_B = solve(U_B, z - F @ y)`, then scatters `(x_B, y)` into `x[q]`.
Each call to `with_schur_solver` shares the elimination with `M`.
For a complex interface solver on a real system, pass the complex factors
directly or wrap the callback in a `LinearOperator` with a complex `dtype`.

### Comparing fill

Use `factor_nnz(M) / A.nnz`. This counts the strict triangular parts and one
pivot per eliminated row. `ILUResult.nnz` counts the sparse blocks only.
A partial ILU includes the reduced matrix. A two-level solve counts its
interface solver instead, so an opaque callback has no measurable count.
GeMSLR includes the couplings and dense correction arrays. These are
numerical entry counts and exclude index arrays and workspace.

With a stable elimination, zero dropping and enough fill reproduce LU.
For example, use `ilut(A, droptol=0, lfil=A.shape[0])`. Inspect the
replacement pivot count and the final residual. Ill-conditioning can limit
the attainable accuracy even with complete LU.

## ARMS

`arms(A, nlev=None, *, droptol=None, lfil=None, variant="itsol", **options)`
recursively reduces the matrix using ddPQ. **Pass all options after `nlev`
by keyword.** Defaults depend on the variant.

```python
from schurilu import arms
from schurilu.utils import fd3d

A = fd3d(12, 12)
M = arms(A, 3, tol_dd=0.7)
N = arms(A, 3, variant="armsc", tol_ind=0.8, last="ilut")
for pre in (M, N):
    print(pre.variant, pre.nlev, pre.last_solver)
```

| Option | `variant="itsol"` (default) | `variant="armsc"` |
|---|---|---|
| Maximum reductions | `nlev=10` | `nlev=4` |
| Ordering | `tol_dd=0.7`, `pq_scan="c"` | `tol_ind=0.2`, `pq_scan="matlab"` |
| Reduction | `bsize=30`, `scale=True` | `min_block=0`, `drop_fill=False` |
| Dropping and fill | Scalar or seven values | Scalar or three values for `(B, E/F, S)`, default `droptol=1e-2`, `lfil=100` |
| Final block | `last_ordering=True`, `last_pivot=True`, `permtol=0.99` | `last="superlu"`, `droptol_last=1e-3`, `lfil_last=100` |

The ITSOL arms2 variant requires nonzero rows. Its seven thresholds apply
to L, U, the two transformed couplings F and E, the Schur complement, and
the final L and U. The first four default to `1.6e-3` and the rest to
`4e-6`. Each fill limit defaults to `50 * max(nnz(A) // n, 1)` after
eliminating explicit zeros, or 50 for the empty matrix. Set
`last_pivot=False` to use ILUT on the final block in place of ILUTP.

The armsC variant starts with incomplete SuperLU on the final block, tries
complete LU on failure, and then tries ILUT. It warns on fallback.
`droptol_last=0` starts with complete LU. `last="ilut"` uses ILUT directly.
With `last="ilut"`, `drop_fill=True` makes the setup much cheaper: small fill
is dropped as it is created and not at the end of each row. On a 20 x 20 x 20
Laplacian the setup took 0.025 s and not 0.130 s, and FGMRES needed 11
iterations and not 9.

Complex SuperLU factorizations on this block run in a separate process with
a 60-second timeout per attempt. Inspect `M.params` for expanded parameters
and `M.last_solver` for the solver actually used.

For an armsC full-fill check, set the limits for both the reductions and
the last block. With `n = A.shape[0]`, use `arms(A, variant="armsc",
droptol=0, lfil=n, last="ilut", droptol_last=0, lfil_last=n)`. The final
block has its own dropping parameters even if no reduction takes place.

## GeMSLR and graph partitioning

GeMSLR combines multilevel domain decomposition, ILU on interior blocks
and a low-rank Schur correction. Both partitioners accept any integer
`k >= 2`. To use the same partitioning method across installations, set
`partition="spectral"` or supply the same `p` and `lev_ptr`.

```python
import numpy as np
from schurilu import GeMSLR, fgmres
from schurilu.utils import fd3d

A = fd3d(12, 12)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = GeMSLR(A, nlev=3, k=3, partition="spectral", rank_k=5)
x, info = fgmres(A, b, M=M, tol=1e-8)
print(info, M.partition, M.nlev, M.fill_factor())
```

- `partition="auto"` chooses compiled k-way partitioning whenever the
  extension is available, even in Python ILU mode. Otherwise it uses
  spectral partitioning. Explicit `partition="kway"` requires the extension.
  `M.partition` reports `"kway"`, `"spectral"` or `"custom"` for supplied
  permutations. Inspect `M.p` and `M.lev_ptr` for the actual hierarchy.
- Defaults are `nlev=2`, `k=4` and `minsep=16`. For block ILU the default is
  `ilu_type="ilut"` with `droptol=1e-2` and `lfil=100`. Use `ilu_type="iluk"`
  for level-based fill (`level_k=1`).
- `rank_k=5` sets the target correction rank. Set it to zero to disable the
  correction. Omitted modes receive a factor of `1 / (1 - theta)`, with
  `theta=0` by default. `M.nnz_ilu`, `M.nnz_lowrank` and `M.nnz` report storage.
- Supplying both `p` and `lev_ptr` fixes the hierarchy on either backend.
  The permutation maps new positions to original indices. Level pointers
  start at zero and end at the matrix order.
- When the requested rank and the matrix-vector product budget cover the
  entire interface, GeMSLR forms the correction on the coordinate basis.
  This costs quadratic storage in the interface size.
- Thick-restart Arnoldi uses a private random generator with
  `arnoldi_seed=0`. Set `arnoldi_rand_init=False` for an all-ones start.
  The defaults per level are `arnoldi_tol=1e-12`, `arnoldi_maxiter=600`
  matrix-vector products and `arnoldi_maxits=3` cycles. Complex systems use
  conjugate inner products and the projector formed with `Z.conj().T`.

#### Direct solvers for the blocks

`block_method` and `last_method` replace the ILU of the interior blocks and of
the last level. Each is a function that takes its own copy of a sparse block and
returns an object with `solve`. The ILU options then apply only to the levels that
still use ILU. `solve` can get double precision vectors for a single precision `A`,
and complex ones for a real `A`. With exact factors everywhere, and `rank_k` and
`arnoldi_maxiter` at least as large as the interface, the preconditioner is an
exact inverse.

```python
from functools import partial
from schurilu import superlu

exact = partial(superlu, droptol=0)
M = GeMSLR(A, rank_k=5, block_method=exact, last_method=exact)
```

`sip.GeMSLR` accepts only solvers that run in C++, such as
`lambda B: sip.ilut(B, 0, B.shape[0], ordering="nd")` for exact factors.

Exact factors of 3D blocks fill in. For the 7-point Laplacian on a 64³ grid with
two levels and `k=8`, the preconditioner stores 43 times the entries of `A`,
against 3.3 times with the default ILUT, and FGMRES takes 25 steps instead of 43
(`rank_k=20`, relative residual `1e-8`, `restart=50`). A larger `k` makes the blocks smaller:
with `k=32` the factor is 24 and FGMRES takes 34 steps.

### GeMSLR on an NVIDIA GPU

`GeMSLR(A, device="cuda")` partitions `A` on the CPU, factors each level on the
GPU and solves there. Right-hand sides are tensors on that device, of shape `(n,)`
or `(n, k)`. Interior blocks use cuDSS. The last level uses dense LU up to order
4096 and cuDSS above it. `ilu_type`, `droptol`, `lfil` and `level_k` have no effect
on a GPU. The solve runs in the precision of `A`. `A` can also be a dense, CSR or
COO tensor or a matrix made by `sip.SpMV`. If it is on a GPU, it needs no `device`.

`M.solve(b)` applies the preconditioner once. FGMRES takes it as `M` for a matrix and
right-hand sides on the same device:

```python
import torch
import schurilu.parallel as sip
from schurilu import fgmres
from schurilu.gpu import dense_lu

A_gpu = sip.SpMV(A, device="cuda")
M = GeMSLR(A_gpu, rank_k=20, last_method=dense_lu)
x, info = fgmres(A_gpu, torch.from_numpy(b).cuda(), M=M, tol=1e-8)
```

A `block_method` or `last_method` of your own gets a block with `shape`, `dtype`,
`device` and `tensor`, the block as a CSR tensor on the GPU. It returns an object
whose `device` is that of the block and whose `solve` takes and returns tensors of
shape `(m, k)` there, in the type of `A`. `solve` always runs on the CUDA stream on
which `M` was built. `ilu0`, `iluk`, `ilut` and `fsai0` also work as such methods.

The solvers also work alone:

- `cudss(A)` is a sparse LU with cuDSS. `M.n_pivot_replaced` counts the pivots
  that cuDSS had to replace, with a warning when there are any. A trial solve
  after the factorization warns when the backward error exceeds the square root of
  the machine precision. Pass `check_stability=False` to skip it.
- `cudss(A, nB=nB)` factors only the leading block of `[B F; E C]`. `M.S` is
  `C - E inv(B) F` as a CSR tensor. `w, g = M.eliminate(b)` gives the right-hand
  side for `S`, and `M.back_substitute(w, y)` the full solution from its solution
  `y`. Pass `w` on as it is, to the same `M`. `M.with_schur_solver(dense_lu(M.S))`
  combines the steps. Here cuDSS pivots only within diagonal blocks, so a leading
  block with zeros on its diagonal can need replaced pivots. The trial solve
  checks the factors and `S`. When the leading block is close to singular, `S` has
  large entries and the full solution loses digits without a warning.
- `dense_lu(A)` is a dense LU with partial pivoting, on the CPU or the GPU. It scales
  the rows and columns first when their largest entries differ by more than a factor
  of 10.

A solve can run on any `torch.cuda.Stream`. Call the solvers from one host thread at
a time, because cuDSS is not thread-safe. If the GPU runs out of memory in a solve
with cuDSS, free some and factor the matrix again. Factors from cuDSS cannot be
copied or pickled.

Install PyTorch with CUDA support first, then `schurilu[gpu]` for CUDA 13 or
`schurilu[gpu-cu12]` for CUDA 12. `python -c "import torch; print(torch.version.cuda)"`
prints the version. cuDSS needs Python 3.11 or later. On Linux, pip cannot install
cuDSS 1.0 next to PyTorch 2.16.0, because the two packages pin different versions
of cuBLAS. Use PyTorch 2.15.

For standalone Arnoldi, `V, H, m, iters = arnoldi(matvec, n, neig=5)`
returns the retained Schur vectors, the small Schur form, the retained
dimension and the number of matrix-vector products. Use
`dtype=np.complex128` for complex operators. The default `maxits=None`
leaves the cycle count unrestricted within the `maxiter=600` budget.

### Reordering utilities

- `multilevel_partition` and `spectral_kway` provide spectral orderings and
  labels. `unweighted_laplacian` and `connected_components` inspect the graph.
- Import `kway_partition`, `multilevel_partition_kway` and
  `partition_edge_cut` from `schurilu.reordering`. The multilevel helper
  warns and uses spectral partitioning without the extension unless
  `return_domains=True`, which requires compiled support.
- `reorder` selects `rcm`, `amd` (default) or `nested_dissection`.
  `permute(A, p, q)` returns `A[p][:, q]`. Omitting `q` reuses `p`.
  C++ RCM starts at a pseudo-peripheral vertex. SciPy can select a different
  ordering. Reuse the same permutation to compare factorizations.

## FSAI(0) and SuperLU

`fsai0(A)` builds a factorized sparse approximate inverse on the lower
triangular pattern. It stores the factor as `M.L` and applies
`M.L.conj().T @ M.L`. The default `repair=False` raises `LinAlgError`
when the Hermitian positive definiteness check fails. In single precision, a
matrix with more than 256 rows can pass although it is singular: with rounded row
sums, the check cannot tell a barely definite matrix from a singular one. In double precision, a
graph Laplacian usually fails it too, also where the rounded row sums on its
diagonal make it barely definite. With `repair=True`, the routine can take the
Hermitian part and shift the diagonal to strict dominance. Each correction emits
a warning. These corrections affect only the preconditioner.

```python
import numpy as np
from schurilu import fsai0, pcg
from schurilu.utils import fd3d

A = fd3d(12, 12)
b = np.random.default_rng(0).standard_normal(A.shape[0])
x, info = pcg(A, b, M=fsai0(A), tol=1e-8)
print(info)
```

`superlu(A, droptol=1e-4, fill_factor=20.0, ordering="nd")` calls SciPy's
`spilu`. Use `droptol=0` or `None` for complete LU via `splu`. Both backends
offer AMD and nested dissection. An explicit `perm` overrides `ordering`.
Complete LU first scales the rows if their largest entries differ by more than
a factor of 10, unless each diagonal entry is the largest in its column.
`scale=False` turns this off.

## Solvers and right-hand sides

Use `fgmres` for real systems, `fgmrez` for complex arithmetic and `pcg`
for Hermitian positive definite systems with a compatible positive definite
preconditioner. `planczos` requires Hermitian `A` and a fixed Hermitian
positive definite inverse action `M`. It estimates the eigenvalues of the
left-preconditioned operator in the corresponding weighted inner product.
A complex operator whose quadratic form is not real raises `ValueError`.
[`lanczos_tridiagonal`](lanczos.md) also returns the tridiagonal matrix,
for quadrature. [`pcg_snapshots`](pcg-snapshots.md) returns selected PCG iterates.

`fgmres`, `fgmrez` and `pcg` return `(x, info)`. Success (`info=0`) requires
the recomputed residual to satisfy `||b - A x|| <= max(atol, tol * ||b||)`.
Defaults are `tol=1e-6`, zero absolute tolerance and `maxiter=1000`.
FGMRES uses right preconditioning. On real systems, `fgmres` takes its
working precision from `b` and `x0`, with at least single precision. For
tolerances below single-precision roundoff, pass a double-precision `b`.
`maxiter` counts inner iterations across
restarts. For a vector or single-column right-hand side each solver
returns a one-dimensional solution. With a zero right-hand side only
`atol` applies. PCG uses the declared operator and vector precisions.
`fgmrez` uses at least complex double precision.

Callbacks report an absolute residual norm or estimate at each step.
Flatten a column right-hand side before subtraction. For a zero right-hand
side, use the absolute residual.

```python
import numpy as np
from scipy.linalg import norm
from schurilu import fgmres
from schurilu.utils import fd3d

A = fd3d(8, 8)
b = np.random.default_rng(0).standard_normal((A.shape[0], 1))
x, info = fgmres(A, b)
rhs = b.ravel()
error = norm(rhs - A @ x)
print(info, error / norm(rhs) if rhs.any() else error)
```

PCG returns `info=-k` for breakdown at iteration `k`. A preconditioner that
returns NaN or Inf raises `ValueError`.

`solve(A, b, M=M, solver="pcg", tol=1e-8)` calls the named solver, `"pcg"`,
`"fgmres"` or `"fgmrez"`, with the same options and results as the direct call.
It helps when the name comes from a configuration file. It never chooses the
solver itself, and an option that the solver does not have raises `TypeError`.

### Preconditioners in single precision

A preconditioner only has to be approximate, so its factors can be in `float32`
while the solver works in double precision. A solve takes the wider dtype of the
factors and the vector, which is double here. `si.mixed(M)` keeps it in the
dtype of `M`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(32, 32, 32)
b = np.ones(A.shape[0])
M = si.mixed(si.ilu0(A.astype(np.float32)))
x, info = si.fgmres(A, b, M=M, tol=1e-10)
```

It scales each column of the vector by a power of 2 to a largest entry between 0.5
and 1, rounds it to `M.dtype`, solves, and undoes the scaling in the dtype of the
vector. So the sizes of `b` and of the residuals do not matter. If the result is out of
range or tiny then, it solves once more with a smaller or larger scale. The real and
imaginary parts of a complex vector are separate columns for a real `M`.

`M` is any preconditioner with a `dtype`, on the CPU or on a GPU. The vector is a
NumPy array or a tensor on the CPU, or a tensor on the device of `M`. The result has
its dtype and device. It is complex for a complex `M`, and an integer vector gives the
floating point dtype of its product with `M`.

A preconditioner from `schurilu.distributed` raises `TypeError`. Let its local solvers be
mixed instead:
`dist.block_jacobi(A, lambda B: si.mixed(si.ilu0(B.astype(np.float32))))`.

Steps to a relative residual of `1e-10`, `1e-12` for PCG, with a random right-hand
side and FGMRES with restart 50:

| Matrix | Solver | Double | Single factors, double solves | `si.mixed` |
|---|---|---|---|---|
| 7-point Laplacian, 32³ | FGMRES, `ilu0` | 49 | 49 | 49 |
| 7-point Laplacian, 32³ | PCG, `fsai0` | 91 | 91 | 91 |
| af23560 | FGMRES, `ilut` | 29 | 29 | 29 |
| bcsstk14 | FGMRES, `ilut` | 20 | 20 | 20 |
| sherman3 | FGMRES, `ilu0` | 263 | 263 | 263 |
| sherman3 | FGMRES, `ilut` | 45 | 45 | 45 |

Close to the accuracy of double precision, single precision can cost some steps: with
a right-hand side of ones, PCG takes 75 steps in double precision and 81 with
`si.mixed`.

The solvers call `si.mixed(M)` as a Python function, which costs a few copies of the
vector in each step. On the CPU, factors in double precision were faster in our tests.

For an `M` on an Apple GPU, `pcg` and `fgmres` do not call it step by step. They
iterate on the GPU and compute only the residuals on the CPU, which changes the
step counts and the callback, see
[solvers on the Apple GPU](#solvers-on-the-apple-gpu). With `backend=`, several
right-hand sides, a complex system or an `A` that is not a sparse matrix they call
`si.mixed(M)` in every step as above, and each call also copies a vector to the GPU
and back.

### Tensors

`fgmres`, `fgmrez`, `pcg` and `solve` also run on PyTorch tensors, on the device
where they are. `A` is then a dense or sparse CSR tensor, or an object that maps
tensors to tensors and has `shape`, `dtype`, `device` and `tensors = True`. `b`
and `x0` are tensors on the same device, and so is `x`. `M` is a function or an
object with `solve` that takes and returns such tensors. `pcg` works in the widest
dtype of `A`, `M`, `b` and `x0`, and `fgmres` in that of `b` and `x0`, or in
`complex128` if `A`, `M` or `x0` is complex. `fgmrez` always works in `complex128`.
Functions get their vectors in this dtype. An object with a method `matmat` or with
`accepts_blocks = True` gets several columns at once, others one after another.

```python
import torch
import schurilu as si
from schurilu.utils import fd3d

device = "cuda" if torch.cuda.is_available() else "cpu"
A = fd3d(16, 16, 16)
T = torch.sparse_csr_tensor(torch.from_numpy(A.indptr), torch.from_numpy(A.indices),
                            torch.from_numpy(A.data), size=A.shape, device=device)
b = torch.ones(A.shape[0], dtype=torch.float64, device=device)
x, info = si.fgmres(T, b, M=lambda r: r / 6, tol=1e-8)
```

The iteration is that of [FGMRES over distributed rows](distributed-fgmres.md) on
one process, and the iteration counts are those of the serial solvers up to
rounding. Vectors stay on the device, and only inner products and norms reach the
host. For several right-hand sides these solvers have `method="pseudo"` only,
which is also what `"auto"` selects. `fgmres` solves 8 columns at a time, and with
a callback all at once. A column needs up to `2 * restart + 1` vectors of memory. For a tensor `A` in single precision the
solvers keep a copy of its values in double precision, for the residuals. Tensors
and the matrices of schurilu are scaled when their entries are near the limits of
the dtype, other objects are used as they are. A SciPy matrix, a NumPy array or a CPU plan of
`schurilu.parallel` keeps the solvers for host memory, which return NumPy arrays
for a CPU tensor `b` as well.

These solvers take their sums in double precision, so on an Apple GPU they raise
`NotImplementedError`. A matrix from `sip.SpMV(A, device="mps")` has
[solvers of its own](#solvers-on-the-apple-gpu) there.

### Several right-hand sides

`pcg`, `fgmres` and `fgmrez` accept `b` of shape `(n, k)`. They return `X` of the
same shape and an integer array `info` of length `k`.

```python
import numpy as np
from schurilu import ilu0, pcg
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
B = np.random.default_rng(0).standard_normal((A.shape[0], 8))
X, info = pcg(A, B, M=ilu0(A), tol=1e-8)
residual = np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)
print(info, residual)
```

- `tol` and `atol` take one number or a sequence of `k` numbers. Each column
  must meet its own tolerance. `x0` has the shape of `b`.
- The callback receives an array of `k` norms after each iteration.
- Zero, repeated and dependent columns are allowed.
- Callables, `LinearOperator` objects and SuperLU factors receive one vector
  at a time unless they accept blocks, see below. An exception for one column
  ends the whole call.

`method` selects the algorithm for two or more columns. A single column always
uses the standard one.

| `method` | Columns | Best for |
|---|---|---|
| `"block"` | share one Krylov space in groups of at most `block_size` (default 8) | most problems, above all slowly converging ones |
| `"pseudo"` | separate recurrences, only the products with `A` and `M` are shared | nearly exact preconditioners, results that must equal separate solves |

`"auto"`, the default, is `"block"`, or `"pseudo"` for extended precision. The input
does not show how hard a problem is, and `"block"` is the safer choice: in our tests
it took up to 2.4 times as long on easy problems, `"pseudo"` up to five times as
long on hard ones, and some problems converged only with `"block"`. If neither
converges, `"block"` can take about three times as long to reach `maxiter`. For many
solves with the same matrix, time both.

**`"block"`** needs fewer products with `A` and `M`, but more vector work for each.
`maxiter` and `restart` count block iterations. Results of the two backends agree
to the tolerance, not bit for bit. The groups have equal size and are solved one
after another. A larger `block_size` such as 16 can pay off for hard problems and
needs more memory.

In `pcg`, `M` should be Hermitian positive definite: `fsai0(A)`, or `ilu0(A)` and
`iluk(A)` of a Hermitian matrix with positive pivots. ILUT, ILUTP, ARMS, GeMSLR
and SuperLU are not Hermitian in general. `"block"` detects this and
orthogonalizes explicitly. That often converges but is not guaranteed to, so
check `info`.

In `fgmres`, a restart cycle stores up to `2 * restart * block_size` vectors, and a
column that does not converge returns its best iterate. With `deflation="step"`,
the default, each step applies `A` and `M` only to the directions whose residual
still exceeds the tolerance and keeps the others for later steps. `"restart"`
makes that choice once per cycle and `"rank"` leaves out only dependent
directions. Narrower blocks run longer cycles in the same memory.

**`"pseudo"`** stops each column by itself and matches a separate solve bit for
bit. The exception is `pcg` with the Python backend on a BLAS whose rounding depends
on memory alignment, such as Accelerate on Intel Macs, where two equal calls can
already differ in the last digits. The C++ backend computes the products for up to 8 columns at once where `A`
and `M` store enough entries per row to gain from it, and otherwise solves one
column after another. This choice does not affect the results. With a callback
all columns advance together, so FGMRES stores the bases of all `k` columns. A
finished column repeats its last norm.

**Operators that take several vectors at once.** `A` and `M` can receive an
`(n, w)` array in one call. A `LinearOperator` does so if it defines `matmat`.
For a function, or an `M` with a `solve` method, which comes before `matmat`,
set `accepts_blocks`. An object with `matvec` and `matmat` then receives these
arrays through `matmat`:

```python
def matvec(X):  # (n,) or (n, w)
    return A @ X

matvec.accepts_blocks = True
X, info = pcg(matvec, B, M=ilu0(A), tol=1e-8)
```

The array is stored by rows and has the working precision. The result must have
the same shape. `w` can change from call to call, for example when columns
finish, and a single vector always comes as `(n,)`. The Python backend passes
blocks only with `method="block"`. If the result for a block is rounded
differently than for single vectors, `"pseudo"` no longer matches separate
solves bit for bit.

The `solve` method of every preconditioner accepts `(n,)`, `(n, 1)` and
`(n, k)` arrays. ILU, ILUTP, FSAI(0), GeMSLR and two-level solves return a
vector for `(n, 1)`. ARMS, SuperLU and all solves on a GPU preserve the shape.
SuperLU returns the factor precision and supports complex right-hand sides with real factors. GeMSLR computes
nonempty low-rank corrections in at least double precision. Its
`LinearOperator` reports that precision.
