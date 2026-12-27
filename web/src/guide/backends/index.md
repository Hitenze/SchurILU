# Kernels, data types and inputs

SchurILU implements its algorithms twice: once in Python with NumPy and
SciPy, and once in C++ behind a compiled extension. This page explains
how to choose between the two, which matrices and data types the
functions accept, and how real and complex arithmetic are handled.

## Two implementations

Both implementations run the same algorithm with the same parameters.
The choice affects speed, not the method: `ilut` drops the same entries
whichever kernel computes it. Where results must agree closely, the
Python kernels evaluate in the same order as the C++ kernels (for
example, complex division by Smith's method and sums accumulated in four
interleaved partial sums). On the matrix below, the two ILUT factors are
identical. The [block solvers](/solvers/block/) for several right-hand
sides are the exception: their two implementations agree to the requested
tolerance only.

| Method | Implementation |
| --- | --- |
| `ilu0`, `iluk`, `ilut`, `iluc`, `ilutp`, triangular and two-level solves | Python or C++ |
| `arms` | Python or C++ reduction and solves. The `arms(variant="armsc")` level loop calls the selected ordering, permutation and partial ILUT kernels. |
| `fsai0` | Python or C++ local factorizations and inverse application, with the same positive definiteness checks. |
| `GeMSLR` | Python or C++ block extraction, ILU, Schur action and recursive solve. Partitioning is selected separately. |
| `fgmres`, `fgmrez`, `pcg`, `planczos`, `arnoldi` | Python or C++ iterations. SciPy solves the small projected eigenproblems and provides the BLAS and LAPACK routines of block FGMRES. |
| `ddpq`, RCM, AMD, nested dissection, `permute` | Python or C++. RCM uses SciPy in Python mode. |
| k-way and spectral partitioning | k-way requires the extension. Spectral partitioning uses Python and SciPy. |
| `superlu` | SciPy's `spilu` or `splu` |

Each kernel runs on one thread. [`schurilu.parallel`](/guide/parallel/),
which needs PyTorch, runs the compiled kernels on several CPU threads. Its
results are the same except in a
[few cases](/guide/parallel/#comparison-with-the-serial-functions).
The compiled kernels release Python's global interpreter lock while they work.

## Checking the installation

`schurilu.backend.compiled_available()` tells you whether the extension
loaded, and `get_backend()` which kernels an ordinary call uses:

```python
import schurilu as si

print(si.backend.compiled_available())
print(si.get_backend())
```

<!-- output -->
```text
True
cpp
```

A pure Python installation prints `False` and `python`. The examples on
this page that pass `backend="cpp"` need the extension.

## Choosing kernels for one call

Every function that has two implementations takes a keyword-only
`backend` argument: `"auto"`, `"python"` or `"cpp"`. A factorization
remembers the kernels it used in its `backend` attribute and uses them
again for `solve`, `__call__` and `to_linear_operator`. The Krylov solver
can use a different backend from the preconditioner.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12)
b = np.random.default_rng(0).standard_normal(A.shape[0])
P = si.ilut(A, droptol=1e-3, backend="python")
C = si.ilut(A, droptol=1e-3, backend="cpp")
print(P.backend, C.backend)
print("identical factors:", (P.L != C.L).nnz == 0 and (P.U != C.U).nnz == 0)

x, info = si.fgmres(A, b, M=P, backend="cpp")
print("info:", info)
```

<!-- output -->
```text
python cpp
identical factors: True
info: 0
```

Names are case-insensitive, and `"c++"` and `"compiled"` mean `"cpp"`,
`"py"` and `"pure"` mean `"python"`. Any other name raises `ValueError`.

## What "auto" means

`"auto"` picks C++ when the extension is loaded and the working type is
one of `float32`, `float64`, `complex64` or `complex128`, and Python
otherwise. It never changes the algorithm or its dropping parameters.
An explicit `"cpp"` is strict: it raises `ImportError` when the extension
is missing and `TypeError` for an unsupported working type.

A few choices are made separately from `backend`:

- `GeMSLR(partition="auto")` uses the compiled k-way partitioner whenever
  the extension is available, even with `backend="python"`. Set
  `partition="spectral"` for the same partitioning method on every
  installation. For the same partition, compute it once and pass `p` and
  `lev_ptr`; see [partitioners](/methods/gemslr/#partitioners).
- `superlu` always calls SciPy.
- `rcm` with the Python backend calls SciPy's `reverse_cuthill_mckee`,
  which can return a different (equally valid) ordering from the C++
  version. Reuse one permutation when you compare factorizations.

## A backend for a block of code

`use_backend` is a context manager. Inside the `with` block, calls
without a `backend` argument use the given kernels:

```python
import threading
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12)
with si.use_backend("python"):
    print("inside:", si.get_backend(), si.ilu0(A).backend)
    worker = threading.Thread(target=lambda: print("other thread:", si.get_backend()))
    worker.start()
    worker.join()
print("after:", si.get_backend())
```

<!-- output -->
```text
inside: python python
other thread: cpp
after: cpp
```

The setting is stored in a `contextvars.ContextVar`, so it belongs to the
current thread or asyncio task. A thread started inside the block does
not see it in standard CPython builds and uses the process default. An
asyncio task copies the context when it is created, so a task created
inside the block keeps the setting:

```python
import asyncio
import schurilu as si


async def report(label):
    await asyncio.sleep(0)
    print(label, si.get_backend())


async def main():
    with si.use_backend("python"):
        await asyncio.create_task(report("task created inside:"))
    await asyncio.create_task(report("task created outside:"))


asyncio.run(main())
```

<!-- output -->
```text
task created inside: python
task created outside: cpp
```

Blocks nest: the innermost `use_backend` wins.

## The default backend

Outside any `use_backend` block, the process default applies. It starts
as the value of the environment variable `SCHURILU_BACKEND`, or `"auto"`
when it is not set:

```sh
SCHURILU_BACKEND=python python -c "import schurilu; print(schurilu.get_backend())"
```

The variable is read once at import and checked at first use, so a
misspelled value raises `ValueError` on the first call. `set_backend`
changes the default for the whole process:

```python
import schurilu as si

si.set_backend("python")
print(si.get_backend())
si.set_backend("auto")
print(si.get_backend())
```

<!-- output -->
```text
python
cpp
```

`get_backend()` reports what an omitted `backend` resolves to, so it
returns `"cpp"` or `"python"`, never `"auto"`.

## Keeping the iteration in C++

`fgmres`, `fgmrez`, `pcg` and `planczos` accept many kinds of operators.
With the C++ backend, the whole iteration stays in C++ when `A` is a
sparse or dense matrix and `M` is a SchurILU object built with the C++
backend (`ILUResult`, `ILUTPResult`, `TwoLevel`, `FSAI0Result`,
`ARMSResult`, `GeMSLR`) or a sparse or dense matrix. Anything else, such
as a Python function, a SciPy `LinearOperator`, a `SuperLUResult` or a
factor built with `backend="python"`, is called back into Python at each
application. A `TwoLevel` stays in C++ except for its Schur complement
solver, which is called back into Python unless it is one of the objects
above or a matrix. The answer is the same; only the overhead differs:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)

calls = []


def apply(v):
    calls.append(1)
    return M.solve(v)


x1, info1 = si.fgmres(A, b, M=apply, tol=1e-8, restart=30)
x2, info2 = si.fgmres(A, b, M=M, tol=1e-8, restart=30)
print("Python calls with a callable:", len(calls))
print("same solution:", np.array_equal(x1, x2))
```

<!-- output -->
```text
Python calls with a callable: 10
same solution: True
```

## Accepted matrices

Functions that take a matrix accept:

- any SciPy sparse matrix or sparse array, in any format (CSR, CSC, COO,
  LIL, BSR, DIA, DOK), and
- a dense NumPy array or anything `scipy.sparse.csr_matrix` can convert,
  such as a nested list.

The input is converted to canonical CSR (sorted column indices, no
duplicates) and is never modified. Duplicate entries of a non-canonical
matrix are summed in at least double precision before the cast to the
working type. Factorizations then check that the matrix is square
(`ValueError` otherwise) and that every entry is finite *in the working
precision*: NaN, Inf, or a value that overflows when cast to `float32`
raises `ValueError`.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12)
bad = A.copy()
bad[0, 0] = 1e300
for call in (lambda: si.ilut(A[:, :10]),
             lambda: si.ilut(bad, dtype=np.float32),
             lambda: si.ilut(A.astype(complex), dtype=np.float64)):
    try:
        call()
    except ValueError as error:
        print(error)
```

<!-- output -->
```text
Matrix A must be square, got shape (144, 10)
array must not contain infs or NaNs after conversion to float32
A is complex but dtype float64 is real
```

Explicitly stored zeros are kept. They belong to the sparsity pattern
used by ILU(0) and ILU(k), and they count in ILUT's default row scale,
the mean magnitude of the row's stored entries (`row_scale="mean"`).
Call `A.eliminate_zeros()` first if you do not want that. (`ddpq` and
the ITSOL variant of `arms` remove them internally.)

### Skipping the checks {#skipping-the-checks}

Two checks run by default and can be switched off, for example when you
time the setup:

- **`check_finite=False`**, for every factorization, skips the search for
  NaN and Inf in `A`. Use it only when you know that `A` is finite.
- **`check_stability=False`** skips a trial solve on the factored leading
  block. After factoring, `ilu0`, `iluk`, `ilut`, `iluc` and `ilutp` use
  the pivot magnitudes as the right-hand side so the scale of the matrix
  cancels out. They probe large and small pivots separately if necessary.
  Overflow or excessive growth with finite factors triggers a warning
  about an
  [unstable factorization](/primer/incomplete-factorizations/#stability).
  `GeMSLR` and `arms(variant="armsc")` do this for the ILU factors they
  build. The check usually costs one application of the preconditioner and
  does not change the factors.

Each multiplier of this bidiagonal matrix is $-10^{10}$, so the factors are
finite but the forward solve grows by $10^{10}$ per row:

```python
import warnings
import numpy as np
import schurilu as si
from scipy.sparse import eye

A = eye(40) - 1e10 * eye(40, k=-1)
for check in (True, False):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        M = si.ilu0(A, check_stability=check)
    print(f"check_stability={check}: {len(caught)} warning(s), "
          f"largest multiplier {np.abs(M.L.data).max():.0e}")
```

<!-- output -->
```text
check_stability=True: 1 warning(s), largest multiplier 1e+10
check_stability=False: 0 warning(s), largest multiplier 1e+10
```

## Data types

The working type of a factorization is its `dtype` argument, or the type
of `A` when `dtype` is omitted. Boolean and integer matrices default to
`float64`. A complex matrix with a real `dtype` raises `ValueError`.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12)
print(si.ilut(A).dtype, si.ilut(A, dtype=np.float32).dtype)
print(si.ilut(A.astype(np.int64)).dtype)
print(si.ilut(fd3d(12, 12, shift=0.5j)).dtype)
```

<!-- output -->
```text
float64 float32
float64
complex128
```

The supported working types are `float32`, `float64`, `complex64` and
`complex128`; the C++ kernels support exactly these. `float32` halves the
memory of the stored values (the index arrays do not change).
`solve(b)` computes in the common type of the
factor and `b`. There are two exceptions: a `superlu` factor keeps its own
precision, and `arms` solves in at least double precision.

The Krylov solvers choose their working precision from the vectors:

- `fgmres` uses the type of `b` and `x0`, at least `float32`; if `A`, `M`
  or `x0` is complex it switches to `complex128`.
- `fgmrez` always works in at least `complex128`.
- `pcg` and `planczos` use the common type of `A`, `b` and `M`, at least
  `float32`.

So a `float32` right-hand side gives a single-precision iteration. For a
tolerance below single-precision roundoff, pass a `float64` right-hand
side:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12, dtype=np.float32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A)
x, info = si.fgmres(A, b.astype(np.float32), M=M, tol=1e-5)
print(x.dtype, info)
x, info = si.fgmres(A, b, M=M, tol=1e-10)
print(x.dtype, info)
```

<!-- output -->
```text
float32 0
float64 0
```

## Complex systems

Every factorization accepts complex matrices. Replaced pivots keep their
complex phase, and inner products are conjugated. `fgmres` solves a
complex system when `A`, `b`, `M` or `x0` is complex. Use `fgmrez` when
the matrix and right-hand side are real but the preconditioner produces
complex values: `fgmres` rejects that with a `TypeError`.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12, shift=0.1 + 0.5j)
b = np.random.default_rng(0).standard_normal(A.shape[0])
x, info = si.fgmres(A, b, M=si.ilut(A, droptol=1e-3), tol=1e-10)
print(A.dtype, x.dtype, info)

R = fd3d(12, 12)
x, info = si.fgmrez(R, b, M=lambda v: v.astype(complex))
print(x.dtype, info)
```

<!-- output -->
```text
complex128 complex128 0
complex128 0
```

For a two-level solve on a real system with a complex Schur complement
solver, pass complex factors, or wrap the solver in a `LinearOperator`
with a complex `dtype`; see [partial ILU](/methods/partial-ilu/).
