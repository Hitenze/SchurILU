# Getting started

This page installs SchurILU and walks through a first session: build a
sparse matrix, compute an incomplete LU factorization, look inside the
result, and use it to precondition a Krylov solver. Every example runs as
shown.

## Installation

SchurILU needs Python 3.8 or later, NumPy 1.20 or later and SciPy 1.6 or
later. Install it with pip, from a clone of the repository, or as pure
Python:

::: code-group

```sh [pip]
python -m pip install schurilu
```

```sh [from source]
git clone https://github.com/Hitenze/SchurILU
cd SchurILU
python -m pip install .
```

```sh [pure Python]
git clone https://github.com/Hitenze/SchurILU
cd SchurILU
SCHURILU_PURE_PYTHON=1 python -m pip install .
```

:::

- **pip.** Pip selects a compiled wheel when one matches your interpreter
  and platform. Python 3.8 and 3.9 use the Python implementation.
- **From source.** On Python 3.10 and later the build compiles the C++
  extension and needs a C++17 compiler. On macOS, install the Command
  Line Tools with `xcode-select --install`. Pip installs the build
  dependencies, including nanobind.
- **Pure Python.** `SCHURILU_PURE_PYTHON=1` (POSIX shell syntax) skips
  the extension, so no compiler is needed. Every method still works; the
  [kernels page](/guide/backends/#two-implementations) lists the few
  features that need the extension.

For development, install the test and example dependencies in editable
mode and run the test suite with both kernels:

```sh
python -m pip install -e ".[dev,examples]"
python -m pytest -q
SCHURILU_BACKEND=python python -m pytest -q
```

Interfaces for other languages are being developed separately and are
not covered here.

### Check the installation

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

`True` and `cpp` mean the compiled kernels are in use. A pure Python
installation prints `False` and `python`. Both give the same results;
see [kernels, data types and inputs](/guide/backends/).

## A first session

Each code block below is a complete script, so every block repeats its
imports and setup.

### 1. Build a test matrix

`schurilu.utils.fd3d(nx, ny, nz)` builds the finite difference Laplacian
on an `nx × ny × nz` grid with Dirichlet boundary conditions. It is
symmetric positive definite, with 6 on the diagonal and −1 for each
neighbour. `ny` and `nz` default to 1, so `fd3d(nx, ny)` gives the 2-D
Laplacian (4 on the diagonal) and `fd3d(nx)` the 1-D one (2 on the
diagonal).

```python
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
print(type(A).__name__, A.shape, A.nnz, A.dtype)
```

<!-- output -->
```text
csr_matrix (4096, 4096) 27136 float64
```

You can pass any SciPy sparse matrix or dense array instead; SchurILU
converts it to CSR without modifying it.

### 2. Factor it

[ILUT](/methods/ilut/) is a good first choice. It drops entries smaller
than `droptol` times a row scale (by default the mean magnitude of the
stored entries in that row of `A`) and keeps at most `lfil` entries per
row of each factor:

```python
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
M = si.ilut(A, droptol=1e-3, lfil=20)
print(M)
print("backend:", M.backend)
print("stored entries:", si.factor_nnz(M))
print(f"fill ratio: {si.factor_nnz(M) / A.nnz:.2f}")
print("replaced pivots:", M.n_pivot_replaced)
```

<!-- output -->
```text
ILUResult(n=4096, nB=4096, nnz(L)=76841, nnz(U)=77820, dtype=float64)
backend: cpp
stored entries: 158757
fill ratio: 5.85
replaced pivots: 0
```

The factors store almost 6 times as many entries as `A`. The fill ratio
`factor_nnz(M) / A.nnz` is the usual measure of memory cost.

### 3. Look inside the result

`M` is an [`ILUResult`](/reference/api/#iluresult). It stores the strict
triangles of the factors and the reciprocals of the pivots:

| Attribute or method | Meaning |
| --- | --- |
| `M.L` | Strict lower triangle of $L$ (CSR); the unit diagonal is implied. |
| `M.U` | Strict upper triangle of $U$ (CSR). |
| `M.D` | Reciprocal pivots $1/u_{ii}$. |
| `M.nnz` | `L.nnz + U.nnz`; [`factor_nnz`](/reference/api/#factor_nnz) also counts the pivots. |
| `M.backend` | Kernels used by `solve`: `"cpp"` or `"python"`. |
| `M.solve(b)`, `M(b)` | Apply $(LU)^{-1}$ to `b`. |
| `M.to_linear_operator()` | The same action as a SciPy `LinearOperator`. |
| `M.to_complete()` | $L$ and $U$ with their diagonals restored. |

The factorization is incomplete: $A = LU - R$, where $R$ holds what was
dropped. You can measure $R$, and check that the three ways of applying
the preconditioner agree:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import norm
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
M = si.ilut(A, droptol=1e-3, lfil=20)
L, U = M.to_complete()
print(f"||A - LU|| / ||A|| = {norm(A - L @ U) / norm(A):.1e}")

b = np.random.default_rng(0).standard_normal(A.shape[0])
z = M.solve(b)
print(np.array_equal(z, M(b)), np.array_equal(z, M.to_linear_operator() @ b))
```

<!-- output -->
```text
||A - LU|| / ||A|| = 4.4e-03
True True
```

The [partial ILU](/methods/partial-ilu/) page describes the extra
attributes `E`, `F` and `S` that appear when you factor only part of the
matrix.

### 4. Solve with FGMRES

Pass the factorization to [`fgmres`](/solvers/fgmres/) as `M`. FGMRES
applies it as a right preconditioner. With the C++ backend the whole
iteration then runs in C++:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)

history = []
x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
print(f"info={info}  iterations={len(history)}  relative residual={residual:.1e}")

history = []
x, info = si.fgmres(A, b, tol=1e-8, restart=30, callback=history.append)
print(f"without a preconditioner: iterations={len(history)}")
```

<!-- output -->
```text
info=0  iterations=10  relative residual=3.9e-09
without a preconditioner: iterations=87
```

The solver returns the solution and an integer `info`:

| `info` | Meaning |
| --- | --- |
| `0` | Converged: the recomputed residual satisfies `norm(b - A @ x) <= max(atol, tol * norm(b))`. |
| positive | Not converged within `maxiter` iterations; the value is the number of iterations performed. |

`tol` defaults to `1e-6` and `atol` to zero. `maxiter` (default 1000)
counts iterations across restarts, and `restart` (default 20) is the
size of the Krylov subspace.

### 5. Read the history

The callback receives the absolute residual norm after every iteration:
the solver's estimate within a restart cycle, and the recomputed true
residual at the end of a cycle. Divide by the norm of `b` to see the
relative reduction:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)
history = []
x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
print(" ".join(f"{r / np.linalg.norm(b):.0e}" for r in history))

x, info = si.fgmres(A, b, M=M, tol=1e-8, maxiter=5)
print("maxiter=5: info =", info)
```

<!-- output -->
```text
3e-02 9e-03 3e-03 5e-04 7e-05 1e-05 2e-06 3e-07 4e-08 4e-09
maxiter=5: info = 5
```

On average, each iteration reduces the residual by a factor of seven here.
With `maxiter=5` the solver stops early and reports `info = 5`.

### 6. Use SciPy's solvers

SciPy's Krylov solvers take the preconditioner as a `LinearOperator`.
`to_linear_operator()` wraps `M.solve`:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import gmres
from schurilu.utils import fd3d

A = fd3d(16, 16, 16)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)

steps = []
x, info = gmres(A, b, M=M.to_linear_operator(), rtol=1e-8, restart=30,
                callback=steps.append, callback_type="pr_norm")
residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
print(f"info={info}  iterations={len(steps)}  relative residual={residual:.1e}")
```

<!-- output -->
```text
info=0  iterations=11  relative residual=6.9e-10
```

The counts are close but not directly comparable: SciPy's `gmres`
preconditions from the left and its callback reports the relative
*preconditioned* residual, while `fgmres` preconditions from the right
and reports the true residual. SciPy also counts `maxiter` in restart
cycles. The keyword `rtol` needs SciPy 1.12 or later; older versions call
it `tol`. A SciPy solver also calls back into Python at every
iteration, an overhead that `fgmres` avoids when you pass `M` directly.

### 7. Watch for replaced pivots

ILU without pivoting can meet a zero or tiny pivot. SchurILU then
replaces it by a small value with the same sign (positive for an exact
zero), warns once with a `RuntimeWarning`, and records the count.
Here the first diagonal entry
of a small matrix is set to zero:

```python
import warnings
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12).tolil()
A[0, 0] = 0
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    M = si.ilu0(A.tocsr())
print(caught[0].message)
print(M.n_pivot_replaced, M.first_pivot_replaced)
```

<!-- output -->
```text
ilu0: replaced 1 zero or tiny pivot(s), first in row 0
1 0
```

A few replacements are often harmless; many usually mean a poor
preconditioner. [Choosing a preconditioner](/guide/choosing-a-preconditioner/)
lists remedies such as reordering and pivoting.

## Next steps

- [Overview](/guide/): how the pieces fit together.
- [Choosing a preconditioner](/guide/choosing-a-preconditioner/): which
  method to try first and how to tune it.
- [Kernels, data types and inputs](/guide/backends/): backends,
  precision and complex systems.
- [Using several CPU threads](/guide/parallel/): the same
  preconditioners on PyTorch's thread pool.
- [Several right-hand sides](/solvers/block/): solve for all columns of
  a matrix `B` in one call.
- [Primer](/primer/): the ideas behind Krylov methods and incomplete
  factorizations.
