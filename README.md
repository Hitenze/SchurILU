# SchurILU

A NumPy/SciPy-based library for **incomplete LU preconditioners with explicit Schur complement support**, designed to provide a clean, reproducible ILU baseline for research in iterative solvers and learning-based preconditioning.

## Overview

SchurILU focuses on:

- Well-defined **ILU(0) / ILU(k) / ILUT** implementations
- **Partial / two-level ILU** on block-partitioned systems
- **GeMSLR**: General Multilevel Schur Low-Rank preconditioner
- Work with SciPy's Krylov solvers

This library is intended as a transparent, research-friendly reference implementation. The factorizations and triangular solves also ship as compiled C++ kernels (built with nanobind) that give the same results as the Python code, about 100x faster; the Python code remains the readable reference and the fallback where no compiled wheel exists.

> **Status: Alpha (v0.1.x)**
>
> This is early-stage research code. APIs may change between minor versions.
> Tested primarily on real SPD and general non-singular matrices.
> Bug reports and PRs are welcome -- see [Issues](https://github.com/Hitenze/SchurILU/issues).

## Installation

```bash
pip install schurilu
```

Or install from source:

```bash
git clone https://github.com/Hitenze/SchurILU.git
cd SchurILU
pip install -e .
```

Wheels with the compiled kernels are built for Linux (x86_64, aarch64),
macOS (Intel, Apple silicon) and Windows (x86_64, ARM64) on Python 3.10 and
newer. Elsewhere, including Python 3.8 and 3.9, pip installs the pure-Python
package, which gives the same results more slowly. Building from source needs a
C++17 compiler; without one the pure-Python package is installed. Set
`SCHURILU_PURE_PYTHON=1` to build the pure-Python package on purpose.

### Choosing the kernels

```python
import schurilu
schurilu.get_backend()          # "cpp" when the compiled kernels are installed
schurilu.set_backend("python")  # use the pure-Python reference code
with schurilu.use_backend("python"):
    M = schurilu.ilut(A)
```

The environment variable `SCHURILU_BACKEND=python` does the same at import.

For development (includes pytest):

```bash
pip install -e ".[dev]"
```

## Features

### ILU Factorizations

- **ilu0**: ILU(0) with no fill-in
- **iluk**: ILU(k) with level-based fill (Saad, Alg. 10.5)
- **ilut**: ILUT with threshold-based dropping

All factorizations support:
- Schur complement computation (partial factorization)
- float32, float64, complex64, complex128
- CSR sparse matrix input

ILU uses a pivot floor of `max(tiny, eps * row_max)` in the factor's real
precision. `row_max` is the largest magnitude in the original row, or 1 for
an all-zero row. Smaller pivots are raised to the floor with their phase
preserved. A zero pivot takes the positive floor.

### FSAI0 Preconditioner

- **fsai0**: Factorized Sparse Approximate Inverse (pattern from A)
  - Builds the approximate inverse `L.conj().T @ L` from the sparsity pattern of A
  - Supports real symmetric and complex Hermitian positive definite matrices

### GeMSLR Preconditioner

- **GeMSLR**: General Multilevel Schur Low-Rank preconditioner
  - Multilevel domain decomposition via spectral graph partitioning
  - ILU factorization on interior blocks
  - Low-rank correction for Schur complement approximation
  - Arnoldi-based eigenvalue computation for optimal correction

> **Note on parallelism**: The GeMSLR algorithm is designed for parallel execution -- the interior blocks at each level are independent and can be factored/solved in parallel. This pure-Python implementation is sequential; for production HPC use, see [parGeMSLR](https://github.com/Hitenze/pargemslr).

### Reordering

- **multilevel_partition**: Spectral k-way partitioning for multilevel ordering
- **spectral_kway**: Recursive spectral bisection using Fiedler vector
- **unweighted_laplacian**: Graph Laplacian construction
- **connected_components**: Graph connectivity analysis

- **rcm**, **amd**, **nested_dissection**, **reorder**: fill-reducing orderings
  on the pattern of A + A^T; `permute(A, p)` returns `A[p][:, p]`. AMD and
  nested dissection run in the compiled extension.

> **Note**: The built-in spectral partitioner is a naive implementation for research/prototyping. For better partition quality, consider using METIS and passing a custom permutation to `GeMSLR(A, p=your_perm, lev_ptr=your_lev_ptr)`.

### SuperLU for small drop tolerances

`superlu(A, droptol=1e-4, ordering="nd")` reorders A and factors it with the
SuperLU that ships in SciPy (`spilu`, or `splu` when `droptol=None`). With a
nested dissection ordering this is usually faster than ILUT for drop
tolerances of 1e-4 and below.

### Krylov Solvers

- **fgmres**: Flexible GMRES (real)
- **fgmrez**: Flexible GMRES (complex)
- **pcg**: Preconditioned Conjugate Gradient
- **planczos**: Preconditioned Lanczos for eigenvalue estimation

`pcg`, `fgmres`, and `fgmrez` return `info=0` when the recomputed Euclidean
residual satisfies `||b - A x|| <= max(atol, tol * ||b||)`. Both tolerances
must be finite and nonnegative. The defaults are `tol=1e-6` and zero
absolute tolerance. For `b=0`, only `atol` contributes.

## Usage

```python
import numpy as np
from schurilu import ilu0, iluk, ilut, fgmres, pcg
from schurilu.utils import fd3d

# Create a 3D Laplacian matrix (10x10x10 grid)
A = fd3d(10, 10, 10)

# ILU factorization
ilu = ilu0(A)

# Solve with preconditioned GMRES
b = np.ones(A.shape[0])
x, info = fgmres(A, b, M=ilu, tol=1e-10)

# Solve with preconditioned CG (for SPD matrices)
x, info = pcg(A, b, M=ilu, tol=1e-10)
```

Rotated anisotropic 2D Laplacian (9‑point):

```python
import numpy as np
from schurilu import fgmres
from schurilu.utils import rlap2d

# 2D rotated anisotropic Laplacian on a 64x64 interior grid
nx, ny = 64, 64
epsilon = 3.0       # anisotropy ratio (>0)
theta = np.pi / 6   # rotation angle (radians)

A = rlap2d(nx, ny, epsilon=epsilon, theta=theta)

# Solve Au = b with a simple ILU(0) preconditioner
from schurilu import ilu0
pre = ilu0(A)
b = np.ones(A.shape[0])
u, info = fgmres(A, b, M=pre, tol=1e-10)
```

FSAI0 (factorized sparse approximate inverse) preconditioner:

```python
import numpy as np
from schurilu import fgmres, fsai0
from schurilu.utils import fd3d

# SPD test matrix (e.g., 2D Laplacian)
A = fd3d(64, 64, 1)

# Build FSAI0 from A's sparsity pattern
pre = fsai0(A)

# Use with GMRES/FGMRES
b = np.ones(A.shape[0])
x, info = fgmres(A, b, M=pre, tol=1e-10)
```

### Schur Complement

```python
# Partial factorization with Schur complement
nB = 50  # Size of B block
result = ilu0(A, nB=nB)

# Access Schur complement
S = result.S  # Schur complement matrix
E = result.E  # Transformed lower-left block (E_orig * U_B^{-1})
F = result.F  # Transformed upper-right block (L_B^{-1} * F_orig)
```

### ILU with Fill-in Control

```python
# Level-based fill
result = iluk(A, lfil=2)  # Allow fill up to level 2

# Threshold-based dropping
result = ilut(A, droptol=1e-4, lfil=20)
```

### GeMSLR Preconditioner

```python
from schurilu import GeMSLR, fgmres

# Create GeMSLR preconditioner with automatic spectral partitioning
pre = GeMSLR(A, nlev=3, k=4, droptol=1e-3, rank_k=10)

# Solve with FGMRES
x, info = fgmres(A, b, M=pre, tol=1e-10)

# Disable threshold dropping and allow all block fill
pre = GeMSLR(A, nlev=2, k=2, droptol=0.0, lfil=A.shape[0], rank_k=50,
             arnoldi_tol=1e-14, arnoldi_maxiter=100)
```

Key parameters:
- `nlev`: Number of levels in the multilevel hierarchy
- `k`: Number of partitions per level (must be power of 2)
- `droptol`: ILUT magnitude threshold. At zero, the per-row fill limit `lfil` still applies.
- `rank_k`: Target rank for low-rank correction
- `theta`: Spectrum shift (default 0). Omitted Schur modes receive a factor of `1 / (1 - theta)`.

## API Reference

### ILUResult

All ILU functions return an `ILUResult` object with:

**Attributes:**
- `L`: Lower triangular factor (n x n sparse matrix, unit diagonal not stored)
- `D`: Diagonal stored as inverse (1/d_ii). For partial factorization, only `D[:nB]` is valid.
- `U`: Upper triangular factor (n x n sparse matrix, diagonal not stored)
- `E`, `F`, `S`: Schur complement parts (only present if `nB < n`). Note: `E` stores `E_orig * U_B^{-1}` and `F` stores `L_B^{-1} * F_orig`, not the original blocks.
- `n`: Matrix dimension
- `nB`: Size of B block (`nB == n` for full factorization)

**Methods:**
- `solve(b)`: Apply preconditioner. For partial factorization, solves only the B-block; the C-block is passed through unchanged.
- `to_linear_operator()`: Convert to scipy LinearOperator (n x n).
- `to_complete()`: Returns `(L_complete, U_complete)` with diagonals restored. Returns (nB x nB) matrices containing only the B-block factors.

### GeMSLR

The `GeMSLR` class provides a multilevel Schur low-rank preconditioner:

**Attributes:**
- `n`: Matrix dimension
- `nlev`: Number of levels in hierarchy
- `p`: Permutation array
- `lev_ptr`: Level pointers

**Methods:**
- `solve(b)`: Apply preconditioner
- `to_linear_operator()`: Convert to scipy LinearOperator

**Properties:**
- `nnz`: Total nonzeros in preconditioner
- `nnz_ilu`: Nonzeros in ILU factors
- `nnz_lowrank`: Nonzeros in low-rank corrections
- `fill_factor()`: Ratio of preconditioner nnz to original matrix nnz

### arnoldi

Low-level Arnoldi iteration for computing dominant eigenvalues:

```python
V, H, m, iters = arnoldi(matvec, n, neig=5, tol=1e-12, maxiter=600)
```

**Parameters:**
- `matvec`: Callable for matrix-vector product
- `n`: Matrix dimension
- `neig`: Target number of eigenvalues
- `tol` sets the absolute invariant-subspace residual threshold for early stopping.
- `maxiter`: Maximum iterations

**Returns:**
- `V`: Ritz vectors (n x m)
- `H`: Real quasi-triangular Schur form (m x m)
- `m`: Number of retained Ritz values, including when the iteration limit is reached
- `iters`: Total iterations performed

## Testing

```bash
pytest tests/ -v
SCHURILU_BACKEND=python pytest tests/ -q   # the pure-Python kernels
```

`tests/test_backend_equivalence.py` checks that the compiled and pure-Python
kernels give the same factors and solves.

## Examples

The `examples/` directory contains runnable scripts:

| Example | Description |
|---------|-------------|
| `01_ilu_basics.py` | ILU factorizations and sparsity visualization |
| `02_preconditioned_gmres.py` | FGMRES convergence with ILU preconditioners |
| `03_gemslr_preconditioner.py` | GeMSLR multilevel preconditioner comparison |

Run with:

```bash
pip install matplotlib  # for visualization
python examples/01_ilu_basics.py
```

## Related Publications

The design of SchurILU is informed by the following works:

- T. Xu, R. Li, and D. Osei-Kuffuor, "A Two-level GPU-Accelerated Incomplete LU Preconditioner for General Sparse Linear Systems," *International Journal of High Performance Computing Applications*, 39(3):424-442, 2025.

- T. Xu, V. Kalantzis, R. Li, Y. Xi, G. Dillon, and Y. Saad, "parGeMSLR: A Parallel Multilevel Schur Complement Low-Rank Preconditioning and Solution Package for General Sparse Matrices," *Parallel Computing*, 113:102956, 2022.

If you use SchurILU in academic work, please consider citing the relevant papers above. An official SchurILU citation will be provided once available.

## License

MIT License

## Release provenance

All 17 Python files in the PyPI 0.1.1 wheel match commit
`0221d146d22132d5370de7215c53dca23d7d6694` byte for byte.
The `v0.1.1` tag points to `61b739132ad0eaa8afe66cd6c979ab10f108ce5c`
and matches 12 of those files.
