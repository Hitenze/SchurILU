# SchurILU

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy 1.20+](https://img.shields.io/badge/NumPy-1.20%2B-167B9A?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy 1.6+](https://img.shields.io/badge/SciPy-1.6%2B-654FF0?logo=scipy&logoColor=white)](https://scipy.org/)
[![Optional C++17 backend](https://img.shields.io/badge/C%2B%2B17-optional-B85C00?logo=cplusplus&logoColor=white)](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#choosing-the-kernels)
[![MIT and LGPL-2.1-only](https://img.shields.io/badge/License-MIT%20%2B%20LGPL--2.1--only-218739)](#licensing)

SchurILU provides classical and multilevel incomplete LU (ILU) preconditioners
for sparse linear systems in Python, Rust, Julia, C and C++. With partial ILU, you can change the
Schur complement solver while reusing the interior factors and coupling blocks.

[Usage guide](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md) · [Examples](https://github.com/Hitenze/SchurILU/tree/main/examples) · [Methods](#methods) · [Related papers](#related-papers)

## Installation

```bash
python -m pip install schurilu
```

SchurILU requires Python 3.8+, NumPy and SciPy. Pip selects a compiled
wheel when one matches your interpreter and platform. Python 3.8 and 3.9
use the Python implementation. To check the active backend, run
`python -c "import schurilu; print(schurilu.get_backend())"`.

For a local source build, run `python -m pip install .`. On Python 3.10+
the extension requires a C++17 compiler. On macOS, install the Command Line
Tools with `xcode-select --install`. Pip installs the build dependencies,
including nanobind. To build without a compiler on Linux or macOS, use
`SCHURILU_PURE_PYTHON=1 python -m pip install .`.

Two extras add parallelism on Python 3.10+.

| Extra | Runs on | Adds |
|---|---|---|
| `parallel` | CPU threads of one process | PyTorch |
| `distributed` | MPI processes, each with its own threads | PyTorch and mpi4py |

First install the PyTorch build you need, then the extra. If you don't need
a GPU, use the CPU build:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "schurilu[distributed]"    # or schurilu[parallel]
```

From this checkout, use `".[distributed]"` in the second line. For a GPU or
another build, install PyTorch from pytorch.org first. On Linux x86-64, the
second line alone would pull the CUDA build from PyPI, about 5 GB.
`distributed` also needs an MPI library such as Open MPI or MPICH. On a
cluster, load the installed one before you install mpi4py.

The [parallel interface](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#parallel-cpu-preconditioners),
`import schurilu.parallel as sip`, uses PyTorch's CPU threads for sparse
products, Krylov solvers, ILU, FSAI, ARMS and GeMSLR. With a CUDA build of
PyTorch, `sip.SpMV(A, device="cuda")` puts a matrix on an
[NVIDIA GPU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#matrices-on-an-nvidia-gpu)
for products, FSAI(0), ILU(0) and triangular solves. On a Mac, `device="mps"`
does so on the [Apple GPU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#matrices-on-an-apple-gpu)
in single precision, where PCG and FGMRES can iterate as well. The
[distributed interface](https://github.com/Hitenze/SchurILU/blob/main/docs/distributed.md),
`from schurilu import distributed as dist`, spreads the rows of a matrix over
MPI processes. The base install keeps its NumPy and SciPy dependencies.

## Usage

### ILUT with flexible GMRES

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(10, 10, 10)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)
x, info = si.fgmres(A, b, M=M, tol=1e-10)

residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
print(f"backend={M.backend}, info={info}, relative residual={residual:.2e}")
```

`info == 0` indicates convergence in the original system. Both calls accept
[`backend`](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#choosing-the-kernels) values `"auto"` (default), `"python"` and `"cpp"`.
With the C++ backend, pass `M` directly to avoid a Python callback at each
iteration. For SciPy solvers, use `M.to_linear_operator()`.

### Compare two Schur complement solvers

Use one column of a 32 × 32 grid as the interface and order its unknowns last.
Partial ILU(0) eliminates the first `nB` unknowns and returns the approximate
Schur complement in `f.S`.

```python
import numpy as np
import schurilu as si
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from schurilu.utils import fd3d

A = fd3d(32, 32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
interface = np.arange(A.shape[0]) % 32 == 16
p = np.argsort(interface, kind="stable")
f = si.ilu0(si.permute(A, p), nB=np.count_nonzero(~interface))

diagonal = f.with_schur_solver(diags(1 / f.S.diagonal()), p=p)
direct = f.with_schur_solver(splu(f.S.tocsc()), p=p)

for name, M in [("Diagonal", diagonal), ("Sparse LU", direct)]:
    history = []
    x, info = si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
    print(f"{name}  iterations={len(history)}  info={info}")
```

On this grid, FGMRES(30) takes **37 iterations** with diagonal scaling.
With sparse LU it converges in **29 iterations**, before the first restart.

## Rust, Julia, C and C++

Each example factors a 3-D Laplacian with ILUT and solves it with FGMRES.
Every language calls the same C++ kernels: the factors agree bit for bit.

<details>
<summary><b>Rust</b></summary>

```bash
cargo add schurilu --git https://github.com/Hitenze/SchurILU
```

Cargo compiles the kernels with your C++17 compiler. Add `--features itsol`
for ILUTP and ARMS.

```rust
use schurilu::{CsrMatrix, Error, Fgmres, Ilut, Operator};

fn main() -> Result<(), Error> {
    // 3-D Laplacian on a 10 x 10 x 10 grid.
    let (m, n) = (10, 1000);
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push((i, i, 6.0));
        for (c, stride) in [(i % m, 1), (i / m % m, m), (i / (m * m), m * m)] {
            if c > 0 {
                entries.push((i, i - stride, -1.0));
            }
            if c < m - 1 {
                entries.push((i, i + stride, -1.0));
            }
        }
    }
    let a = CsrMatrix::from_triplets(n, n, entries)?;
    let b = vec![1.0; n];
    let mut x = vec![0.0; n];

    let ilut = Ilut::new().with_droptol(1e-3).with_lfil(20).factor(&a)?;
    let outcome = Fgmres::new().with_tol(1e-10).solve(&Operator::matrix(&a)?, Some(&ilut.operator()?), &b, &mut x)?;
    println!("{outcome:?}");
    Ok(())
}
```

</details>

<details>
<summary><b>Julia</b></summary>

```bash
git clone https://github.com/Hitenze/SchurILU && cd SchurILU
cmake -S bindings/c -B build/capi && cmake --build build/capi
julia -e 'using Pkg; Pkg.develop(path="bindings/julia")'
```

```julia
using SchurILU, SparseArrays, LinearAlgebra

T = spdiagm(-1 => fill(-1.0, 9), 0 => fill(2.0, 10), 1 => fill(-1.0, 9))
E = sparse(1.0I, 10, 10)
A = kron(T, E, E) + kron(E, T, E) + kron(E, E, T)  # 3-D Laplacian, 10 × 10 × 10 grid
b = ones(size(A, 1))

M = ilut(A; droptol = 1e-3, lfil = 20)
x, info = fgmres(A, b; M, tol = 1e-10)
println("info = $info, relative residual = ", norm(b - A * x) / norm(b))
```

</details>

<details>
<summary><b>C</b></summary>

```bash
git clone https://github.com/Hitenze/SchurILU && cd SchurILU
cmake -S bindings/c -B build/capi && cmake --build build/capi
cc example.c -Ibindings/c/include -Lbuild/capi -lschurilu -Wl,-rpath,$PWD/build/capi
```

`cmake --install build/capi --prefix <dir>` installs the library, the header
and a CMake package (`find_package(schurilu)`, target `schurilu::schurilu`).

```c
#include <schurilu.h>
#include <stdio.h>

enum { m = 10, n = m * m * m };  /* 3-D Laplacian on a 10 x 10 x 10 grid */
static int64_t ptr[n + 1], col[7 * n];
static double val[7 * n], b[n], x[n];

int main(void) {
    const int64_t stride[3] = {1, m, m * m};
    int64_t k = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c[3] = {i % m, i / m % m, i / (m * m)};
        col[k] = i, val[k++] = 6.0;
        for (int d = 0; d < 3; ++d) {
            if (c[d] > 0) col[k] = i - stride[d], val[k++] = -1.0;
            if (c[d] < m - 1) col[k] = i + stride[d], val[k++] = -1.0;
        }
        ptr[i + 1] = k;
        b[i] = 1.0;
    }
    schurilu_csr A = {n, n, SCHURILU_INT64, SCHURILU_FLOAT64, ptr, col, val};

    schurilu_ilut_options opts;
    schurilu_ilut_options_init(&opts);
    for (int j = 0; j < 3; ++j) opts.droptol[j] = 1e-3, opts.lfil[j] = 20;
    schurilu_krylov_options kopts;
    schurilu_krylov_options_init(&kopts);
    kopts.tol = 1e-10;

    schurilu_factor *f = NULL;
    schurilu_op *M = NULL, *op = NULL;
    int64_t info = -1;
    if (schurilu_ilut(&A, &opts, &f) || schurilu_op_from_factor(f, 0, &M) ||
        schurilu_op_from_csr(&A, 0, &op) ||
        schurilu_fgmres(op, M, SCHURILU_FLOAT64, b, x, &kopts, &info))
        fprintf(stderr, "error: %s\n", schurilu_last_error());
    printf("info = %lld\n", (long long)info);
    schurilu_op_free(op);
    schurilu_op_free(M);
    schurilu_factor_free(f);
    return info != 0;
}
```

</details>

<details>
<summary><b>C++</b></summary>

The kernels are header-only templates in `src/cpp`.

```bash
git clone https://github.com/Hitenze/SchurILU
c++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math -ISchurILU/src/cpp example.cpp
```

Keep `-ffp-contract=off -fno-fast-math`: without them the compiler may fuse
multiply-adds and the results differ from the other languages. In CMake,
`add_subdirectory(SchurILU/bindings/cpp)` and linking `schurilu::kernels` set
them for you.

```cpp
#include "ilu.hpp"
#include "krylov.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using schurilu::idx_t;

int main() {
    // 3-D Laplacian on a 10 x 10 x 10 grid; the kernels need sorted columns.
    const idx_t m = 10, n = m * m * m, stride[3] = {1, m, m * m};
    std::vector<idx_t> ptr{0}, col;
    std::vector<double> val;
    for (idx_t i = 0; i < n; ++i) {
        const idx_t c[3] = {i % m, i / m % m, i / (m * m)};
        for (int d = 2; d >= 0; --d)
            if (c[d] > 0) col.push_back(i - stride[d]), val.push_back(-1.0);
        col.push_back(i), val.push_back(6.0);
        for (int d = 0; d < 3; ++d)
            if (c[d] < m - 1) col.push_back(i + stride[d]), val.push_back(-1.0);
        ptr.push_back(idx_t(col.size()));
    }
    schurilu::Csr<double> A{n, ptr.data(), col.data(), val.data()};

    // ILUT(1e-3, 20): the three values cover the blocks of a partial ILU.
    auto f = schurilu::ilut<double, idx_t>(n, n, ptr.data(), col.data(), val.data(), 1e-3, 1e-3, 1e-3,
                                           20, 20, 20, false);
    schurilu::Triangles<double> M{n, n, {n, f.L.ptr.data(), f.L.idx.data(), f.L.val.data()},
                                  {n, f.U.ptr.data(), f.U.idx.data(), f.U.val.data()}, f.D.data()};

    // FGMRES(20) until ||b - Ax|| <= 1e-10 ||b||.
    std::vector<double> b(n, 1.0), x(n, 0.0);
    const double tol = 1e-10 * std::sqrt(double(n));
    schurilu::krylov::System<double> sys{n, b.data(), A, M, {}, {0.0, tol, 0}, nullptr, 0};
    const idx_t info = schurilu::krylov::fgmres(sys, x.data(), 20, 1000);
    std::printf("info = %lld\n", (long long)info);
    return info != 0;
}
```

</details>

## Methods

| Method | API |
|---|---|
| [Classical and modified ILU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#ilu-factorizations) | `ilu0`, `iluk`, `ilut` |
| [Partial ILU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#schur-complements-and-iluresult) | `nB`, `with_schur_solver` |
| [Crout ILU and ILUT with column pivoting](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#ilut-crout-ilu-and-ilutp) | `iluc`, `ilutp` |
| [Multilevel preconditioners](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#arms) | `arms`, [`GeMSLR`](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#gemslr-and-graph-partitioning) |
| [Sparse approximate inverse and SuperLU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#fsai0-and-superlu) | `fsai0`, `superlu` |
| [Preconditioners over MPI rows](https://github.com/Hitenze/SchurILU/blob/main/docs/distributed-preconditioners.md) | `distributed.block_jacobi`, `distributed.ras`, `distributed.schur` |
| [Krylov methods](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#solvers-and-right-hand-sides), one or [several right-hand sides](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#several-right-hand-sides) | `fgmres`, `fgmrez`, `pcg`, `solve`, `planczos`, `arnoldi` |
| [Single precision preconditioners](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#preconditioners-in-single-precision) in double precision solvers | `mixed` |
| [Smallest or largest eigenpairs](https://github.com/Hitenze/SchurILU/blob/main/docs/extreme.md) of a symmetric or Hermitian operator or pencil | `eigen.extreme`, `eigen.trlan` |
| [Eigenpairs closest to a shift](https://github.com/Hitenze/SchurILU/blob/main/docs/near.md) of a symmetric or Hermitian matrix or pencil | `eigen.near` |
| [Selected eigenpairs](https://github.com/Hitenze/SchurILU/blob/main/docs/eigs.md) of a general matrix or operator | `eigen.eigs` |
| [All eigenpairs in an interval](https://github.com/Hitenze/SchurILU/blob/main/docs/evsl.md) of a symmetric or Hermitian operator or pencil | `eigen.evsl` |
| [Spectral bounds, density and eigenvalue counts](https://github.com/Hitenze/SchurILU/blob/main/docs/spectrum.md) | `eigen.spectrum_bounds`, `eigen.spectral_density`, `eigen.eigenvalue_count` |
| [Kernel matrices](https://github.com/Hitenze/SchurILU/blob/main/docs/kernels.md) of point sets, without storing them | `kernels.matrix`, `kernels.CustomKernel` |
| [Preconditioners for kernel matrices](https://github.com/Hitenze/SchurILU/blob/main/docs/kernel-preconditioners.md) | `kernels.nystrom`, `kernels.fsai`, `kernels.afn` |
| [H² and HSS compression](https://github.com/Hitenze/SchurILU/blob/main/docs/kernel-hierarchies.md) of kernel matrices | `kernels.h2`, `kernels.hss` |
| [Lanczos quadrature](https://github.com/Hitenze/SchurILU/blob/main/docs/lanczos.md) and [selected PCG iterates](https://github.com/Hitenze/SchurILU/blob/main/docs/pcg-snapshots.md) | `lanczos_tridiagonal`, `pcg_snapshots` |
| [Matrices and vectors spread over MPI processes](https://github.com/Hitenze/SchurILU/blob/main/docs/distributed.md), with [FGMRES](https://github.com/Hitenze/SchurILU/blob/main/docs/distributed-fgmres.md) and [PCG](https://github.com/Hitenze/SchurILU/blob/main/docs/distributed-pcg.md) | `distributed.matrix`, `distributed.RowLayout`, `distributed.RowOperator`, `fgmres`, `pcg` |
| [Reordering](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#reordering-utilities) | `ddpq`, `rcm`, `amd`, `nested_dissection`, `permute` |

## Examples and tests

[ILU sparsity](https://github.com/Hitenze/SchurILU/blob/main/examples/01_ilu_basics.py) · [FGMRES convergence](https://github.com/Hitenze/SchurILU/blob/main/examples/02_preconditioned_gmres.py) · [GeMSLR rank](https://github.com/Hitenze/SchurILU/blob/main/examples/03_gemslr_preconditioner.py) · [Schur solvers](https://github.com/Hitenze/SchurILU/blob/main/examples/04_schur_solver.py)

```bash
python -m pip install -e ".[dev,examples]"
python -m pytest -q
SCHURILU_BACKEND=python python -m pytest -q
```

For the optional SuiteSparse tests, set `SCHURILU_MATRIX_DIR` to the directory
containing the [Matrix Market files](https://github.com/Hitenze/SchurILU/blob/main/tests/test_one_step.py).

## Using SchurILU as a baseline

The [preconditioned-krylov-solver](https://github.com/Hitenze/SchurILU/tree/main/skills/preconditioned-krylov-solver)
skill recommends solver and experiment settings, for people and for coding
agents. To install it in your project, run `npx skills add Hitenze/SchurILU`.

## Related papers

- Y. Saad. [*Iterative Methods for Sparse Linear Systems*](https://doi.org/10.1137/1.9780898718003), 2nd ed. SIAM, 2003.
- N. Li, Y. Saad, and E. Chow. [Crout versions of ILU for general sparse matrices](https://doi.org/10.1137/S1064827502405094). *SIAM Journal on Scientific Computing* 25(2), 716–728, 2003.
- Y. Saad and B. Suchomel. [ARMS: An algebraic recursive multilevel solver for general sparse linear systems](https://doi.org/10.1002/nla.279). *Numerical Linear Algebra with Applications* 9(5), 359–378, 2002.
- T. Xu, R. Li, and D. Osei-Kuffuor. [A two-level GPU-accelerated incomplete LU preconditioner for general sparse linear systems](https://doi.org/10.1177/10943420251319334). *The International Journal of High Performance Computing Applications* 39(3), 424–442, 2025.
- T. Xu, V. Kalantzis, R. Li, Y. Xi, G. Dillon, and Y. Saad. [parGeMSLR: A parallel multilevel Schur complement low-rank preconditioning and solution package for general sparse matrices](https://doi.org/10.1016/j.parco.2022.102956). *Parallel Computing* 113, 102956, 2022.

## Licensing

We independently implemented ARMS and ILUTP in Python and C++ based on
the published algorithms. To respect Yousef Saad's preference that implementations
of the same algorithm share a license, we chose [LGPL-2.1-only](https://github.com/Hitenze/SchurILU/blob/main/LICENSE.LGPL-2.1-only)
for both methods, matching [ITSOL 2.0](https://www-users.cse.umn.edu/~saad/software/ITSOL/COPYRIGHT.html).

The threaded k-way partitioner keeps ParGeMSLR's LGPL-2.1.

The rest of SchurILU, including shared utilities, remains under the MIT
license. [LICENSE](https://github.com/Hitenze/SchurILU/blob/main/LICENSE) lists the files covered by LGPL-2.1-only.
See [NOTICE](https://github.com/Hitenze/SchurILU/blob/main/NOTICE) for references and native dependencies.
