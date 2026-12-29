# SchurILU

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy 1.20+](https://img.shields.io/badge/NumPy-1.20%2B-167B9A?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy 1.6+](https://img.shields.io/badge/SciPy-1.6%2B-654FF0?logo=scipy&logoColor=white)](https://scipy.org/)
[![Optional C++17 backend](https://img.shields.io/badge/C%2B%2B17-optional-B85C00?logo=cplusplus&logoColor=white)](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#choosing-the-kernels)
[![MIT and LGPL-2.1-only](https://img.shields.io/badge/License-MIT%20%2B%20LGPL--2.1--only-218739)](#licensing)

SchurILU provides classical and multilevel incomplete LU (ILU) preconditioners
for sparse linear systems in Python. With partial ILU, you can change the
Schur complement solver while reusing the interior factors and coupling blocks.
[`schurilu.eigen`](docs/eigen.md) computes extreme, interior and interval
eigenpairs and handles [general matrices](docs/distributed-eigs.md).
The [kernel and statistics modules](docs/numerics.md) use the same
matrix-free solvers to fit Gaussian processes on one CPU or across MPI ranks.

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

For optional CPU parallelism on Python 3.10+, install PyTorch first, then
the extra. If you don't need a GPU, use the CPU build:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "schurilu[parallel]"
```

From this checkout, use `".[parallel]"` in the second line. For a GPU or
another build, install PyTorch from pytorch.org first. On Linux x86-64, the
second line alone would pull the CUDA build from PyPI, about 5 GB. Then use
`import schurilu.parallel as sip`. The [parallel interface](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#parallel-cpu-preconditioners) uses
PyTorch's CPU threads for sparse products, Krylov solvers, ILU, FSAI,
ARMS and GeMSLR. The base install keeps its NumPy and SciPy dependencies.

For the development APIs below, install this checkout. Serial spectral,
kernel and Gaussian process routines use NumPy and SciPy. For row-distributed
solves, install an MPI runtime and run `python -m pip install ".[distributed]"`.
Add `parallel` for Torch CPU evaluation. H² products and HSS/ULV solves
work without an external library. To use the separate PTSS implementation,
follow the [adapter instructions](docs/kernels-ptss.md). With PTSS installed,
`engine="ptss"` selects [direct CPU products](docs/kernels-ptss-direct.md)
for local data. [Compare evaluator and solve times](docs/kernels-evaluation.md)
before choosing a backend for repeated products.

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

### Eigenpairs in an interval

```python
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20)
r = si.eigen.solve(A, (0.4, 0.8), method="PLanR", nslices=2)
print(r.eigenvalues, r.residuals)
```

For a generalized problem, pass the SPD mass matrix as `M` to
`si.eigen.solve`. See [symmetric eigenproblems](docs/eigen.md) for
SchurCheb, operator callbacks, convergence diagnostics and MPI.

### One covariance for a solve and an eigenproblem

```python
import numpy as np
import schurilu as si

X = np.random.default_rng(5).random((256, 2))
K = si.kernels.matrix(X, length_scale=.23, noise=.2)
P = si.kernels.nystrom(K, rank=32)
y = np.sin(5 * X[:, 0])
x, status = si.pcg(K, y, M=P, tol=1e-9, maxiter=250)
top = si.eigen.extreme(K, 3, which="LA", m=24, tol=1e-9)
assert status == 0 and top.converged
print(np.linalg.norm(y - K @ x) / np.linalg.norm(y))
print(top.eigenvalues, top.residuals)
```

Here `noise` is the variance added to the training diagonal. The
[execution guide](docs/numerics.md) covers block products, compression,
preconditioners, stochastic estimates and MPI layouts.

## Methods

| Method | API |
|---|---|
| [Classical and modified ILU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#ilu-factorizations) | `ilu0`, `iluk`, `ilut` |
| [Partial ILU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#schur-complements-and-iluresult) | `nB`, `with_schur_solver` |
| [Crout ILU and ILUT with column pivoting](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#ilut-crout-ilu-and-ilutp) | `iluc`, `ilutp` |
| [Multilevel preconditioners](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#arms) | `arms`, [`GeMSLR`](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#gemslr-and-graph-partitioning) |
| [Sparse approximate inverse and SuperLU](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#fsai0-and-superlu) | `fsai0`, `superlu` |
| [Krylov methods](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#solvers-and-right-hand-sides), one or [several right-hand sides](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#several-right-hand-sides) | `fgmres`, `fgmrez`, `pcg`, `solve`, `planczos`, `arnoldi` |
| [Symmetric and Hermitian eigenproblems](docs/eigen.md) | `eigen.extreme`, `eigen.near`, `eigen.solve`, `eigen.evsl`, `eigen.schurcheb`, `eigen.trlan` |
| [General eigenproblems](docs/distributed-eigs.md) | `eigen.eigs`, `eigen.mpi.eigs` |
| [Covariances](docs/kernels.md) and [hierarchies](docs/hierarchies.md) | `kernels.matrix`, `kernels.h2`, `kernels.hss` |
| [Kernel preconditioners](docs/kernel-afn.md) | `kernels.nystrom`, `kernels.fsai`, `kernels.afn` |
| [MPI rows](docs/distributed.md) | `distributed.RowLayout`, `distributed.RowOperator`, `distributed.pcg`, `eigen.mpi` |
| [Lanczos quadrature](https://github.com/Hitenze/SchurILU/blob/main/docs/lanczos.md) and [selected PCG iterates](https://github.com/Hitenze/SchurILU/blob/main/docs/pcg-snapshots.md) | `lanczos_tridiagonal`, `pcg_snapshots` |
| [Traces and GP scores](docs/estimators.md) | `estimators.logdet`, `estimators.logdet_gradient`, `estimators.ptss_loss` |
| [Regression](docs/gp-regression.md) and [classification](docs/gp-classification.md) | `gp.fit_regressor`, `gp.fit_classifier` |
| [Reordering](https://github.com/Hitenze/SchurILU/blob/main/docs/usage.md#reordering-utilities) | `ddpq`, `rcm`, `amd`, `nested_dissection`, `permute` |

## Examples and tests

[Kernel eigenpairs and PCG](examples/05_kernel_solvers.py) · [GP regression](examples/gp_regression.py) · [GP classification](examples/gp_classification.py)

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

### Kernel matrix computations

SchurILU has no dedicated paper. If you use SchurILU for kernel matrix
computations in your research, please consider citing the relevant papers below.

- [H2Pack](https://doi.org/10.1145/3412850) for parallel H² matrix operations and [Xing and Chow](https://doi.org/10.1137/19M1258700) for the proxy point method.
- [HiGP](https://doi.org/10.21105/joss.08621) for kernel matrix and Gaussian process software.
- [AFN](https://doi.org/10.1137/23M1565139) for the adaptive factorized Nyström preconditioner.
- [PTSS](https://arxiv.org/abs/2510.24587) for preconditioned truncated single-sample estimators.

## Licensing

We independently implemented ARMS and ILUTP in Python and C++ based on
the published algorithms. To respect Yousef Saad's preference that implementations
of the same algorithm share a license, we chose [LGPL-2.1-only](https://github.com/Hitenze/SchurILU/blob/main/LICENSE.LGPL-2.1-only)
for both methods, matching [ITSOL 2.0](https://www-users.cse.umn.edu/~saad/software/ITSOL/COPYRIGHT.html).

The threaded k-way partitioner keeps ParGeMSLR's LGPL-2.1.
SchurILU's EVSL, pEVSL and SchurCheb implementations, their shared
numerical routines and the corresponding tests use LGPL-2.1-only.
See [LICENSE](LICENSE) for the covered files and [NOTICE](NOTICE) for
the original software and papers. The optional PTSS package is installed
separately and retains its own license and third-party notices.

The rest of SchurILU remains under the MIT license.
