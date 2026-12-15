# SchurILU

SchurILU provides incomplete LU factorizations and Krylov solvers for sparse
linear systems in Python. Partial factorization exposes the interior factors,
the coupling blocks and the approximate Schur complement. You can reuse the
same elimination to compare different solvers on the interface.

## Installation

Install the [published release](https://pypi.org/project/schurilu/) with
`python -m pip install schurilu`. To use the features documented here, install
this checkout from the repository root.

```bash
python -m pip install .
```

SchurILU requires Python 3.8 or newer, NumPy and SciPy. On Python 3.10 or newer,
a source build uses nanobind and a C++17 compiler when available. To build
without the extension on a POSIX shell, run `SCHURILU_PURE_PYTHON=1 python -m pip install .`.

## Solve a sparse system

Build an ILUT preconditioner for a 3D Laplacian and check the relative residual
of the solution returned by flexible GMRES.

```python
import numpy as np
from schurilu import fgmres, ilut
from schurilu.utils import fd3d

A = fd3d(10, 10, 10)
b = np.ones(A.shape[0])
M = ilut(A, droptol=1e-3, lfil=20)
x, info = fgmres(A, b, M=M, tol=1e-10)
print(info, np.linalg.norm(b - A @ x) / np.linalg.norm(b))
```

`M.solve(b)` applies the preconditioner once. Use `M.to_linear_operator()` with
SciPy iterative solvers. Choose `backend="python"` or `backend="cpp"` on
the factorization and the solver independently. The default, `"auto"`,
selects C++ when available for the working precision. `M.backend` records
the implementation used to build and apply the factors.

## Change only the Schur solver

Eliminate the first 90 variables once. Both preconditioners use the same
interior factors and coupling blocks.

```python
import schurilu as si
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from schurilu.utils import fd3d

A = fd3d(10, 10)
f = si.ilu0(A, nB=90)
diagonal = f.with_schur_solver(diags(1 / f.S.diagonal()))
direct = f.with_schur_solver(splu(f.S.tocsc()))
```

Pass either object as `M` to `fgmres`. The
[interface example](examples/04_schur_solver.py) compares both choices
on a grid split by one column of unknowns.

## Methods

| Task | Functions and classes |
|---|---|
| Factor a matrix or its leading block | [`ilu0`, `iluk`, `ilut`](docs/usage.md#ilu-factorizations) |
| Inspect a reduced system | [`ddpq` and partial ILU with `nB`](docs/usage.md#schur-complements-and-iluresult) |
| Use Crout dropping or column pivoting | [`iluc`, `ilutp`](docs/usage.md#ilut-crout-ilu-and-ilutp) |
| Build a multilevel preconditioner | [`arms`](docs/usage.md#arms), [`GeMSLR`](docs/usage.md#gemslr-and-graph-partitioning) |
| Apply a sparse approximate inverse or SuperLU | [`fsai0`, `superlu`](docs/usage.md#fsai0-and-superlu) |
| Solve a system or estimate eigenvalues | [`fgmres`, `fgmrez`, `pcg`, `planczos`](docs/usage.md#solvers-and-right-hand-sides) |

The [usage guide](docs/usage.md) covers backend support, dropping rules,
permutations, solver tolerances and examples of both ARMS variants.

## Tests and examples

```bash
python -m pip install -e ".[dev,examples]"
python -m pytest -q
SCHURILU_BACKEND=python python -m pytest -q
```

To run the optional SuiteSparse tests, set `SCHURILU_MATRIX_DIR` to the
directory containing the Matrix Market files listed in
[the one-step tests](tests/test_one_step.py).

| Example | Description |
|---------|-------------|
| [01_ilu_basics.py](examples/01_ilu_basics.py) | ILU factorizations and sparsity visualization |
| [02_preconditioned_gmres.py](examples/02_preconditioned_gmres.py) | FGMRES convergence with ILU preconditioners |
| [03_gemslr_preconditioner.py](examples/03_gemslr_preconditioner.py) | GeMSLR with a fixed hierarchy and two correction ranks |
| [04_schur_solver.py](examples/04_schur_solver.py) | Two solves with the same approximate Schur complement |

## Related publications

- T. Xu, R. Li, and D. Osei-Kuffuor, "A Two-level GPU-Accelerated Incomplete LU Preconditioner for General Sparse Linear Systems," *International Journal of High Performance Computing Applications*, 39(3):424-442, 2025.

- T. Xu, V. Kalantzis, R. Li, Y. Xi, G. Dillon, and Y. Saad, "parGeMSLR: A Parallel Multilevel Schur Complement Low-Rank Preconditioning and Solution Package for General Sparse Matrices," *Parallel Computing*, 113:102956, 2022.

## License

[MIT](LICENSE)
