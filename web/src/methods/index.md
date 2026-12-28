# Preconditioners

SchurILU provides incomplete LU factorizations, partial factorizations
with Schur complements, two multilevel methods, a sparse approximate
inverse and a wrapper for SuperLU. Every method returns an object that
applies an approximation of $A^{-1}$, which you pass as `M` to a
[Krylov solver](/solvers/). This page compares the methods and describes
what their results have in common; each method has its own page with the
algorithm, literature and examples.

## Comparison

| Method | Matrices | Fill control | Pivoting |
| --- | --- | --- | --- |
| [ILU(0), MILU(0)](/methods/ilu0/) | Square | None: pattern of $A$ | None; tiny pivots replaced |
| [ILU(k)](/methods/iluk/) | Square | Level of fill `lfil` | None; tiny pivots replaced |
| [ILUT](/methods/ilut/) | Square | `droptol`, `lfil` per row of $L$ and $U$ | None; tiny pivots replaced |
| [Crout ILU](/methods/iluc/) | Square | `droptol` with six drop rules, `lfil` per column of $L$ and row of $U$ | None; zero pivots replaced |
| [ILUTP](/methods/ilutp/) | Square, zero diagonal allowed | `droptol`, `lfil`, separate for $L$ and $U$ | Column pivoting (`permtol`, `mband`) |
| [Partial ILU, `TwoLevel`](/methods/partial-ilu/) | Square, 2 × 2 block form | Per block `(B, E/F, S)`, plus your Schur solver | As the underlying ILU |
| [ARMS](/methods/arms/) | Square | Per level and block; ITSOL or armsC variant | ddPQ ordering on each level; ILUTP or SuperLU on the last |
| [GeMSLR](/methods/gemslr/) | Square | ILUT or ILU(k) on interior blocks, correction rank `rank_k` | None; unknowns ordered by graph partitioning |
| [FSAI(0)](/methods/fsai0/) | Hermitian positive definite | None: lower triangle of $A$ | Not needed |
| [SuperLU](/methods/superlu/) | Square | `droptol`, `fill_factor`; complete LU with `droptol=0` | SuperLU's row pivoting |

All methods accept real and complex matrices. The ILU factorizations work
in `float32`, `float64`, `complex64` or `complex128`; Crout ILU computes
in double precision and returns its factors in the requested type.

| Method | Structure | Kernels | License |
| --- | --- | --- | --- |
| ILU(0), ILU(k), ILUT | Row-by-row elimination; triangular solves | Python, C++ | MIT |
| Crout ILU | Row of $U$ and column of $L$ per step; triangular solves | Python, C++ | MIT |
| ILUTP | Row-by-row elimination with column swaps | Python, C++ | LGPL-2.1-only |
| Partial ILU, `TwoLevel` | Block elimination; $B$ splits into independent blocks when ordered by subdomain | Python, C++ | MIT |
| ARMS | Recursive reduction: ddPQ ordering and partial ILU on each level | Python, C++ | LGPL-2.1-only |
| GeMSLR | Multilevel domain decomposition: independent interior blocks per level, low-rank correction | Python, C++; k-way partitioning needs C++ | MIT; threaded partitioner LGPL-2.1-only |
| FSAI(0) | Independent small problem per row; applied with two sparse products | Python, C++ | MIT |
| SuperLU | Supernodal sparse LU | SciPy | MIT (wrapper) |

The structure column describes the algorithm: which parts are
independent and could run in parallel. SchurILU's own kernels run on one
thread unless you use [`schurilu.parallel`](/guide/parallel/), which needs
PyTorch. "Python, C++" means both [kernels](/guide/backends/) are
available and give the same algorithm. ARMS, ILUTP and the threaded k-way
partitioner behind `schurilu.parallel.GeMSLR` are licensed
LGPL-2.1-only; see [license](/reference/license/).

## Which one to try

The [choosing a preconditioner](/guide/choosing-a-preconditioner/) guide
goes into more detail. In short:

- **Start with [ILUT](/methods/ilut/).** It is the general-purpose
  default, with two parameters that trade memory for iterations.
- **Cheap and structural:** [ILU(0)](/methods/ilu0/) costs no more memory
  than $A$; [ILU(k)](/methods/iluk/) adds fill by graph distance. Both
  suit discretized PDEs; MILU helps on elliptic problems.
- **Zero or tiny diagonal entries:** [ILUTP](/methods/ilutp/), or a
  [ddPQ](/orderings/ddpq/) ordering before any ILU.
- **Symmetric treatment of $L$ and $U$, or inverse-based dropping:**
  [Crout ILU](/methods/iluc/).
- **Interfaces, subdomains, or a Schur complement you want to control:**
  [partial ILU](/methods/partial-ilu/) with a Schur solver of your
  choice; [ARMS](/methods/arms/) and [GeMSLR](/methods/gemslr/) apply the
  same idea recursively.
- **Hermitian positive definite with PCG and only sparse products:**
  [FSAI(0)](/methods/fsai0/).
- **A reference, or a direct solve of a small block:**
  [SuperLU](/methods/superlu/) with `droptol=0`.

Orderings change the quality of every incomplete factorization; see
[orderings](/orderings/).

## Result objects

| Constructor | Result | Notable attributes |
| --- | --- | --- |
| `ilu0`, `iluk`, `ilut`, `iluc` | [`ILUResult`](/reference/api/#iluresult) | `L`, `U`, `D`, `E`, `F`, `S`, `nB`, `n_pivot_replaced`, `first_pivot_replaced` |
| `ilutp` | [`ILUTPResult`](/reference/api/#ilutpresult) | As `ILUResult`, plus `perm`, `iperm`, `npivots`, `nzero_pivots` |
| `M.with_schur_solver(...)` | [`TwoLevel`](/reference/api/#twolevel) | `factors`, `schur_solver`, `p`, `q` |
| `arms` | [`ARMSResult`](/reference/api/#armsresult) | `variant`, `nlev`, `params`, `last_solver` |
| `GeMSLR(...)` | [`GeMSLR`](/reference/api/#gemslr) | `p`, `lev_ptr`, `nlev`, `partition`, `nnz_ilu`, `nnz_lowrank` |
| `fsai0` | [`FSAI0Result`](/reference/api/#fsai0result) | `L` (the factor $G$) |
| `superlu` | [`SuperLUResult`](/reference/api/#superluresult) | `lu` (SciPy's `SuperLU`), `perm` |

They share one interface:

- **`M.solve(b)`** applies the preconditioner, an approximation of
  $A^{-1} b$, in the original ordering. ILU-type results (`ILUResult`,
  `ILUTPResult`, and the factors inside a `TwoLevel`) store $L$ with an
  implicit unit diagonal, $U$ without its diagonal, and the reciprocal
  pivots in `D`.
- **`M(b)`** is the same as `M.solve(b)`, and **`M.to_linear_operator()`**
  wraps it as a SciPy `LinearOperator` for SciPy's solvers.
  `SuperLUResult` is the exception: it has `solve`, `matvec` and `@` but
  neither `__call__` nor `to_linear_operator`, so wrap
  `LinearOperator(A.shape, matvec=M.solve)` yourself.
- **Right-hand sides.** Every result accepts `b` of shape `(n,)`, `(n, 1)`
  or `(n, k)` and applies the preconditioner to each column. The shape is
  kept, except that ILU, ILUTP, `TwoLevel`, FSAI(0) and GeMSLR return a
  vector for `(n, 1)`.
- **Krylov solvers.** Pass any result as `M` to
  [`fgmres`](/solvers/fgmres/), or a Hermitian positive definite one (such
  as FSAI(0)) to [`pcg`](/solvers/pcg/). With the C++
  backend, SchurILU factors are applied in C++ without a Python call per
  iteration; SuperLU, callables and `LinearOperator`s are called back in
  Python.

[`factor_nnz(M)`](/reference/api/#factor_nnz) counts the numerical
entries a preconditioner stores, so that `factor_nnz(M) / A.nnz` is a
comparable fill ratio across methods:

| Result | What `factor_nnz` counts |
| --- | --- |
| `ILUResult`, `ILUTPResult` | Strict parts of `L` and `U`, the Schur complement `S` if any, and one pivot per eliminated row |
| `TwoLevel` | The partial factorization without `S`, plus the storage of the Schur solver |
| `ARMSResult` | All levels and the last-level factorization |
| `GeMSLR` | ILU factors, couplings and the dense low-rank arrays |
| `FSAI0Result` | The entries of $G$ |
| `SuperLUResult` | The entries of $L$ and $U$, each pivot once |
| Sparse matrix, dense array | Stored entries |

Index arrays and workspace are not counted. For an opaque callable or
`LinearOperator`, the storage is unknown and `factor_nnz` raises
`TypeError`. `ILUResult.nnz` is a different count: the entries of `L`,
`U` and `S` without the pivots.

The same loop works for every method. Here each one runs with moderate
settings on a 2-D Laplacian:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16)
b = np.random.default_rng(0).standard_normal(A.shape[0])
methods = {
    "ilu0": si.ilu0(A),
    "iluk": si.iluk(A, lfil=2),
    "ilut": si.ilut(A, droptol=1e-3, lfil=20),
    "iluc": si.iluc(A, droptol=1e-3, lfil=20),
    "ilutp": si.ilutp(A, droptol=1e-3, lfil=20),
    "arms": si.arms(A),
    "gemslr": si.GeMSLR(A, partition="spectral"),
    "fsai0": si.fsai0(A),
    "superlu": si.superlu(A, droptol=1e-3),
}
for name, M in methods.items():
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"{name:8} {type(M).__name__:14} fill={fill:.2f}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
ilu0     ILUResult      fill=1.00  iterations=20
iluk     ILUResult      fill=1.72  iterations=11
ilut     ILUResult      fill=3.90  iterations=6
iluc     ILUResult      fill=4.39  iterations=5
ilutp    ILUTPResult    fill=4.55  iterations=5
arms     ARMSResult     fill=4.35  iterations=6
gemslr   GeMSLR         fill=1.95  iterations=10
fsai0    FSAI0Result    fill=0.61  iterations=30
superlu  SuperLUResult  fill=3.12  iterations=3
```

A single small problem says little about which method is best: the
ranking changes with the matrix and the parameters. Use a loop like this
one on your own matrices, and compare methods at similar fill.
