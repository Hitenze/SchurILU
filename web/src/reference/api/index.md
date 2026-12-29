# Python API

This page covers the top-level sparse methods, utilities, partitioning
helpers and entry points for spectral and kernel calculations.

## Spectral and kernel interfaces

These submodules load on first access. The local NumPy and SciPy
implementations work without MPI, Torch or a native PTSS installation.

| Namespace | Entry points |
| --- | --- |
| [`schurilu.eigen`](/solvers/spectrum/) | `extreme`, `near`, `solve`, `eigs` and the corresponding `eigen.mpi` drivers |
| [`schurilu.kernels`](/guide/kernel-matrices/) | `matrix`, `nystrom`, `fsai`, `afn`, `h2`, `hss` |
| [`schurilu.distributed`](/guide/kernel-matrices/#distribute-rows) | `RowLayout`, `RowOperator`, `pcg`, `lanczos_tridiagonal`, `pcg_snapshots` |
| [`schurilu.estimators`](/guide/kernel-matrices/#estimate-a-log-determinant-and-predict) | `trace`, `slq`, `logdet`, `logdet_gradient`, `ptss_logdet`, `ptss_loss` |
| [`schurilu.gp`](/guide/kernel-matrices/#estimate-a-log-determinant-and-predict) | `fit_regressor`, `fit_classifier` |

## Sparse methods

The sparse factorization routines use the following conventions.

- **Matrices.** A matrix argument `A` accepts any SciPy sparse matrix or
  array, or a dense array-like. It is converted to canonical CSR without
  modifying your input; see [inputs](/guide/backends/#accepted-matrices).
- **Data types.** Factorizations work in `float32`, `float64`, `complex64`
  or `complex128`. Integer and boolean inputs become `float64`; see
  [data types](/guide/backends/#data-types).
- **`backend`.** `None` uses the current default, otherwise `"auto"`,
  `"python"` or `"cpp"`; see [kernels](/guide/backends/).
- **Checks.** `check_finite` and `check_stability` are on by default; see
  [skipping the checks](/guide/backends/#skipping-the-checks).
- **Several threads.** `schurilu.parallel` offers `ilu0`, `iluk`, `ilut`,
  `fsai0`, `arms`, `GeMSLR`, `prepare` and `SpMV` on several CPU threads;
  see [its guide](/guide/parallel/).
- **Permutations** are new-to-old: `A[p][:, q]` puts row `p[i]` of `A` at
  position `i`.

## Backends

### backend {#backend}

The module `schurilu.backend`. It holds the four functions below; the
first three are also exported at the top level.

### get_backend {#get_backend}

<!-- no-run -->
```python
def get_backend() -> str:
```

Return the backend that an omitted `backend` argument resolves to right
now: `"cpp"` or `"python"`. It never returns `"auto"`: with `"auto"` it
reports `"cpp"` when the compiled extension loads and `"python"`
otherwise. [Guide](/guide/backends/#the-default-backend)

### set_backend {#set_backend}

<!-- no-run -->
```python
def set_backend(name: str) -> None:
```

Set the process-wide default backend. `name` is `"auto"`, `"python"` or
`"cpp"` (aliases `"c++"`, `"compiled"`, `"py"`, `"pure"`; case is
ignored). Raises `ValueError` for other names and `ImportError` for
`"cpp"` without the compiled extension.
[Guide](/guide/backends/#the-default-backend)

### use_backend {#use_backend}

<!-- no-run -->
```python
def use_backend(name: str) -> Iterator[None]:
```

Context manager that selects the backend for the current thread or
asyncio task: `with si.use_backend("python"): ...`. Accepts the same
names as `set_backend`. [Guide](/guide/backends/#a-backend-for-a-block-of-code)

### compiled_available {#compiled_available}

<!-- no-run -->
```python
def compiled_available() -> bool:
```

`schurilu.backend.compiled_available()` returns `True` when the C++
extension `schurilu._core` imported successfully.
[Guide](/guide/backends/#checking-the-installation)

## Factorizations

All factorizations return an object with a `solve(b)` method that applies
the approximate inverse. Pass that object as `M` to
[`fgmres`](#fgmres) or [`pcg`](#pcg).

### ilu0 {#ilu0}

<!-- no-run -->
```python
def ilu0(
    A: Union[spmatrix, npt.ArrayLike],
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
```

ILU(0): incomplete LU on the sparsity pattern of `A`.
[Method page](/methods/ilu0/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | | Square matrix. |
| `nB` | `None` | Eliminate only the leading `nB` rows and columns and return the Schur complement; `None` factors all of `A`. See [partial ILU](/methods/partial-ilu/). |
| `modified` | `False` | MILU(0): compensate dropped fill on the diagonal so that row sums are preserved. |
| `dtype` | input type | Working precision. |
| `backend` | `None` | Kernel selection. |
| `check_finite` | `True` | Raise `ValueError` when `A` contains NaN or Inf. |
| `check_stability` | `True` | Warn when a trial solve with the factors overflows. |

**Returns** an [`ILUResult`](#iluresult). Tiny pivots are replaced and
counted in `n_pivot_replaced`.

### iluk {#iluk}

<!-- no-run -->
```python
def iluk(
    A: Union[spmatrix, npt.ArrayLike],
    lfil: Union[int, List[int], Tuple[int, ...]] = 1,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
```

ILU(k): keeps fill entries up to level `lfil`. [Method page](/methods/iluk/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `lfil` | `1` | Level of fill. One value, or `(B, E/F, S)` levels for a partial factorization; `(x, y)` means `(x, y, x)`. |
| `nB` | `None` | Partial factorization, as in `ilu0`. |
| `modified` | `False` | Modified ILU(k). |
| `dtype`, `backend`, `check_finite`, `check_stability` | | As in `ilu0`. |

**Returns** an [`ILUResult`](#iluresult).

### ilut {#ilut}

<!-- no-run -->
```python
def ilut(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, List[float], Tuple[float, ...]] = 1e-2,
    lfil: Union[int, List[int], Tuple[int, ...]] = 100,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    drop_fill: bool = True,
    *,
    drop_row: bool = True,
    row_scale: str = "mean",
    drop_lower: str = "multiplier",
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
```

Threshold ILU with a relative drop tolerance and a per-row fill limit.
[Method page](/methods/ilut/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Relative drop tolerance, multiplied by a row scale (see `row_scale`). One value or `(B, E/F, S)`. |
| `lfil` | `100` | Entries kept per row of L and of U, besides the diagonal. One value or `(B, E/F, S)`. |
| `nB` | `None` | Partial factorization. |
| `modified` | `False` | Add dropped entries to the diagonal. |
| `drop_fill` | `True` | Drop small fill as it is created. |
| `drop_row` | `True` | Filter the completed row by the threshold. |
| `row_scale` | `"mean"` | Row scale for the threshold: the mean magnitude of the row's stored entries in `A` (`"mean"`) or their 2-norm (`"l2"`). |
| `drop_lower` | `"multiplier"` | Compare lower entries after (`"multiplier"`) or before (`"coefficient"`) division by the pivot. |
| `dtype`, `backend`, `check_finite`, `check_stability` | | As in `ilu0`. |

**Returns** an [`ILUResult`](#iluresult).

### iluc {#iluc}

<!-- no-run -->
```python
def iluc(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: float = 1e-2,
    lfil: Optional[int] = 100,
    drop: Union[int, str] = 0,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    symmetrize_pattern: bool = False,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
```

Crout ILU: computes column $k$ of L and row $k$ of U together, with
dropping in both. [Method page](/methods/iluc/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Drop tolerance (a single value). |
| `lfil` | `100` | Entries kept per column of L and per row of U, besides the diagonal. `None` means no limit. |
| `drop` | `0` | Dropping rule: `0` or `"itsol"` (pivot-based), `1` (row and column averages), `2`, `3`, `4` (inverse norm estimates), `"matlab"` (original row and column 2-norms). |
| `symmetrize_pattern` | `False` | Add explicit zeros at missing transpose positions. |
| `dtype`, `backend`, `check_finite`, `check_stability` | | As in `ilu0`. |

**Returns** an [`ILUResult`](#iluresult). There is no `nB`: Crout ILU
always factors the whole matrix.

### ilutp {#ilutp}

<!-- no-run -->
```python
def ilutp(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, Sequence[float]] = 1e-2,
    lfil: Union[int, Sequence[int]] = 100,
    permtol: float = 0.1,
    mband: Optional[int] = None,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUTPResult:
```

ILUT with threshold column pivoting. It factors `A[:, M.perm]`. LGPL-2.1-only.
[Method page](/methods/ilutp/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Drop tolerance, one value or an `(L, U)` pair. |
| `lfil` | `100` | Fill limit, one value or an `(L, U)` pair. |
| `permtol` | `0.1` | Swap columns $i$ and $j$ when the candidate entry times `permtol` exceeds the diagonal in magnitude. `0` disables pivoting. |
| `mband` | `None` | Search only candidate columns $j$ with $j - i$ below `mband`. `None` searches the whole remaining row; `0` disables pivoting. |
| `dtype`, `backend`, `check_finite`, `check_stability` | | As in `ilu0`. |

**Returns** an [`ILUTPResult`](#ilutpresult).

### fsai0 {#fsai0}

<!-- no-run -->
```python
def fsai0(A: Union[spmatrix, npt.ArrayLike], *, repair: bool = False,
          backend: Optional[str] = None, check_finite: bool = True) -> FSAI0Result:
```

Factorized sparse approximate inverse $G^H G \approx A^{-1}$ on the lower
triangular pattern of a Hermitian positive definite `A`.
[Method page](/methods/fsai0/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `repair` | `False` | `False` raises `LinAlgError` when `A` fails the Hermitian or positive definiteness check. `True` uses the Hermitian part and shifts the diagonal instead, with a warning. |
| `backend` | `None` | Kernel selection. |
| `check_finite` | `True` | As in `ilu0`. |

**Returns** an [`FSAI0Result`](#fsai0result).

### superlu {#superlu}

<!-- no-run -->
```python
def superlu(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Optional[float] = 1e-4,
    fill_factor: float = 20.0,
    ordering: str = "nd",
    perm: Optional[npt.ArrayLike] = None,
    diag_pivot_thresh: Optional[float] = None,
    *,
    check_finite: bool = True,
) -> SuperLUResult:
```

Incomplete or complete LU of the symmetrically permuted matrix through
SciPy's SuperLU wrappers (`spilu`, `splu`). [Method page](/methods/superlu/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-4` | Drop tolerance passed to `spilu`. `0` or `None` computes the complete LU with `splu`. |
| `fill_factor` | `20.0` | Fill limit passed to `spilu` (at least 1). |
| `ordering` | `"nd"` | Symmetric ordering: `"nd"`, `"amd"`, `"rcm"` or `"natural"`. |
| `perm` | `None` | Explicit permutation; overrides `ordering`. |
| `diag_pivot_thresh` | `None` | Passed to SciPy when given. |
| `check_finite` | `True` | As in `ilu0`. |

**Returns** a [`SuperLUResult`](#superluresult). There is no `backend`
argument: SciPy does the work.

### arms {#arms}

<!-- no-run -->
```python
def arms(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: Optional[int] = None,
    *,
    droptol: Union[float, Sequence[float], None] = None,
    lfil: Union[int, Sequence[int], None] = None,
    variant: str = "itsol",
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
    **options: Any,
) -> ARMSResult:
```

Algebraic recursive multilevel solver: repeated ddPQ reordering and
partial ILU, with a final factorization of the last Schur complement.
LGPL-2.1-only. [Method page](/methods/arms/)

| Parameter | `variant="itsol"` (default) | `variant="armsc"` |
| --- | --- | --- |
| `nlev` | `10` | `4` |
| `droptol` | scalar or 7 values; first four `1.6e-3`, rest `4e-6` | scalar or `(B, E/F, S)`; `1e-2` |
| `lfil` | scalar or 7 values; `50 * max(nnz(A) // n, 1)` | scalar or `(B, E/F, S)`; `100` |
| Options | `tol_dd=0.7`, `bsize=30`, `scale=True`, `last_ordering=True`, `last_pivot=True`, `permtol=0.99`, `pq_scan="c"`, `dtype=None` | `tol_ind=0.2`, `droptol_last=1e-3`, `lfil_last=100`, `min_block=0`, `last="superlu"`, `drop_fill=False`, `pq_scan="matlab"` |

Pass everything after `nlev` by keyword. The seven ITSOL values apply to
L, U, the two transformed couplings, the Schur complement, and the final
L and U. `check_stability` applies to the ILU factors of armsC.
**Returns** an [`ARMSResult`](#armsresult).

### GeMSLR {#gemslr}

<!-- no-run -->
```python
class GeMSLR(
    A: Union[spmatrix, npt.ArrayLike],
    p: Optional[npt.ArrayLike] = None,
    lev_ptr: Optional[npt.ArrayLike] = None,
    nlev: int = 2,
    k: int = 4,
    minsep: int = 16,
    ilu_type: str = "ilut",
    droptol: float = 1e-2,
    lfil: int = 100,
    level_k: int = 1,
    rank_k: int = 5,
    theta: float = 0.0,
    arnoldi_tol: float = 1e-12,
    arnoldi_maxiter: int = 600,
    arnoldi_maxits: Optional[int] = 3,
    arnoldi_rand_init: bool = True,
    arnoldi_seed: Optional[int] = 0,
    partition: str = "auto",
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
)
```

Multilevel Schur complement low-rank preconditioner: multilevel graph
partitioning, ILU on the interior blocks and a low-rank correction of
each Schur complement. Constructing the object builds the preconditioner.
[Method page](/methods/gemslr/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `p`, `lev_ptr` | `None` | Supply both to fix the hierarchy: a new-to-old permutation and level boundaries starting at 0 and ending at `n`. |
| `nlev` | `2` | Maximum number of levels. |
| `k` | `4` | Parts per level (any integer of at least 2). |
| `minsep` | `16` | Stop partitioning when no more than `max(minsep, k)` vertices remain. |
| `ilu_type` | `"ilut"` | Block factorization: `"ilut"` or `"iluk"`. |
| `droptol`, `lfil` | `1e-2`, `100` | ILUT parameters for the blocks. |
| `level_k` | `1` | ILU(k) level when `ilu_type="iluk"`. |
| `rank_k` | `5` | Target rank of each low-rank correction; `0` disables it. |
| `theta` | `0.0` | Omitted modes get the factor `1 / (1 - theta)`; must differ from 1. |
| `arnoldi_tol` | `1e-12` | Arnoldi convergence tolerance. |
| `arnoldi_maxiter` | `600` | Matrix-vector products per level. |
| `arnoldi_maxits` | `3` | Restart cycles per level; `None` for no limit. |
| `arnoldi_rand_init` | `True` | Random start vector; `False` for all ones. |
| `arnoldi_seed` | `0` | Seed of the private random generator. |
| `partition` | `"auto"` | `"kway"` (needs the extension), `"spectral"`, or `"auto"`: k-way when the extension is available. |
| `backend` | `None` | Kernel selection for blocks, ILU and solves. |
| `check_finite`, `check_stability` | `True` | As in `ilu0`; the trial solve is made for each ILU factor. |

Attributes and methods:

| Name | Meaning |
| --- | --- |
| `n`, `dtype`, `backend` | Order, working type, kernels. |
| `partition` | `"kway"`, `"spectral"` or `"custom"`. |
| `p`, `p_inv`, `lev_ptr`, `nlev` | The hierarchy actually used. |
| `levels` | One dict per level with blocks, factors and correction arrays. |
| `nnz_ilu`, `nnz_lowrank`, `nnz` | Stored entries in the ILU factors, the low-rank arrays, and both. |
| `fill_factor()` | `factor_nnz(M) / A.nnz`. |
| `solve(b)`, `M(b)` | Apply the preconditioner. |
| `to_linear_operator()` | SciPy `LinearOperator`. |

## Result objects

### ILUResult {#iluresult}

<!-- no-run -->
```python
class ILUResult(
    L: csr_matrix,
    D: npt.NDArray[Any],
    U: csr_matrix,
    E: Optional[csr_matrix] = None,
    F: Optional[csr_matrix] = None,
    S: Optional[csr_matrix] = None,
    n: Optional[int] = None,
    nB: Optional[int] = None,
    *,
    backend: Optional[str] = None,
)
```

Returned by `ilu0`, `iluk`, `ilut` and `iluc`. You rarely build one
yourself. [Partial ILU](/methods/partial-ilu/) explains the blocks.

| Attribute or method | Meaning |
| --- | --- |
| `L` | Strict lower triangle (unit diagonal implied), CSR, `n × n`. |
| `U` | Strict upper triangle, CSR, `n × n`. |
| `D` | Reciprocal pivots; `D[:nB]` are used. |
| `n`, `nB` | Order and number of eliminated rows (`nB == n` for a full factorization). |
| `E`, `F`, `S` | For `nB < n`: transformed couplings `E_orig @ inv(U_B)` and `inv(L_B) @ F_orig`, and the approximate Schur complement. `None` otherwise. |
| `dtype`, `backend` | Working type and the kernels used by `solve`. |
| `nnz` | `L.nnz + U.nnz` (+ `S.nnz`). Pivots are not counted; see [`factor_nnz`](#factor_nnz). |
| `n_pivot_replaced`, `first_pivot_replaced` | Number of replaced tiny pivots and the first such row (zero-based, `-1` if none). |
| `solve(b)`, `M(b)` | Apply $(LU)^{-1}$ to a vector of shape `(n,)` or `(n, 1)`, or to every column of an `(n, k)` array. A partial factorization solves the leading block and passes the rest through. |
| `to_linear_operator()` | SciPy `LinearOperator` that calls `solve`. |
| `to_complete()` | The leading `nB × nB` factors with their diagonals restored. |
| `with_schur_solver(solver, *, p=None, q=None)` | Build a [`TwoLevel`](#twolevel) preconditioner. |

### ILUTPResult {#ilutpresult}

<!-- no-run -->
```python
class ILUTPResult(L, D, U, perm, npivots=0, nzero_pivots=0, *, backend=None,
                  first_zero=-1)
```

Returned by [`ilutp`](#ilutp). A subclass of `ILUResult` (always a full
factorization) with these additions:

| Attribute | Meaning |
| --- | --- |
| `perm`, `iperm` | Column permutation and its inverse; the factors approximate `A[:, perm]`. `solve` undoes it. |
| `npivots` | Number of column swaps. |
| `nzero_pivots` | Number of zero pivots replaced (also in `n_pivot_replaced`). |

[Method page](/methods/ilutp/)

### TwoLevel {#twolevel}

<!-- no-run -->
```python
class TwoLevel(factors, solver, *, p=None, q=None)
```

A partial ILU combined with a solver for its Schur complement, applied in
the original ordering. Build it with `M.with_schur_solver(solver, p=p, q=q)`.
[Method page](/methods/partial-ilu/)

| Parameter | Meaning |
| --- | --- |
| `factors` | A partial `ILUResult` (`nB < n`). |
| `solver` | Solver for `S`: an object with `solve`, a callable, a matrix used as an explicit inverse, or a `LinearOperator`. |
| `p`, `q` | Row and column permutations that produced the factored matrix `A[p][:, q]`. Give only `p` for a symmetric permutation; omit both for the original ordering. |

Attributes: `factors`, `schur_solver`, `n`, `dtype`, `backend`, `p`, `q`.
Methods: `solve(b)`, `__call__`, `to_linear_operator()`. It has no `nnz`;
use [`factor_nnz`](#factor_nnz).

### FSAI0Result {#fsai0result}

<!-- no-run -->
```python
class FSAI0Result(L: csr_matrix, *, backend: Optional[str] = None)
```

Returned by [`fsai0`](#fsai0). `L` is the lower triangular factor $G$;
`solve(b)` returns `L.conj().T @ (L @ b)`. Also `n`, `dtype`, `backend`,
`nnz`, `__call__` and `to_linear_operator()`.

### ARMSResult {#armsresult}

<!-- no-run -->
```python
class ARMSResult(n, levels, last, dtype, params, last_solver)
```

Returned by [`arms`](#arms).

| Attribute or method | Meaning |
| --- | --- |
| `n`, `dtype`, `backend` | Order, working type, kernels. |
| `variant` | `"itsol"` or `"armsc"`. |
| `nlev` | Number of reductions actually performed. |
| `levels`, `last` | Per-level data and the factorization of the last Schur complement. |
| `last_solver` | Solver used on the last block: `"ilutp"` or `"ilut"` (ITSOL), `"spilu"`, `"splu"` or `"ilut"` (armsC). |
| `params` | The expanded parameters. |
| `n_pivot_replaced`, `first_pivot_replaced` | Number of replaced pivots over all levels and the row of `A` of the first one (`-1` if none). |
| `nnz` | Stored entries. |
| `solve(b)`, `M(b)` | Apply; accepts `(n,)` or `(n, k)` and keeps the shape. |
| `to_linear_operator()` | SciPy `LinearOperator`. |

### SuperLUResult {#superluresult}

<!-- no-run -->
```python
class SuperLUResult(lu: Any, perm: npt.NDArray[np.int64], dtype: Any)
```

Returned by [`superlu`](#superlu). `lu` is SciPy's `SuperLU` object for
the permuted matrix, `perm` the symmetric permutation, plus `n`, `dtype`
and `nnz` (`lu.L.nnz + lu.U.nnz`). `solve(b)`, `matvec(b)` and `M @ b`
apply the factors to `(n,)` or `(n, k)` arrays. It has no `__call__` or
`to_linear_operator`; SchurILU's solvers accept it directly through
`solve`.

### factor_nnz {#factor_nnz}

<!-- no-run -->
```python
def factor_nnz(M) -> int:
```

Count the stored numerical entries of a preconditioner, each pivot once.
`factor_nnz(M) / A.nnz` is the fill ratio.

| Object | Count |
| --- | --- |
| `ILUResult` | `M.nnz + M.nB` (strict triangles, Schur complement, one pivot per eliminated row) |
| `TwoLevel` | the leading factors plus `factor_nnz` of the Schur solver |
| `GeMSLR` | ILU factors, low-rank arrays, couplings and one entry per row |
| `ARMSResult` | all levels and the last factorization |
| `SuperLUResult`, SciPy `SuperLU` | nnz(`L`) + nnz(`U`) − n (`L`'s unit diagonal not counted) |
| `FSAI0Result`, sparse matrix | `nnz` |
| dense array | `size` |

Other objects raise `TypeError`. Index arrays and workspace are not
counted. [Guide](/guide/choosing-a-preconditioner/#a-tuning-recipe)

## Krylov solvers

`A` may be a sparse matrix, a dense array, a SciPy `LinearOperator` or a
callable `v -> A v`. `M` may be `None`, any result object above, a sparse
or dense matrix (applied by multiplication, as an explicit inverse), a
`LinearOperator`, a callable, or any object with `solve`. Which
combinations keep the whole iteration in C++ is listed under
[keeping the iteration in C++](/guide/backends/#keeping-the-iteration-in-c).

### fgmres {#fgmres}

<!-- no-run -->
```python
def fgmres(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    deflation: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
```

Restarted flexible GMRES with right preconditioning.
[Method page](/solvers/fgmres/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `b` | | Right-hand side, shape `(n,)` or `(n, 1)`, or [several](/solvers/block/) in an `(n, k)` array. The types of `b` and `x0` set the working precision, at least single; a complex `A`, `M` or `x0` gives `complex128`. |
| `x0` | `None` | Initial guess (zeros), same shape as `b`. |
| `M` | `None` | Preconditioner (identity). |
| `tol`, `atol` | `1e-6`, `None` | Stop when the recomputed residual satisfies `norm(b - A x) <= max(atol, tol * norm(b))`; `None` means `atol=0`. For `k` columns, one number or a sequence of `k` numbers. |
| `maxiter` | `1000` | Total inner iterations across restarts (block iterations with `method="block"`). |
| `restart` | `20` | Krylov subspace size per cycle. |
| `callback` | `None` | Called with the absolute residual norm (estimate inside a cycle, recomputed at its end) after each iteration, or with an array of `k` norms. |
| `method` | `"auto"` | For `k >= 2` columns: `"block"` (one shared Krylov space), `"pseudo"` (separate recurrences) or `"auto"` (`"block"` in single and double precision). |
| `block_size` | `None` | Largest group of columns for `"block"`; `None` means 8. |
| `deflation` | `None` | For `"block"`: `"step"` (the default), `"restart"` or `"rank"`; see [block FGMRES](/solvers/block/#block-fgmres). |
| `backend` | `None` | Kernel selection for the iteration. |

**Returns** `(x, info)`: `x` is one-dimensional; `info == 0` on
convergence, and a positive `info` (the iteration count) when `maxiter`
is reached. For `b` of shape `(n, k)` with `k >= 2`, `x` has the same
shape and `info` is an integer array of length `k`.

### fgmrez {#fgmrez}

<!-- no-run -->
```python
def fgmrez(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    deflation: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
```

`fgmres` in complex arithmetic: the working type is at least
`complex128`. Use it when a real system has a complex preconditioner or
callback. Same parameters and return value as [`fgmres`](#fgmres).
[Method page](/solvers/fgmres/)

### pcg {#pcg}

<!-- no-run -->
```python
def pcg(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
```

Preconditioned conjugate gradients for Hermitian positive definite `A`
with a Hermitian positive definite `M`. [Method page](/solvers/pcg/)

Parameters as in [`fgmres`](#fgmres), without `restart` and `deflation`;
`callback` receives the residual norm. **Returns** `(x, info)`: `info == 0` on
convergence, `-k` for a breakdown at iteration `k` (nonpositive
curvature or $r^H z$), positive when `maxiter` is reached. A
preconditioner that returns NaN or Inf raises `ValueError`. For several
right-hand sides `x` and `info` are arrays as in `fgmres`.

### pcg_snapshots {#pcg_snapshots}

<!-- no-run -->
```python
def pcg_snapshots(
    A: Operator,
    b: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    *,
    base: int,
    maxiter: int,
    depths: Optional[npt.ArrayLike] = None,
    probabilities: Optional[npt.ArrayLike] = None,
    nsamples: int = 1,
    seed: int = 0,
    tol: Optional[npt.ArrayLike] = None,
    atol: npt.ArrayLike = 0.0,
    backend: Optional[str] = None,
) -> PCGSnapshots:
```

Selected iterates of one PCG run from zero, for randomized truncation. Each
column of `b` follows its own recurrence. New after version 0.3.0.
[Details](https://github.com/Hitenze/SchurILU/blob/main/docs/pcg-snapshots.md)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `base` | | Iterate that is always kept. |
| `maxiter` | | Largest depth that can be sampled. |
| `depths` | `None` | Depths in `base+1, …, maxiter`; `None` draws them. |
| `probabilities` | `None` | One positive weight per depth (uniform). |
| `nsamples`, `seed` | `1`, `0` | Number of draws with replacement and their seed. |
| `tol`, `atol` | `None`, `0.0` | Stopping tolerances as in [`pcg`](#pcg); `None` means 32 machine epsilons. |

**Returns** a [`PCGSnapshots`](#pcgsnapshots). A breakdown raises
`numpy.linalg.LinAlgError`.

### PCGSnapshots {#pcgsnapshots}

| Attribute | Meaning |
| --- | --- |
| `x_base` | Iterate at depth `base`, with the shape of `b`. |
| `x_prev`, `x_diff` | For each sample `j`, the iterate `x_{j-1}` and the increment `x_j - x_{j-1}`; the first axis is the sample. |
| `samples`, `prob` | Sampled depths and their probabilities. |
| `steps`, `info` | Iterations and status of each column. |
| `base`, `maxiter` | The arguments. |

`estimate()` averages `x_base + x_diff / prob` over the samples. Its
expectation is the iterate at depth `maxiter`.

### solve {#solve}

<!-- no-run -->
```python
def solve(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    *,
    solver: str,
    **options: Any,
) -> Tuple[npt.NDArray[Any], Any]:
```

Call the solver named `"pcg"`, `"fgmres"` or `"fgmrez"` with the given
`options` and return its `(x, info)`. An unknown name raises `ValueError`,
an option that the solver does not have `TypeError`.
[Overview](/solvers/#choosing-the-solver-by-name)

## Eigenvalue estimates

### planczos {#planczos}

<!-- no-run -->
```python
def planczos(
    A: Operator,
    v0: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    backend: Optional[str] = None,
) -> npt.NDArray[Any]:
```

Preconditioned Lanczos: Ritz values of $MA$ for Hermitian `A` and a fixed
Hermitian positive definite inverse action `M`, computed in the
$M^{-1}$ inner product. A complex `A` or `M` that is found not to be
Hermitian raises `ValueError`. [Method page](/solvers/eigenvalues/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `v0` | | Nonzero start vector of length `n`. |
| `M` | `None` | Preconditioner (identity). |
| `m` | `50` | Number of Lanczos steps (at most `n`). |

**Returns** the Ritz values as a real array in ascending order. Fewer
than `m` are returned when the recurrence terminates early.

### lanczos_tridiagonal {#lanczos_tridiagonal}

<!-- no-run -->
```python
def lanczos_tridiagonal(
    A: Operator,
    v0: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    reorth: Optional[int] = None,
    backend: Optional[str] = None,
) -> LanczosResult:
```

The Lanczos recurrence of [`planczos`](#planczos) with its tridiagonal
matrix, for Gauss quadrature of $v_0^* f(A) v_0$. New after version 0.3.0.
[Details](https://github.com/Hitenze/SchurILU/blob/main/docs/lanczos.md)

`A`, `v0`, `M` and `m` are those of `planczos`. `reorth` limits the
reorthogonalization to the last `reorth` vectors; `None` uses all of them
and `0` only the three-term recurrence. **Returns** a
[`LanczosResult`](#lanczosresult).

### LanczosResult {#lanczosresult}

| Attribute or method | Meaning |
| --- | --- |
| `d`, `e` | Diagonal and subdiagonal of the tridiagonal matrix. |
| `weight` | $v_0^* M v_0$. |
| `steps`, `reason` | Completed steps, and why the run ended: `"steps"`, `"dimension"` or `"invariant_subspace"`. |
| `reorth`, `backend` | Reorthogonalization window and backend used. |
| `nodes_weights(k=None)` | Gauss nodes and weights (with sum 1) of the leading `k` steps. |
| `quadrature(f, k=None, normalized=False)` | `weight` times the weighted sum of `f` at the nodes; `normalized=True` leaves out `weight`. |

### arnoldi {#arnoldi}

<!-- no-run -->
```python
def arnoldi(
    matvec: Operator,
    n: int,
    neig: int = 5,
    neig_keep: Optional[int] = None,
    tol: float = 1e-12,
    maxiter: int = 600,
    orthtol: float = 1e-16,
    *,
    maxits: Optional[int] = None,
    dtype: npt.DTypeLike = np.float64,
    v0: Optional[npt.ArrayLike] = None,
    seed: Optional[int] = 0,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], npt.NDArray[Any], int, int]:
```

Thick-restart Arnoldi for the Schur vectors of the eigenvalues of largest
modulus. GeMSLR uses it to build its low-rank corrections.
[Method page](/solvers/eigenvalues/)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `matvec` | | Matrix, `LinearOperator` or callable. |
| `n` | | Order of the operator. |
| `neig` | `5` | Number of dominant Schur vectors to converge. |
| `neig_keep` | `neig` | Number to return (at most `neig`). |
| `tol` | `1e-12` | Convergence tolerance on the residual coupling. |
| `maxiter` | `600` | Budget of matrix-vector products. |
| `orthtol` | `1e-16` | Breakdown and reorthogonalization threshold (at least machine epsilon). |
| `maxits` | `None` | Maximum restart cycles; `None` for no limit within `maxiter`. |
| `dtype` | `float64` | Basis type; use a complex type for complex operators. |
| `v0`, `seed` | `None`, `0` | Start vector, or the seed of a random one. |

**Returns** `(V, H, m, iters)`: the `n × m` Schur basis, the `m × m`
projected (quasi-)triangular matrix, the retained dimension `m` and the
number of matrix-vector products.

## Orderings and partitioning

Orderings return a new-to-old permutation `p` as an `int64` array: factor
`permute(A, p)`, which is `A[p][:, p]`.

### rcm {#rcm}

<!-- no-run -->
```python
def rcm(
    A: Union[spmatrix, npt.ArrayLike], *, backend: Optional[str] = None
) -> npt.NDArray[np.int64]:
```

Reverse Cuthill–McKee ordering of the symmetrized pattern. The C++
version starts at a pseudo-peripheral vertex; the Python version calls
SciPy's `reverse_cuthill_mckee`, which may give a different ordering.
[Method page](/orderings/rcm/)

### amd {#amd}

<!-- no-run -->
```python
def amd(
    A: Union[spmatrix, npt.ArrayLike], dense: float = 10.0, *,
    backend: Optional[str] = None,
) -> npt.NDArray[np.int64]:
```

Approximate minimum degree ordering. Rows with more than
`max(16, dense * sqrt(n))` entries are treated as dense and ordered last.
[Method page](/orderings/amd/)

### nested_dissection {#nested_dissection}

<!-- no-run -->
```python
def nested_dissection(
    A: Union[spmatrix, npt.ArrayLike], leaf_size: int = 256, *,
    backend: Optional[str] = None,
) -> npt.NDArray[np.int64]:
```

Nested dissection ordering. Subgraphs of at most `max(leaf_size, 8)`
vertices are not split further; `leaf_size` must be positive.
[Method page](/orderings/nested-dissection/)

### reorder {#reorder}

<!-- no-run -->
```python
def reorder(
    A: Union[spmatrix, npt.ArrayLike], method: str = "amd", **kwargs: Any
) -> npt.NDArray[np.int64]:
```

Dispatch to `rcm`, `amd` (default) or `nested_dissection` (`"nd"` or
`"nested_dissection"`), forwarding `kwargs`. [Overview](/orderings/)

### permute {#permute}

<!-- no-run -->
```python
def permute(
    A: Union[spmatrix, npt.ArrayLike], perm: npt.ArrayLike, q=None, *,
    backend: Optional[str] = None,
) -> csr_matrix:
```

Return `A[perm][:, q]` as CSR; `q=None` reuses `perm`. [Overview](/orderings/)

### ddpq {#ddpq}

<!-- no-run -->
```python
def ddpq(
    A: Union[spmatrix, npt.ArrayLike], tol: float = 0.1, *, scan: str = "matlab",
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
```

Diagonal-dominance ordering: row and column permutations `p`, `q` and a
size `nB` such that the leading `nB × nB` block of `A[p][:, q]` has
large diagonal entries. `tol` lies in `[0, 1]`; empty rows are skipped.
`scan="matlab"` visits columns in sorted order; with `"c"` the first
maximum moves to the front. [Method page](/orderings/ddpq/)

### multilevel_partition {#multilevel_partition}

<!-- no-run -->
```python
def multilevel_partition(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int = 2,
    k: int = 4,
    minsep: int = 16,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
```

Multilevel ordering by recursive spectral partitioning. At each level the
remaining graph is split into `k` parts; interior vertices are ordered
first and the separator vertices go on to the next level. Stops after
`nlev` levels or when at most `max(minsep, k)` vertices remain.
**Returns** `(p, lev_ptr, nlev)`. [Method page](/orderings/partitioning/)

### spectral_kway {#spectral_kway}

<!-- no-run -->
```python
def spectral_kway(A: Union[spmatrix, npt.ArrayLike], k: int) -> npt.NDArray[np.int32]:
```

Partition the graph of `A` into `k` parts by recursive spectral bisection
(Fiedler vectors). **Returns** one label per vertex.
[Method page](/orderings/partitioning/)

### unweighted_laplacian {#unweighted_laplacian}

<!-- no-run -->
```python
def unweighted_laplacian(
    A: Union[spmatrix, npt.ArrayLike]
) -> Tuple[csr_matrix, csr_matrix, csr_matrix]:
```

Graph Laplacian $L = D - W$ of the symmetrized pattern, ignoring the
diagonal. **Returns** `(L, W, D)`: Laplacian, adjacency and degree
matrices. [Method page](/orderings/partitioning/)

### connected_components {#connected_components}

<!-- no-run -->
```python
def connected_components(A: Union[spmatrix, npt.ArrayLike]) -> List[List[int]]:
```

Connected components of the graph of `A`, each listed in breadth-first
order starting at its smallest unused vertex.
[Method page](/orderings/partitioning/)

### kway_partition {#kway_partition}

<!-- no-run -->
```python
def kway_partition(
    A: Union[spmatrix, npt.ArrayLike],
    k: int,
    *,
    method: str = "auto",
    ufactor: float = 30.0,
    niter: int = 10,
    ncuts: int = 1,
    seed: int = 0,
    contig: bool = False,
) -> npt.NDArray[np.int64]:
```

Import from `schurilu.reordering`. Multilevel k-way graph partitioning
in C++ (requires the extension; raises `RuntimeError` otherwise).
`method` is `"kway"`, `"recursive"` (bisection) or `"auto"` (recursive
for `k < 8`). `ufactor` is the allowed imbalance in thousandths, `niter`
the refinement passes, `ncuts` the number of trials, `contig` reassigns
disconnected pieces of parts (k-way method only). **Returns** one label per vertex.
[Method page](/orderings/partitioning/)

### multilevel_partition_kway {#multilevel_partition_kway}

<!-- no-run -->
```python
def multilevel_partition_kway(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int = 2,
    k: int = 4,
    minsep: int = 16,
    *,
    method: str = "auto",
    ufactor: float = 30.0,
    niter: int = 10,
    ncuts: int = 1,
    seed: int = 0,
    contig: bool = False,
    return_domains: bool = False,
) -> Any:
```

Import from `schurilu.reordering`. Like
[`multilevel_partition`](#multilevel_partition) with k-way partitioning;
options as in `kway_partition`. **Returns** `(p, lev_ptr, nlev)`, plus
domain boundaries when `return_domains=True`. Without the extension it
warns and falls back to spectral partitioning, except that
`return_domains=True` raises `RuntimeError`.
[Method page](/orderings/partitioning/)

### partition_edge_cut {#partition_edge_cut}

<!-- no-run -->
```python
def partition_edge_cut(A: Union[spmatrix, npt.ArrayLike], part: npt.ArrayLike) -> int:
```

Import from `schurilu.reordering`. Count the undirected edges whose
endpoints have different labels in `part`.
[Method page](/orderings/partitioning/)

## Utilities

Import these from `schurilu.utils`.

### fd3d {#fd3d}

<!-- no-run -->
```python
def fd3d(
    nx: int,
    ny: int = 1,
    nz: int = 1,
    shift: Union[float, complex, np.number] = 0.0,
    dtype: npt.DTypeLike = np.float64,
) -> csr_matrix:
```

Finite difference Laplacian with Dirichlet boundary conditions on an
`nx × ny × nz` grid (3-, 5- or 7-point stencil with diagonal 2, 4 or 6),
minus `shift` times the identity. A complex `shift` gives a complex
matrix. `nz > 1` requires `ny > 1`.

### rlap2d {#rlap2d}

<!-- no-run -->
```python
def rlap2d(
    nx: int,
    ny: int,
    epsilon: Union[float, np.floating, np.integer],
    theta: Union[float, np.floating, np.integer],
    shift: Union[float, complex, np.number] = 0.0,
    dtype: npt.DTypeLike = np.float64,
    D: Union[float, complex, np.number] = 1.0,
) -> csr_matrix:
```

Rotated anisotropic 2-D diffusion operator on an `nx × ny` grid with a
9-point Dirichlet stencil: anisotropy ratio `epsilon` (positive), angle
`theta` in radians, diffusion scale `D`, minus `shift` times the
identity.

### ensure_csr {#ensure_csr}

<!-- no-run -->
```python
def ensure_csr(A: Union[spmatrix, npt.ArrayLike], finite: bool = False) -> csr_matrix:
```

Return canonical CSR storage (sorted indices, no duplicates) without
modifying the input. With `finite=True`, raise `ValueError` for NaN or
Inf entries.

### get_dtype {#get_dtype}

<!-- no-run -->
```python
def get_dtype(
    A: Union[spmatrix, npt.ArrayLike], dtype: Optional[npt.DTypeLike] = None
) -> np.dtype:
```

The working type for `A`: `dtype` if given, else the type of `A`, with
boolean and integer types mapped to `float64`.

### is_complex_dtype {#is_complex_dtype}

<!-- no-run -->
```python
def is_complex_dtype(dtype: npt.DTypeLike) -> bool:
```

`True` for complex floating types.
