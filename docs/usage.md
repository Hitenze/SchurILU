# Using SchurILU

## Choosing the kernels

The default mode, `"auto"`, uses compiled kernels when available. Set
`SCHURILU_BACKEND=python` before import or use `set_backend("python")` to
change the global selection. A `use_backend` context restores the previous
selection on exit. Keep construction and solves in the same context when
comparing implementations.

```python
import schurilu
from schurilu.utils import fd3d

print(schurilu.get_backend(), schurilu.backend.compiled_available())
with schurilu.use_backend("python"):
    M = schurilu.ilut(fd3d(4))
    y = M.solve([1., 1., 1., 1.])
```

| Method | Implementation |
|---|---|
| `ilu0`, `iluk`, `ilut`, `iluc`, ILU triangular solves, `ddpq` | Python or C++ |
| `ilutp` | Python in `"auto"` and `"python"` modes. Explicit `"cpp"` mode raises `NotImplementedError`. |
| `arms` | Python reduction for `"itsol"`. The `"armsc"` variant uses the selected ILUT kernels. |
| `fsai0`, `superlu` | NumPy/SciPy and SciPy's SuperLU, respectively |
| `GeMSLR` | Selected ILU kernels with independently chosen partitioning |
| AMD, nested dissection, k-way partitioning | Require the compiled extension. RCM and spectral partitioning work without it. |

`get_backend()` reports the resolved ILU backend. For instance, `"auto"` may
resolve to `"cpp"` while `ilutp` still runs in Python.
`set_backend("cpp")` requires the extension and raises `ImportError` without it.

## ILU factorizations

Use a square matrix with finite entries. The ILU routines accept SciPy sparse
matrices and dense arrays. They support `float32`, `float64`, `complex64` and
`complex128`. Integer and boolean inputs default to `float64`.

| Factorization and defaults | Fill and dropping |
|---|---|
| `ilu0(A)` | Keep the original sparsity pattern. |
| `iluk(A, lfil=1)` | Keep entries up to the specified level of fill. |
| `ilut(A, droptol=1e-2, lfil=100, drop_fill=True)` | Drop by row threshold and limit the number of entries retained per row. |
| `iluc(A, droptol=1e-2, lfil=100, drop=0)` | Crout ILU limits each column of L and row of U, excluding the diagonal. |
| `ilutp(A, droptol=1e-2, lfil=100, permtol=0.1, mband=None)` | ILUT with threshold column pivoting. Use scalar tolerances and limits or separate `(L, U)` pairs. |

`ilu0`, `iluk` and `ilut` accept `modified=True` to compensate for dropped
entries. They also support partial factorization through `nB`. The default
`nB=None` factors the whole matrix.

### ILUT, Crout ILU and ILUTP

- **ILUT** scales the threshold by the mean magnitude of the original stored
  entries of each row. Explicit zeros count in that mean. An empty row has
  scale zero. The default drops small fill during elimination. Set
  `drop_fill=False` to let it contribute to later updates before filtering the
  completed row. The fill limit still applies at `droptol=0`.
- **Crout ILU** uses the pivot-based rule `drop=0` (alias `"itsol"`).
  Rule `1` uses row and column averages. Rules `2`, `3` and `4` use inverse
  norm estimates. Use `drop="matlab", lfil=None` for original row and column
  2-norms and unlimited fill. Ties at the fill limit favor smaller indices.
  The keyword `symmetrize_pattern=True` adds explicit zeros at missing
  transpose positions.
- **ILUTP** searches the remaining row by default. Set `permtol=0` or
  `mband=0` to disable column swaps. For `M = ilutp(A)`, the factors approximate
  `A[:, M.perm]`. The `solve` method undoes the permutation. Inspect `M.npivots`
  for column swaps and `M.nzero_pivots` for exact zero replacements.

### Pivot handling

`ilu0`, `iluk` and `ilut` detect pivots below
`max(tiny, eps * row_max)` in magnitude. The replacement magnitude is
`(1e-4 + t) * row_mean`, bounded below by that floor. Here `t` is zero
for ILU(0) and ILU(k), or the leading block's drop tolerance for ILUT.
A nonpositive or nonfinite replacement size defaults to one before applying
the floor. An all-zero row uses `row_max=1`. Nonzero pivots retain their
sign or complex phase. Exact zeros receive a positive real value.

Modified ILU(0) raises tiny pivots only to the floor to preserve near-zero
row sums. These routines warn once per factorization with replacements.
Check `M.n_pivot_replaced` and `M.first_pivot_replaced` (zero-based, `-1` if
none). Crout ILU, ILUTP and ARMS use their own pivot rules.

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
Complex SuperLU factorizations on this block run in a separate process with
a 60-second timeout per attempt. Inspect `M.params` for expanded parameters
and `M.last_solver` for the solver actually used.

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
b = np.ones(A.shape[0])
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
- Thick-restart Arnoldi uses a private random generator with
  `arnoldi_seed=0`. Set `arnoldi_rand_init=False` for an all-ones start.
  The defaults per level are `arnoldi_tol=1e-12`, `arnoldi_maxiter=600`
  matrix-vector products and `arnoldi_maxits=3` cycles. Complex systems use
  conjugate inner products and the projector formed with `Z.conj().T`.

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
  `permute(A, p)` returns `A[p][:, p]`.

## FSAI(0) and SuperLU

`fsai0(A)` builds a factorized sparse approximate inverse on the lower
triangular pattern. It stores the factor as `M.L` and applies
`M.L.conj().T @ M.L`. The default `repair=False` raises `LinAlgError`
when the Hermitian positive definiteness check fails. With
`repair=True`, the routine can take the Hermitian part and shift the
diagonal to strict dominance. Each correction emits a warning. These corrections affect only the preconditioner.

```python
import numpy as np
from schurilu import fsai0, pcg
from schurilu.utils import fd3d

A = fd3d(12, 12)
b = np.ones(A.shape[0])
x, info = pcg(A, b, M=fsai0(A), tol=1e-8)
print(info)
```

`superlu(A, droptol=1e-4, fill_factor=20.0, ordering="nd")` calls SciPy's
`spilu`. Use `droptol=0` or `None` for complete LU via `splu`. Without the
extension, SuperLU substitutes RCM for AMD or nested dissection.
An explicit `perm` overrides `ordering`.

## Solvers and right-hand sides

Use `fgmres` for real systems, `fgmrez` for complex arithmetic and `pcg`
for Hermitian positive definite systems with a compatible positive definite
preconditioner. `planczos` estimates eigenvalues using preconditioned Lanczos.

`fgmres`, `fgmrez` and `pcg` return `(x, info)`. Success (`info=0`) requires
the recomputed residual to satisfy `||b - A x|| <= max(atol, tol * ||b||)`.
Defaults are `tol=1e-6`, zero absolute tolerance and `maxiter=1000`.
The callback receives an absolute residual norm or an estimate each iteration.
PCG returns `info=-k` for breakdown at iteration `k`. A preconditioner that
returns NaN or Inf raises `ValueError`.

ILU, ILUTP, FSAI(0) and GeMSLR accept `solve(b)` with `b.shape` equal to
`(n,)` or `(n, 1)` and return a vector. ARMS and SuperLU also accept
`(n, k)` arrays and preserve the shape.
