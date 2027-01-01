# GeMSLR

GeMSLR, the generalized multilevel Schur complement low-rank
preconditioner, combines domain decomposition with low-rank corrections.
A multilevel graph partition splits the unknowns into domain interiors
and separators. The interiors are factored by ILU, block by block, and
the Schur complement on the separators is approximated recursively by the
next level plus a low-rank correction computed with Arnoldi's method. The
correction aims at the few eigenvalues that the ILU-based approximation
gets badly wrong, which is typical of indefinite problems.

[API reference](/reference/api/#gemslr)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex, nonsymmetric or indefinite |
| Hierarchy | Multilevel k-way partition into domains and separators (`nlev`, `k`, `minsep`) |
| Block factorization | ILUT (`droptol`, `lfil`) or ILU(k) (`level_k`) |
| Correction | `rank_k` Schur vectors per level from thick-restart Arnoldi |
| Kernels | Python and C++ |
| License | MIT; the threaded k-way partitioner behind `schurilu.parallel.GeMSLR` is LGPL-2.1-only (see [license](/reference/license/)) |

## When to use it

Try GeMSLR on indefinite or strongly nonsymmetric problems where ILU
needs large fill or stalls, such as shifted Laplacians and Helmholtz-type
equations. The low-rank part is controlled separately from the ILU:
raising `rank_k` makes the Schur complement inverse more accurate at a
storage cost linear in the separator size. (SchurILU rebuilds the whole
preconditioner when you change it.) The domain blocks are independent,
which is what makes the method parallel in its original setting.
SchurILU runs in one process, on one thread or, with
[`schurilu.parallel.GeMSLR`](/guide/parallel/), on several.

For an incomplete factorization with its own multilevel reduction, see
[ARMS](/methods/arms/). For the partitioners, see
[graph partitioning](/orderings/partitioning/); for the Schur complement
background, see the [primer](/primer/schur-complements/).

## How it works

**Partitioning.** A $k$-way partitioner splits the graph of $A + A^T$ into
$k$ parts. Every vertex with a neighbour in another part becomes a
separator vertex; the others are domain interiors, ordered part by part.
The partitioner is then applied to the subgraph induced by the separator,
and so on. Partitioning stops after `nlev - 1` rounds, when at most
`max(minsep, k)` unknowns remain, or when a round leaves no interior
vertices. This gives a symmetric permutation `p` and level pointers
`lev_ptr`; level $l$ (counting from one) owns the unknowns
`p[lev_ptr[l-1]:lev_ptr[l]]`. In that ordering the trailing matrix from
level $l$ on splits as

$$
A_l = \begin{pmatrix} B_l & F_l \\ E_l & C_l \end{pmatrix},
\qquad C_l = A_{l+1},
$$

where $B_l$ is block diagonal with one block per domain. With $t$ the
number of levels (`M.nlev`), the last level $A_t$ is the final separator.

**Schur complements.** Eliminating $B_l$ leaves the Schur complement
$S_l = C_l - E_l B_l^{-1} F_l$. GeMSLR never forms it. With ILU factors
$L_l U_l \approx B_l$ and $M_{l+1}^{-1}$ the preconditioner of the next
level (an approximate inverse of $C_l$), define

$$
\hat S_l = C_l - E_l (L_l U_l)^{-1} F_l,
\qquad
K_l = I - \hat S_l M_{l+1}^{-1},
\qquad\text{so}\qquad
\hat S_l^{-1} = M_{l+1}^{-1} (I - K_l)^{-1}.
$$

If $M_{l+1}^{-1}$ were an exact inverse of $\hat S_l$, $K_l$ would be
zero. The factor $(I - K_l)^{-1}$ multiplies the eigendirection of an
eigenvalue $\gamma$ of $K_l$ by $1/(1-\gamma)$, so the eigenvalues close
to one dominate the error. (For a Hermitian positive definite $A$ and
exact blocks, $K_l = E_l B_l^{-1} F_l C_l^{-1}$ has its eigenvalues in
$[0, 1)$, so the largest ones are the ones closest to one.) Arnoldi's
method applied to $K_l$ returns an orthonormal $Z_l$ with `rank_k`
columns and a small quasi-triangular $H_l$ with $K_l Z_l \approx Z_l H_l$,
a partial Schur form for the eigenvalues of largest modulus. Assuming
that the remaining eigenvalues equal $\theta$ gives

$$
\hat S_l^{-1} \approx M_{l+1}^{-1}
\left[ Z_l (I - H_l)^{-1} Z_l^H + \frac{1}{1-\theta}\,(I - Z_l Z_l^H) \right].
$$

With $\theta = 0$ the bracket is $I + Z_l[(I - H_l)^{-1} - I]Z_l^H$: the
next-level solve plus a rank-`rank_k` correction. The last level uses
$M_t^{-1} = (L_t U_t)^{-1}$, an ILU of the final separator.

**Setup.** Corrections are built from the bottom up, because $K_l$ needs
the finished $M_{l+1}^{-1}$:

```text
(p, lev_ptr) ← multilevel k-way partition of A
for l = 1, …, t − 1:  L(l) U(l) ← ILU of B(l)
L(t) U(t) ← ILU of the last separator A(t)
for l = t − 1, …, 1
    run Arnoldi on v ↦ v − Ŝ(l) M(l+1)⁻¹ v      # rank_k Schur vectors
    drop Schur directions whose eigenvalue is within √ε (l > 1: 0.01) of 1
    Z(l) ← Schur vectors;  G(l) ← (I − H(l))⁻¹
```

**Solve.** One application of the preconditioner, in the partitioned
ordering:

```text
function apply(l, b)                     # returns M(l)⁻¹ b
    if l = t: return (L(t) U(t))⁻¹ b
    split b into (f, g) at the end of level l
    z ← (L(l) U(l))⁻¹ f
    h ← g − E(l) z
    h ← Z G Zᴴ h + (h − Z Zᴴ h) / (1 − θ)
    y ← apply(l + 1, h)
    return (z − (L(l) U(l))⁻¹ F(l) y,  y)
```

SchurILU's details:

- **Error operator.** Arnoldi runs on $K_l = I - \hat S_l M_{l+1}^{-1}$,
  with the full recursive solve of the lower levels. In the paper the
  operator is $E_l (L_l U_l)^{-1} F_l C_l^{-1}$, which is the same matrix
  when $M_{l+1}^{-1} = C_l^{-1}$. Using the inexact solve lets the
  correction also repair the error of the lower levels.
- **Arnoldi.** Thick-restart Arnoldi (see
  [eigenvalue estimates](/solvers/eigenvalues/#arnoldi)) with a seeded
  random start, at most `arnoldi_maxiter` products and `arnoldi_maxits`
  cycles. Its result is used even if it has not converged to
  `arnoldi_tol`; there is no warning in that case.
- **Full rank.** When `rank_k` is at least the separator size and the
  product budget covers it, GeMSLR applies $K_l$ to every coordinate
  vector and inverts $I - K_l$ exactly. This costs storage quadratic in
  the separator size.
- **Safeguards.** Directions whose eigenvalue lies within $\sqrt{\varepsilon}$
  (times the largest eigenvalue modulus, if that exceeds one) of 1 are
  removed with a warning, since $I - H_l$ would be nearly singular. Inside
  ($l > 1$) the limit is 0.01, without a warning, and the level above gets one
  more direction for each one removed: an inner Schur complement can be nearly
  singular although $A$ is not. If
  $I - H_l$ is singular anyway, that level gets no correction.
- **Precision.** A nonempty correction is computed in at least double
  precision, and the preconditioner then reports that type. Complex
  matrices use $Z_l^H$, the conjugate transpose.
- **Not implemented.** The optional inner GMRES on the top-level Schur
  complement and the distributed-memory parallelism of parGeMSLR.

## From the literature

GeMSLR was introduced by Dillon, Kalantzis, Xi and Saad
([2018](/reference/bibliography/#dillon-et-al-2018)); SchurILU follows
the description in the parGeMSLR paper. Note the different letters: the
paper's $p$ partitions and rank $k$ are SchurILU's `k` and `rank_k`. The
paper summarizes the preconditioner:

> Each approximate inverse is the sum of two terms, with the first term
> being an approximate inverse of the interface coupling matrix, and the
> second term being a low-rank correction which aims at bridging the gap
> between the first term and the actual Schur complement matrix inverse
> associated with that level.
>
> — [Xu et al. (2022)](/reference/bibliography/#xu-et-al-2022), arXiv v1, p. 2

With exact blocks the paper writes $S = (I - G)C$ with its own
$G = E B^{-1} F C^{-1}$ (this page's $K_l$ with exact blocks, not the
stored $G_l$), and a Schur decomposition $G = WRW^H$. The
correction $W[(I-R)^{-1} - I]W^H$ has eigenvalues $\gamma/(1-\gamma)$ for
the eigenvalues $\gamma$ of $G$, which is why a few vectors suffice:

> Therefore, as long as the eigenvalues of the latter matrix are not
> located close to one, the matrix $C(S^{-1} - C^{-1}) = W[(I - R)^{-1} - I]W^H$
> can be approximated by a low-rank matrix, i.e., $S^{-1}$ is approximately
> equal to $C^{-1}$ plus some low-rank correction.
>
> — [Xu et al. (2022)](/reference/bibliography/#xu-et-al-2022), arXiv v1, p. 4

The levels come from repeated partitioning of the separator:

> The multilevel partitioner then proceeds to the next level, l = 1, and
> applies the p-way vertex partitioner to the induced subgraph associated
> with the vertex separator at level l = 0.
>
> — [Xu et al. (2022)](/reference/bibliography/#xu-et-al-2022), arXiv v1, p. 5

SchurILU obtains each separator from an edge partition (both endpoints of
every cut edge) rather than from a vertex separator routine.

## Usage

`GeMSLR` is a class; constructing it builds the preconditioner. The
shifted Laplacian below has 11 negative eigenvalues:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
M = si.GeMSLR(A, nlev=3, k=4, rank_k=20)
print(M.partition, M.nlev, np.diff(M.lev_ptr))
print([level["Z"].shape for level in M.levels[:-1]])
print(f"nnz_ilu={M.nnz_ilu}  nnz_lowrank={M.nnz_lowrank}  fill={M.fill_factor():.2f}")
```

<!-- output -->
```text
kway 3 [6472 1270  258]
[(1528, 20), (258, 20)]
nnz_ilu=152369  nnz_lowrank=36520  fill=3.75
```

Level 1 holds 6472 interior unknowns in four domains, level 2 the 1270
interior unknowns of the first separator, and the last level the final
258 separator unknowns. Each of the two upper levels has a rank-20
correction, stored as $Z_l$ (separator size × 20) and the 20 × 20
matrix $G_l = (I - H_l)^{-1}$. `M.nlev` counts all levels, including the
last one. In [ARMS](/methods/arms/), `nlev` counts reductions instead and
`nlev=0` is valid; here `nlev=1` gives a single ILU of the whole matrix.

The rank trades storage for iterations, without changing the ILU part:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for rank_k in (0, 5, 20, 50):
    M = si.GeMSLR(A, nlev=3, k=4, rank_k=rank_k)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=50, maxiter=500, callback=history.append)
    print(f"rank_k={rank_k:2d}  fill={M.fill_factor():.2f}  iterations={len(history)}")
```

<!-- output -->
```text
rank_k= 0  fill=3.07  iterations=88
rank_k= 5  fill=3.23  iterations=80
rank_k=20  fill=3.75  iterations=51
rank_k=50  fill=4.82  iterations=44
```

`fill_factor()` is `factor_nnz(M) / A.nnz`; it counts the ILU factors,
the couplings and the dense correction arrays.

### Reusing a hierarchy

Pass `p` and `lev_ptr` (by keyword) to fix the hierarchy, for example to
compare block factorizations on the same partition. `M.partition` is then
`"custom"`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.GeMSLR(A, nlev=3, k=4, rank_k=20)
for ilu in ({"ilu_type": "ilut", "droptol": 1e-3, "lfil": 20},
            {"ilu_type": "iluk", "level_k": 1}):
    N = si.GeMSLR(A, p=M.p, lev_ptr=M.lev_ptr, rank_k=20, **ilu)
    history = []
    si.fgmres(A, b, M=N, tol=1e-8, restart=50, maxiter=500, callback=history.append)
    print(N.partition, ilu["ilu_type"], f"fill={N.fill_factor():.2f}", len(history))
```

<!-- output -->
```text
custom ilut fill=5.92 40
custom iluk fill=2.36 85
```

`p` maps new positions to original indices. `lev_ptr` starts at 0, ends
at `A.shape[0]` and is nondecreasing. You can also build them with
[`multilevel_partition`](/reference/api/#multilevel_partition).

### Partitioners

`partition="auto"` uses the compiled k-way partitioner whenever the
extension is available, even when the ILU runs in Python, and spectral
bisection otherwise. `partition="kway"` requires the extension.
`partition="spectral"` runs in Python with SciPy. On graphs whose
Fiedler vector is not unique, such as the cube above, the spectral split
can differ from run to run. If you need the same hierarchy every time,
compute it once and pass `p` and `lev_ptr`.

`schurilu.parallel.GeMSLR` partitions graphs of 16,384 or more vertices
with its own threaded k-way method, so its hierarchy differs from that of
`si.GeMSLR` on the same matrix. The hierarchy does not depend on the number
of threads. The [parallel guide](/guide/parallel/#comparison-with-the-serial-functions)
shows how to use the serial one instead.

### Result object

`M.solve(b)` (or `M(b)`) applies the preconditioner to a vector of shape
`(n,)` or `(n, 1)` and returns a vector, or to every column of an `(n, k)`
array. With `device="cuda"` it takes and returns tensors on the GPU.
`M.to_linear_operator()` wraps a CPU preconditioner for SciPy. Other attributes:

| Attribute | Meaning |
| --- | --- |
| `p`, `p_inv`, `lev_ptr` | Permutation (new to old), its inverse and the level pointers. |
| `nlev`, `partition` | Number of levels, including the last; `"kway"`, `"spectral"` or `"custom"`. |
| `levels` | One dict per level with the blocks `"B"`, `"E"`, `"F"`, `"C"`, the factor `"ilu_B"` and the correction `"Z"`, `"G"`; the last has `"ilu_C"`. |
| `nnz_ilu`, `nnz_lowrank`, `nnz` | Stored entries of the ILU factors, of the corrections, and both. |
| `fill_factor()` | `factor_nnz(M) / A.nnz`, including couplings. |
| `dtype`, `backend` | Working type and kernels. |

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `p`, `lev_ptr` | `None` | A supplied hierarchy; give both or neither. |
| `nlev` | `2` | Maximum number of levels, including the last. |
| `k` | `4` | Parts per partition (any integer ≥ 2). |
| `minsep` | `16` | Stop partitioning when at most `max(minsep, k)` unknowns remain. |
| `ilu_type` | `"ilut"` | Block factorization: `"ilut"` or `"iluk"`. |
| `droptol`, `lfil` | `1e-2`, `100` | ILUT parameters for every block. |
| `level_k` | `1` | Level of fill for `ilu_type="iluk"`. |
| `rank_k` | `5` | Correction rank per level; `0` disables the correction. |
| `theta` | `0.0` | Assumed value of the omitted eigenvalues; must differ from 1. |
| `arnoldi_tol` | `1e-12` | Arnoldi convergence tolerance. |
| `arnoldi_maxiter` | `600` | Matrix-vector products per level. |
| `arnoldi_maxits` | `3` | Restart cycles per level; `None` for no limit. |
| `arnoldi_rand_init` | `True` | Random start vector; `False` starts from all ones. |
| `arnoldi_seed` | `0` | Seed of the private random generator. |
| `partition` | `"auto"` | `"auto"`, `"kway"` or `"spectral"`. |
| `block_method`, `last_method` | `None` | Functions that factor the interior blocks and the last level in place of the ILU, such as `partial(superlu, droptol=0)`. |
| `device` | `None` | `"cuda"` factors and solves on an NVIDIA GPU, with cuDSS and dense LU as the default methods. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

In C++ mode the block extraction, the ILU factorizations, the action of
$K_l$ inside Arnoldi and the recursive solve run in compiled code. SciPy
computes the small Schur forms and $(I - H_l)^{-1}$.

<References :entries='["dillon-et-al-2018", "xu-et-al-2022"]' />
