# ARMS

ARMS, the algebraic recursive multilevel solver, is a multilevel block
ILU. At each level it reorders the matrix so that a leading block $B$ is
easy to factor, factors $B$ incompletely and forms a sparse approximate
Schur complement for the remaining unknowns. The Schur complement is
reduced again in the same way, and the last one is factored by a
single-level method: ILUT, ILUTP or SuperLU. The preconditioner is applied by one sweep down the
levels and one sweep back up.

[API reference](/reference/api/#arms)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex; ITSOL needs a nonzero entry in every row |
| Variants | `variant="itsol"` (default, after ITSOL 2.0 arms2) and `variant="armsc"` (after Saad's MATLAB armsC) |
| Ordering per level | [ddPQ](/orderings/ddpq/), which selects diagonally dominant rows for $B$ |
| Fill control | ITSOL: seven drop tolerances and fill limits. armsC: partial ILUT with `(B, E/F, S)` values |
| Last level | ITSOL: ILUTP or ILUT. armsC: SuperLU, with fallbacks, or ILUT |
| Kernels | Python and C++ |
| License | LGPL-2.1-only (see [license](/reference/license/)) |

SchurILU's ARMS is an independent implementation of the published
algorithm. The variant names say which reference code its conventions
follow.

## When to use it

Try ARMS when a single-level ILU needs a lot of fill, or meets tiny
pivots, on a matrix that is not diagonally dominant. The ddPQ ordering
puts the most diagonally dominant rows into the block that is eliminated
first and leaves the others for later levels, where they form a much
smaller matrix. That last matrix can be factored accurately at low cost,
with tight tolerances or a sparse direct solver (armsC uses SuperLU by
default).

For a two-level method with one reduction and your own Schur complement
solver, see [partial ILU](/methods/partial-ilu/). For indefinite problems
where a low-rank correction helps, see [GeMSLR](/methods/gemslr/).

## How it works

Write $A_1 = A$. At level $l$ ARMS scales the current matrix $A_l$ by
diagonal matrices $D_l^r$ (rows) and $D_l^c$ (columns), then finds a row
permutation $P_l$ and a column permutation $Q_l$ with ddPQ and splits

$$
P_l D_l^r A_l D_l^c Q_l^T =
\begin{pmatrix} B_l & F_l \\ E_l & C_l \end{pmatrix}.
$$

$B_l$ holds the $n_B$ rows that ddPQ accepted; their largest entries are
placed on the diagonal. With an incomplete factorization $B_l \approx L_l U_l$
the block factorization is

$$
\begin{pmatrix} B_l & F_l \\ E_l & C_l \end{pmatrix}
\approx
\begin{pmatrix} L_l & 0 \\ E_l U_l^{-1} & I \end{pmatrix}
\begin{pmatrix} I & 0 \\ 0 & A_{l+1} \end{pmatrix}
\begin{pmatrix} U_l & L_l^{-1} F_l \\ 0 & I \end{pmatrix},
\qquad
A_{l+1} \approx C_l - (E_l U_l^{-1})(L_l^{-1} F_l).
$$

Dropping keeps $L_l$, $U_l$, $G_l = E_l U_l^{-1}$, $W_l = L_l^{-1} F_l$ and
$A_{l+1}$ sparse. The recursion continues on $A_{l+1}$ until `nlev`
reductions are done, the matrix is small, or ddPQ accepts no rows or all
rows. With $t$ the number of reductions performed (`M.nlev`), the last
matrix $A_{t+1}$ is factored by a standalone method.

```text
A(1) ← A
for l = 1, …, nlev
    stop if A(l) is small, or ddPQ accepts no rows or every row
    scale A(l), reorder it by ddPQ, and split it into B, F, E, C
    for each row of B:   ILU row of L, U;   row of W = L⁻¹F
    for each row of E:   row of G = E U⁻¹;  row of S = C − G W
    drop small entries of L, U, W, G and S
    store L, U and the couplings;  A(l+1) ← S
factor the last A(t+1) by ILUTP, ILUT or SuperLU
```

Applying the preconditioner to $b$ follows the factorization: a forward
sweep restricts the right-hand side to each coarser level, the last level
is solved, and a backward sweep adds the $B$ components back.

```text
b(1) ← b
for l = 1, …, t                          # down
    (f, g) ← P(l) Dr(l) b(l)
    y(l) ← L(l)⁻¹ f
    b(l+1) ← g − E(l) U(l)⁻¹ y(l)
x(t+1) ← (last factors)⁻¹ b(t+1)
for l = t, …, 1                          # up
    x_B ← U(l)⁻¹ (y(l) − L(l)⁻¹ F(l) x(l+1))
    x(l) ← Dc(l) Q(l)ᵀ (x_B, x(l+1))
return x(1)
```

The two variants differ in what they store and how they drop:

- **ITSOL** (`variant="itsol"`). With `scale=True` the rows and then the
  columns are scaled to unit 1-norm at every level, including the last.
  $G_l$ and $W_l$ are used only to form $A_{l+1}$ and are then discarded;
  the level keeps the scaled, permuted $E_l$ and $F_l$, and the solve
  applies $E_l U_l^{-1}$ and $L_l^{-1} F_l$ through triangular solves, as
  in the book excerpt below. Reduction stops once the current matrix has
  at most `bsize` rows. The last matrix is reordered by ddPQ with
  threshold zero (`last_ordering=True`) and factored by ILUTP.
- **armsC** (`variant="armsc"`). No scaling. Each level runs
  [partial ILUT](/methods/partial-ilu/) on $P_l A_l Q_l^T$, which returns
  $L_l$, $U_l$, the dropped $G_l$ and $W_l$, and $A_{l+1}$. The solve uses
  the stored $G_l$ and $W_l$ directly. Reduction also stops when $n_B$ is
  below `min_block`. The last matrix goes to SuperLU's incomplete LU.

### ITSOL drop rules

The seven entries of `droptol` ($\tau_1, \dots, \tau_7$) and `lfil`
apply, in order, to $L$, $U$, $W = L^{-1}F$, $G = EU^{-1}$, the Schur
complement and the last level's $L$ and $U$. They act on the scaled
matrix and differ from [ILUT's](/methods/ilut/) row-norm threshold:

- a multiplier $l_{ij}$ with $|l_{ij}| \le \tau_1$ is skipped: it neither
  updates the row nor is stored (likewise $g_{ij}$ with $\tau_4$, and the
  last level's multipliers with $\tau_6$);
- an entry of row $i$ of $U$ or $W$ is dropped when it is at most
  $\tau_2 |u_{ii}|$ or $\tau_3 |u_{ii}|$;
- an entry of row $i$ of the Schur complement $S$ is dropped when it is at
  most $\tau_5\, m_i^2 / (\lVert s_i \rVert_1\, k_i)$, where $m_i$ is the
  largest magnitude in the row and $k_i$ its number of entries. An
  all-zero row gets a diagonal entry: 1, or with `scale=False` the mean
  magnitude of the row before the elimination;
- in the last level, an entry of $U$ is dropped when it is at most
  $\tau_7$ times the mean magnitude of the row (with pivoting) or
  $\tau_7 |u_{ii}|$ (without).

After dropping, each row keeps its `lfil` largest entries. The second,
fifth and seventh limits (for $U$, the Schur complement and the last $U$)
count the diagonal, so they must be at least one. With `last_pivot=True`
the last level swaps the diagonal with the largest remaining entry
$u_{ij}$ of the row when `permtol` $\cdot |u_{ij}| > |u_{ii}|$.

A pivot that is zero, or so small that its reciprocal overflows, is replaced
by $(10^{-4} + \tau_7)$ times the row's mean magnitude in the last level. In
$B$ the new pivot is $10^{-4} + \tau_2$ when the rows are scaled, and
$(10^{-4} + \tau_2)$ times the row's mean magnitude with `scale=False`.
If the elimination cancels a row of a Schur complement up to rounding errors, or
the drop rule empties it, the row gets the diagonal entry 1 when the rows are
scaled, and otherwise its mean magnitude before the elimination.
`arms` warns about replaced pivots, and `M.n_pivot_replaced` counts them over
all levels.

## From the literature

ARMS was introduced by Saad and Suchomel
([2002](/reference/bibliography/#saad-suchomel-2002)); the ddPQ ordering
for diagonal dominance comes from
[Saad (2005)](/reference/bibliography/#saad-2005). Saad's book presents
ARMS as a block analogue of algebraic multigrid. It defines the blocks
that ARMS eliminates first:

> A group-independent set is a collection of subsets of unknowns such that
> there is no coupling between unknowns of any two different groups.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 462

and states the recursion:

> In ARMS, the block factorization (13.76) is repeated recursively on the
> Schur complement S which is kept sparse by dropping small elements.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 463

The ITSOL variant follows the storage choice described next. armsC does
not: it keeps $G_l$ and $W_l$.

> Once $A_{l+1}$ is available, $W_l$ and $G_l$ are discarded to save
> storage. Subsequent operations with $L_l^{-1}F_l$ and $E_lU_l^{-1}$ are
> performed using $U_l$, $L_l$ and the blocks $E_l$ and $F_l$.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 463

In SchurILU the group-independent set is replaced by the ddPQ block, as
in Saad (2005). $B$ need not be block diagonal. Instead ddPQ picks rows
whose largest entry is large relative to the rest of the row and moves
that entry to the diagonal.

## Usage

Build the preconditioner once and pass it to a Krylov solver as `M`. The
result records the size of every level:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.arms(A)
print(M.variant, M.nlev, M.last_solver)
for lv in M.levels:
    print(f"level: {lv.n} rows, B block {lv.nB}, Schur complement {lv.n - lv.nB}")
print(f"last block: {M.last.n} rows")
history = []
x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
print(f"fill={si.factor_nnz(M) / A.nnz:.2f}  iterations={len(history)}  info={info}")
```

<!-- output -->
```text
itsol 3 ilutp
level: 8000 rows, B block 7407, Schur complement 593
level: 593 rows, B block 303, Schur complement 290
level: 290 rows, B block 209, Schur complement 81
last block: 81 rows
fill=5.70  iterations=12  info=0
```

Three reductions shrink the problem from 8000 to 81 unknowns. A fourth
is not made because ddPQ accepts all 81 remaining rows, which would leave
no Schur complement. `M.nlev` counts the reductions actually performed,
not the requested maximum (`nlev=10` here). Since `nlev` counts
reductions, `nlev=0` is valid; [GeMSLR](/methods/gemslr/)'s `nlev`
counts levels, including the last, and is at least 1.

The default ITSOL tolerances are tight on the last level ($4 \cdot 10^{-6}$)
because that matrix is expected to be small. With fewer reductions the
last level is larger and stores far more:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for nlev in (0, 1, 2, 3):
    M = si.arms(A, nlev)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"nlev={nlev}  last block={M.last.n:4d}  fill={fill:5.2f}"
          f"  iterations={len(history)}")
```

<!-- output -->
```text
nlev=0  last block=8000  fill=50.75  iterations=6
nlev=1  last block= 593  fill= 6.14  iterations=12
nlev=2  last block= 290  fill= 5.84  iterations=12
nlev=3  last block=  81  fill= 5.70  iterations=12
```

With `nlev=0` ARMS is a single ILUTP with the last-level parameters. If
you limit the levels, loosen `droptol` or `lfil` for the last level too.

### armsC

The armsC variant takes its ddPQ threshold from `tol_ind`. On this
Laplacian every interior row has the same dominance ratio, and with the
default `tol_ind=0.2` ddPQ accepts every row. That leaves no Schur
complement, so armsC does no reduction and factors the whole matrix with
incomplete SuperLU. A higher threshold keeps only the boundary rows, which
have fewer neighbours, in $B$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for tol_ind in (0.2, 0.8):
    M = si.arms(A, variant="armsc", tol_ind=tol_ind)
    sizes = [lv.nB for lv in M.levels]
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"tol_ind={tol_ind}  B blocks={sizes}  last={M.last.n} ({M.last_solver})"
          f"  fill={fill:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
tol_ind=0.2  B blocks=[]  last=8000 (spilu)  fill=9.81  iterations=7
tol_ind=0.8  B blocks=[2168]  last=5832 (spilu)  fill=8.22  iterations=8
```

Check `M.levels` after building an armsC preconditioner to see whether
any reduction took place. `M.last_solver` reports the method used on the
last level: `"spilu"`, `"splu"` (complete LU after incomplete SuperLU
failed) or `"ilut"`. Both fallbacks emit a `RuntimeWarning`. Complex
SuperLU factorizations on the last level run in a separate process with a
60-second timeout per attempt.

### Result object

`arms` returns an [`ARMSResult`](/reference/api/#armsresult).
`M.solve(b)` (or `M(b)`) applies the preconditioner; it accepts `(n,)`
and `(n, k)` arrays and keeps the shape. `M.to_linear_operator()` wraps it
for SciPy. Other attributes:

| Attribute | Meaning |
| --- | --- |
| `variant`, `params` | The variant and the expanded parameters actually used (seven-tuples or triples). |
| `nlev`, `levels` | Number of reductions and the per-level objects. ITSOL levels have `n`, `nB`, `L`, `U`, `E`, `F`, the scalings `D1`, `D2` and the orderings `p`, `q`. |
| `last`, `last_solver` | The last-level factor and the name of its method. |
| `nnz`, `dtype`, `backend` | Stored entries, working type and kernels. |

[`factor_nnz(M)`](/reference/api/#factor_nnz) counts the factors and
couplings of all levels plus the last factor, so
`factor_nnz(M) / A.nnz` compares with the other methods.

### Parameters

Pass every option after `nlev` by keyword. Common to both variants:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `nlev` | `10` (ITSOL), `4` (armsC) | Maximum number of reductions. |
| `droptol` | see below | Drop tolerances, scalar or one value per part. |
| `lfil` | see below | Fill limits, scalar or one value per part. |
| `variant` | `"itsol"` | `"itsol"` or `"armsc"`. |
| `pq_scan` | `"c"` (ITSOL), `"matlab"` (armsC) | Column scan order inside ddPQ; see [ddPQ](/orderings/ddpq/). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and for armsC the ILU factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

ITSOL options:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `(1.6e-3,) * 4 + (4e-6,) * 3` | Seven tolerances for L, U, L⁻¹F, EU⁻¹, Schur, last L, last U. A scalar sets all seven. |
| `lfil` | `50 * max(nnz(A) // n, 1)` | Seven fill limits in the same order (explicit zeros are removed first). |
| `tol_dd` | `0.7` | ddPQ threshold, in `[0, 1]`. Higher values accept fewer rows into $B$. |
| `bsize` | `30` | Stop reducing once the current matrix has at most this many rows. |
| `scale` | `True` | Scale rows, then columns, to unit 1-norm at every level. |
| `last_ordering` | `True` | Reorder the last matrix by ddPQ before factoring it. |
| `last_pivot` | `True` | ILUTP on the last level; `False` uses ILUT. |
| `permtol` | `0.99` | Pivoting threshold on the last level, in `(0, 1]`. |
| `dtype` | input type | Working precision: `float32`, `float64`, `complex64` or `complex128`. |

armsC options:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Partial ILUT tolerance; scalar or `(B, E/F, S)`. |
| `lfil` | `100` | Partial ILUT fill limit; scalar or `(B, E/F, S)`. |
| `tol_ind` | `0.2` | ddPQ threshold, in `[0, 1]`. |
| `min_block` | `0` | Stop when ddPQ accepts fewer rows than this. |
| `drop_fill` | `False` | Passed to ILUT at every level and on the last level. |
| `last` | `"superlu"` | `"superlu"` (incomplete, then complete LU, then ILUT) or `"ilut"`. |
| `droptol_last` | `1e-3` | Last-level tolerance. `0` starts with complete LU. |
| `lfil_last` | `100` | Fill limit for last-level ILUT. |

With `last="ilut"`, `drop_fill=True` makes the setup much cheaper, because
small fill no longer takes part in later updates. Mean setup time in the C++
backend with one thread, and FGMRES iterations to $10^{-8}$:

| Matrix ($n = 8000$) | `drop_fill=False` | `drop_fill=True` |
| --- | --- | --- |
| 3-D Laplacian | 0.130 s, 9 iterations | 0.025 s, 11 iterations |
| 3-D convection-diffusion | 0.055 s, 7 iterations | 0.010 s, 7 iterations |

armsC works in at least double precision. The ITSOL variant needs every
row of $A$ to have a nonzero entry and raises `ValueError` otherwise. In
C++ mode the ITSOL setup runs entirely in compiled code; the armsC level
loop calls the compiled ddPQ, permutation and partial ILUT kernels. Both
variants apply the preconditioner in C++ when the factor's backend is
`"cpp"`.

For a full-fill check of armsC, set the limits of both the reductions and
the last level: with `n = A.shape[0]`, use `arms(A, variant="armsc",
droptol=0, lfil=n, last="ilut", droptol_last=0, lfil_last=n)`.

<References :entries='["saad-suchomel-2002", "saad-2005", "saad-2003"]' />
