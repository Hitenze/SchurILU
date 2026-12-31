# ILUT

ILUT drops entries by magnitude as the factorization proceeds. A
tolerance removes small entries, and a fill limit caps how many entries
each row of $L$ and $U$ keeps. Unlike ILU(0) and ILU(k), the sparsity
pattern is decided by the numerical values, not by the structure of $A$
alone.

[API reference](/reference/api/#ilut)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex |
| Fill control | Relative drop tolerance `droptol` and per-row limit `lfil` |
| Pivoting | None; tiny pivots are replaced (see [pivot handling](#pivot-handling)) |
| Partial factorization | Yes, with `nB` (see [partial ILU](/methods/partial-ilu/)) |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

ILUT is the default general-purpose choice. Start with it when ILU(0) is
too weak and you want to trade memory for fewer iterations with two
parameters. If the matrix has zero or very small diagonal entries, try
[ILUTP](/methods/ilutp/), which adds column pivoting, or a
[ddPQ](/orderings/ddpq/) ordering first.

## How it works

ILUT follows the row-oriented (IKJ) form of Gaussian elimination. Row $i$
is copied into a work vector $w$ and combined with the rows of $U$
computed so far. Two dropping rules keep it sparse. With the threshold
$\tau_i = \texttt{droptol}\cdot s_i$, where $s_i$ is the mean magnitude of
the stored entries of row $i$ of $A$ (or its 2-norm with `row_scale="l2"`):

1. every multiplier $w_k = w_k / u_{kk}$ updates the row, but an update
   $w_k u_{kj}$ smaller than $\tau_i$ that would create a new entry
   (column $j$ not yet in $w$) is not created, and
2. when the row is complete, small entries are dropped and only the `lfil`
   largest entries of the $L$ part and of the $U$ part are kept. An entry
   $u_{ij}$ is small when $\lvert u_{ij} \rvert < \tau_i$, and a multiplier
   when $\lvert w_k u_{kk} \rvert < \tau_i$, that is, when the entry was below
   $\tau_i$ before the division by the pivot. The diagonal is always kept.

```text
for i = 1, …, n
    w ← a(i, :)
    τ ← droptol · s(i)
    for k = 1, …, i−1 with w(k) ≠ 0, in increasing order
        w(k) ← w(k) / u(k, k)
        w ← w − w(k) · u(k, :)            # skip new fill smaller than τ
    drop w(k) with |w(k) · u(k, k)| < τ for k < i, and w(j) with |w(j)| < τ for j > i
    keep the lfil largest of w(1 : i−1) as l(i, :)
    keep u(i, i) and the lfil largest of w(i+1 : n) as u(i, :)
```

The result satisfies $A = LU - R$, where $R$ collects what was dropped.
The tolerance controls how much work the elimination does; the fill limit
bounds memory regardless of the tolerance.

SchurILU's details:

- **Row scale.** By default $s_i$ is the mean magnitude of the stored
  entries of row $i$ (`row_scale="mean"`). Explicit zeros count, and an
  empty row has scale zero. `row_scale="l2"` uses the 2-norm, as in the
  book excerpt below.
- **When to drop.** `drop_fill=True` drops small fill as it is created
  (rule 1 above). With `drop_fill=False`, small fill takes part in later
  updates and is filtered only at the end of the row. With
  `drop_row=False`, the threshold only screens new fill, as in hypre.
- **Lower entries.** By default (`drop_lower="coefficient"`) the final
  filter compares a lower entry with $\tau_i$ before the division by its
  pivot, as MATLAB's `ilu` does with column norms. Both sides then have the
  units of row $i$, so multiplying $A$ or one of its rows by a constant does
  not change which entries fall below the threshold.
  `drop_lower="multiplier"` drops $l_{ik}$ when
  $\lvert l_{ik} \rvert < \texttt{droptol}$, the threshold of SPARSKIT's
  `ilut`, ITSOL's `ilutD` and [ILUTP](/methods/ilutp/). Those skip a small
  multiplier before it updates the row; `ilut` drops it afterwards.
  Multiplying $A$ by a constant changes nothing with this rule either. The
  fill limit ranks the multipliers $l_{ik}$ with either rule.
- **Column scaling.** Both rules compare the entries of a row with their
  mean, so columns of very different size, such as unknowns in different
  units, weaken the factorization. Scale the columns first: with
  $D = \operatorname{diag}(1 / \max_i \lvert a_{ij} \rvert)$, solve
  $(AD)\,y = b$ and set $x = Dy$; see the
  [example](/methods/ilut/#columns-of-different-size).
- **Modified ILUT.** `modified=True` adds the dropped entries of each row
  to its diagonal, so that $LU$ preserves the row sums of $A$
  ([MILU](/methods/ilu0/#milu-0)).

## From the literature

ILUT was introduced by [Saad (1994)](/reference/bibliography/#saad-1994).
The book by the same author describes the motivation for numerical dropping:

> Incomplete factorizations which rely on the levels of fill are blind to
> numerical values because elements that are dropped depend only on the
> structure of A.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4, p. 321

and the role of the two parameters of ILUT($p$, $\tau$), where $p$ is
SchurILU's `lfil` and $\tau$ is `droptol`:

> Roughly speaking, p can be viewed as a parameter that helps control
> memory usage, while τ helps to reduce computational cost.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4.1, p. 322

## Usage

Factor once and pass the result to a Krylov solver as `M`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for droptol, lfil in [(1e-1, 5), (1e-2, 10), (1e-3, 20), (1e-4, 40)]:
    M = si.ilut(A, droptol=droptol, lfil=lfil)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill, steps = si.factor_nnz(M) / A.nnz, len(history)
    print(f"droptol={droptol:g}  lfil={lfil:2d}  fill={fill:.2f}  iterations={steps}")
```

<!-- output -->
```text
droptol=0.1  lfil= 5  fill=1.50  iterations=22
droptol=0.01  lfil=10  fill=2.88  iterations=16
droptol=0.001  lfil=20  fill=5.87  iterations=12
droptol=0.0001  lfil=40  fill=11.67  iterations=9
```

Each step (tolerance ÷10, `lfil` ×2) roughly doubles the stored entries
and saves fewer iterations than the previous step: the usual trade-off.
`factor_nnz(M) / A.nnz` is the fill ratio.

`M` is an [`ILUResult`](/reference/api/#iluresult). `M.solve(b)` (or
`M(b)`) applies $(LU)^{-1}$; `M.L` and `M.U` hold the strict triangles and
`M.D` the reciprocal pivots. For SciPy solvers use
`M.to_linear_operator()`.

### Columns of different size

Multiply the columns of a grid Laplacian by random numbers between $10^{-2}$
and $10^2$, then scale them to maximum 1:

```python
import numpy as np
import schurilu as si
from scipy.sparse import diags
from schurilu.utils import fd3d

rng = np.random.default_rng(0)
A = fd3d(60, 60)
b = rng.standard_normal(A.shape[0])
A_bad = A @ diags(10 ** rng.uniform(-2, 2, A.shape[0]))
D = diags(1 / abs(A_bad).max(axis=0).toarray().ravel())
for name, B in [("A", A), ("columns of different size", A_bad), ("scaled", A_bad @ D)]:
    history = []
    y, info = si.fgmres(B, b, M=si.ilut(B), tol=1e-8, restart=50, callback=history.append)
    print(f"{name:25s}  iterations={len(history)}")
x = D @ y  # solves A_bad x = b
```

<!-- output -->
```text
A                          iterations=25
columns of different size  iterations=96
scaled                     iterations=25
```

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Relative drop tolerance. One value, or `(B, E/F, S)` for partial ILU. |
| `lfil` | `100` | Entries kept per row of $L$ and of $U$, besides the diagonal. One value or three. |
| `nB` | `None` | Factor only the leading `nB` rows and columns; see [partial ILU](/methods/partial-ilu/). |
| `modified` | `False` | Add dropped entries to the diagonal. |
| `drop_fill` | `True` | Drop small fill as it is created. |
| `drop_row` | `True` | Filter the completed row by the threshold. |
| `row_scale` | `"mean"` | Row scale $s_i$: `"mean"` magnitude or `"l2"` norm. |
| `drop_lower` | `"coefficient"` | Compare a lower entry with the row threshold before division by the pivot, or the multiplier with `droptol` (`"multiplier"`). |
| `dtype` | input type | Working precision: `float32`, `float64`, `complex64` or `complex128`. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

With `droptol=0` and `lfil=A.shape[0]`, ILUT reproduces the LU
factorization without pivoting.

### Pivot handling

ILUT does not pivot. A pivot smaller than `max(tiny, eps * row_max)` in
magnitude is replaced by `(1e-4 + droptol) * row_mean`, bounded below by
that floor; nonzero pivots keep their sign or complex phase. An all-zero row
gets the pivot $0.03$ times the mean magnitude of the entries of $A$. The
factorization warns once when it replaces pivots, and
`M.n_pivot_replaced` and `M.first_pivot_replaced` report them.

<References :entries='["saad-1994", "saad-2003"]' />
