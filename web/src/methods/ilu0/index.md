# ILU(0) and MILU(0)

ILU(0) is Gaussian elimination that is never allowed to create a new
nonzero. The factors $L$ and $U$ together have the sparsity pattern of
$A$, so the preconditioner costs no more memory than the matrix. The
modified variant, MILU(0), adds what it discards to the diagonal so that
$LU$ keeps the row sums of $A$.

[API reference](/reference/api/#ilu0)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex |
| Fill control | None: $L + U$ has the pattern of $A$ plus the diagonal |
| Pivoting | None; tiny pivots are replaced (see [pivot handling](#pivot-handling)) |
| Variants | Modified ILU(0) with `modified=True` |
| Partial factorization | Yes, with `nB` (see [partial ILU](/methods/partial-ilu/)) |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

ILU(0) is the cheapest ILU: one pass over the matrix, no parameters, and a
factor that fits exactly in the storage of $A$. It works well on
diagonally dominant matrices and M-matrices, such as discretized diffusion
problems, and it is a good first preconditioner to try. In a
[two-level method](/methods/partial-ilu/), partial ILU(0) keeps the Schur
complement on the pattern of the trailing block of $A$.

When ILU(0) converges too slowly, allow fill: by structure with
[ILU(k)](/methods/iluk/) or by value with [ILUT](/methods/ilut/). Try
MILU(0) on elliptic problems with smooth solutions, where preserving
constant vectors often pays off; on other problems it is usually no better
than plain ILU(0).

## How it works

Let $\mathrm{NZ}(A)$ be the set of positions $(i, j)$ where $A$ stores an
entry. ILU(0) looks for a unit lower triangular $L$ and an upper triangular
$U$, both supported on $\mathrm{NZ}(A)$, such that

$$
(LU)_{ij} = a_{ij} \quad \text{for all } (i, j) \in \mathrm{NZ}(A).
$$

Entries of $LU$ outside $\mathrm{NZ}(A)$ are not constrained. SchurILU
computes the standard factors with the row-oriented (IKJ) form of Gaussian
elimination: row $i$ is copied into a work vector $w$, eliminated against
the rows of $U$ computed so far, and any update that would land outside
the pattern of row $i$ is skipped. Let $P_i$ be the stored columns of row
$i$, plus $i$ itself:

```text
for i = 1, …, n
    w ← a(i, :);  s ← 0               # P_i: stored columns of row i, and i
    for k ∈ P_i with k < i, in increasing order
        w(k) ← w(k) / u(k, k)
        for j > k with u(k, j) ≠ 0
            if j ∈ P_i: w(j) ← w(j) − w(k) · u(k, j)
            else:       s ← s − w(k) · u(k, j)      # dropped fill
    if modified: w(i) ← w(i) + s
    l(i, 1 : i−1) ← w(1 : i−1);  u(i, i : n) ← w(i : n)
```

The result satisfies $A = LU - R$, where $R$ is zero on
$\mathrm{NZ}(A)$ and holds the dropped fill elsewhere. For a 5-point
Laplacian, the product of the lower and upper parts creates two extra
diagonals, and ILU(0) discards exactly those.

A missing diagonal entry is added to the pattern as an explicit zero, so
every row has a pivot. SchurILU stores the factor as in all its ILU
routines: `M.L` is the strict lower part of $L$ (its unit diagonal is
implicit), `M.U` is the strict upper part of $U$, and `M.D` holds the
reciprocal pivots $1/u_{ii}$.

## MILU(0)

With `modified=True`, the fill that ILU(0) would drop is summed per row and
added to the pivot (the `s` in the pseudocode). Row $i$ of the remainder
$R$ then sums to zero, and therefore

$$
LU\,e = A\,e, \qquad e = (1, 1, \dots, 1)^T.
$$

For a discretized elliptic operator, $e$ is the discrete constant function,
the smoothest mode. Preserving it is what makes MILU attractive for these
problems. The same
compensation is available for [ILU(k)](/methods/iluk/) and
[ILUT](/methods/ilut/) through their `modified` argument. In a partial
factorization the dropped fill of the Schur complement rows is added to
the diagonal of $S$.

The price is robustness. Compensation can make pivots small or even zero,
for example on rows whose entries sum to zero. MILU(0) therefore uses a
gentler pivot rule than ILU(0); see [pivot handling](#pivot-handling).

## From the literature

ILU(0) and its symmetric counterpart, incomplete Cholesky, go back to
[Meijerink and van der Vorst (1977)](/reference/bibliography/#meijerink-van-der-vorst-1977),
and the modified variant to
[Gustafsson (1978)](/reference/bibliography/#gustafsson-1978). Saad's book
states the defining property of ILU(0):

> Any pair of matrices L (unit lower triangular) and U (upper triangular)
> so that the elements of A−LU are zero in the locations of NZ(A).
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.2, p. 307

and explains why diagonal compensation suits PDE problems, where $e$ is
the vector of all ones:

> This establishes that Ae = LUe. As a result, this strategy guarantees
> that the row sums of A are equal to those of LU. For PDEs, the vector of
> all ones represents the discretization of a constant function.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.5, p. 320

## Usage

Factor a 2-D Laplacian with both variants and compare the row sums of $LU$
with those of $A$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(32, 32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
e = np.ones(A.shape[0])
for modified in (False, True):
    M = si.ilu0(A, modified=modified)
    L, U = M.to_complete()
    rowsum_error = np.abs(A @ e - L @ (U @ e)).max()
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"modified={modified!s:5}  fill={fill:.2f}  "
          f"row-sum error={rowsum_error:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
modified=False  fill=1.00  row-sum error=0.59  iterations=37
modified=True   fill=1.00  row-sum error=0.00  iterations=24
```

Both factors store exactly as many entries as $A$ (a fill ratio of 1).
MILU(0) reproduces the row sums to rounding error and saves about a third
of the iterations on this problem.

`M` is an [`ILUResult`](/reference/api/#iluresult). `M.solve(b)` (or
`M(b)`) applies $(LU)^{-1}$, `M.to_complete()` returns $L$ and $U$ with
their diagonals, and `M.to_linear_operator()` wraps the solve for SciPy.
With `nB`, ILU(0) eliminates only the leading block and returns the Schur
complement with the pattern of the trailing block; see
[partial ILU](/methods/partial-ilu/).

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `nB` | `None` | Factor only the leading `nB` rows and columns; `None` factors the whole matrix. |
| `modified` | `False` | Add the dropped fill of each row to its pivot (MILU). |
| `dtype` | input type | Working precision: `float32`, `float64`, `complex64` or `complex128`. Integer and boolean input uses `float64`. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

### Pivot handling

ILU(0) does not pivot. When a pivot $u_{ii}$ is smaller in magnitude than
the floor $\max(\text{tiny}, \varepsilon \cdot m_i)$, where $m_i$ is the
largest magnitude stored in row $i$ of $A$ and $\varepsilon$ the machine
epsilon of the working precision, it is replaced:

- **ILU(0)** uses $10^{-4}$ times the mean magnitude of the stored entries
  of row $i$, bounded below by the floor.
- **MILU(0)** raises the pivot only to the floor, so that the row sums stay
  as close as possible to those of $A$.

In an all-zero row, $m_i$ is the mean magnitude of the entries of $A$, and
ILU(0) uses $0.03$ times this mean. A nonzero pivot keeps its sign or complex phase; an exact zero becomes a
positive real number. The factorization warns once and records the count
and the first affected row (zero-based, `-1` if none):

```python
import numpy as np
import schurilu as si

A = np.array([[0.0, 2.0, 0.0],
              [1.0, 4.0, 1.0],
              [0.0, 1.0, 4.0]])
for modified in (False, True):
    M = si.ilu0(A, modified=modified)  # RuntimeWarning: replaced 1 pivot
    print(f"modified={modified!s:5}  replaced={M.n_pivot_replaced}  "
          f"first row={M.first_pivot_replaced}  pivot={1 / M.D[0]:.1e}")
```

<!-- output -->
```text
modified=False  replaced=1  first row=0  pivot=2.0e-04
modified=True   replaced=1  first row=0  pivot=4.4e-16
```

The mean magnitude of row 0 is 2, so ILU(0) uses $2 \cdot 10^{-4}$, while
MILU(0) uses the floor $2\varepsilon$. A pivot that small produces huge
entries in later rows, which is why a zero diagonal calls for a different
method: [ILUTP](/methods/ilutp/) pivots, and a [ddPQ](/orderings/ddpq/)
ordering moves large entries to the diagonal first.

<References :entries='["saad-2003", "meijerink-van-der-vorst-1977", "gustafsson-1978"]' />
