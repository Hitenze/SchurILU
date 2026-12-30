# ILUTP

ILUTP is [ILUT](/methods/ilut/) with column pivoting. After each row is
eliminated and dropped, a large entry right of the diagonal may be swapped
into the pivot position by exchanging two columns. This lets the
factorization proceed through zero or tiny diagonal entries that would
break ILUT. The factors approximate the column-permuted matrix
`A[:, M.perm]`, and `M.solve` undoes the permutation.

[API reference](/reference/api/#ilutp) ·
[`ILUTPResult`](/reference/api/#ilutpresult)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex; zero diagonal entries allowed |
| Fill control | `droptol` and `lfil`, each one value or a pair `(L, U)` |
| Pivoting | Column pivoting with threshold `permtol`, over columns right of the diagonal with `j - i < mband` |
| Partial factorization | No |
| Kernels | Python and C++ |
| License | LGPL-2.1-only (see [license](/reference/license/)) |

## When to use it

Use ILUTP when ILUT warns about replaced pivots, when its factors overflow,
or when FGMRES with ILUT stagnates on a matrix with small or zero diagonal
entries: matrices from saddle-point problems, circuit simulation, or any
matrix whose rows and columns were not ordered with the diagonal in mind.
A [ddPQ](/orderings/ddpq/) ordering is the other remedy: it permutes rows
and columns before the factorization, while ILUTP pivots during it. The
two combine, and ARMS uses ILUTP on its last level by default.

ILUTP has no `nB` and no modified variant. If the diagonal is safe, plain
[ILUT](/methods/ilut/) does the same work without the bookkeeping.

## How it works

ILUTP eliminates row $i$ much as ILUT does, with a work vector $w$, and
then looks for a better pivot among the entries of $w$ that survived
dropping. Let $\tau_L$ and $\tau_U$ be the two drop tolerances, $\mu_i$
the mean magnitude of the stored entries of row $i$ of $A$, and $\pi$ the
column permutation found so far:

```text
π ← (1, …, n)
for i = 1, …, n
    w ← row i of A, with its columns relabeled by π
    for k < i with w(k) ≠ 0, in increasing order
        w(k) ← w(k) / u(k, k)
        if |w(k)| ≤ τ_L: w(k) ← 0; continue
        w ← w − w(k) · u(k, :)
    l(i, :) ← the lfil_L largest of w(1 : i−1)
    drop w(j), j > i, with |w(j)| ≤ τ_U · μ_i;  keep the lfil_U largest
    j ← the kept entry of largest magnitude with j − i < mband
    if |w(j)| > |w(i)| and permtol · |w(j)| > |w(i)|:
        swap w(i) and w(j);  swap columns i and j in π
    u(i, i) ← w(i), replaced if zero;  u(i, i+1 : n) ← the kept w(j)
```

Rows of $U$ stay labeled by original columns during the factorization, and
$\pi$ translates them as later rows are loaded. At the end the result
satisfies

$$
A\,Q \approx L U, \qquad Q = I(:, \pi),
$$

so that `A[:, M.perm]` $\approx LU$. Applying the preconditioner solves
$LU z = b$ and then sets $x(\pi) = z$, which gives
$x \approx A^{-1} b$ in the original ordering.

SchurILU's conventions:

- **Two tolerances.** The $L$ test is absolute: a multiplier is dropped
  when $\lvert w_k \rvert \le \tau_L$. The $U$ test is relative to the row
  mean $\mu_i$ of the original matrix. ILUT, in contrast, scales both
  tests by the row.
- **Pivot candidates.** Only the largest kept entry within the band
  `j - i < mband` is tested, and it must beat the diagonal by the
  factor `1/permtol`. With `permtol=0.1`, a column is swapped only if its
  entry is more than ten times larger than the current pivot. `permtol=0`,
  `mband=0` or `mband=1` disables pivoting, and the default `mband=None`
  searches the whole remaining row.
- **Zero pivots.** A pivot that is still zero after the search, or so small
  that its reciprocal overflows, is replaced by $(10^{-4} + \tau_U)\,\mu_i$
  with the sign or phase of the old pivot. In an all-zero row it is $0.03$
  times the mean magnitude of the entries of $A$.
  `M.nzero_pivots` counts these replacements, and the routine warns.

## From the literature

ILUTP extends the ILUT algorithm of
[Saad (1994)](/reference/bibliography/#saad-1994). The book explains why
the pivoting is by columns:

> Because of the data structure used in ILUT, row pivoting is not
> practical. Instead, column pivoting can be implemented rather easily.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4.4, p. 328

and gives the test that SchurILU's `permtol` implements:

> A nondiagonal element $a_{ij}$ is candidate for a permutation only when
> tol × $\lvert a_{ij} \rvert$ > $\lvert a_{ii} \rvert$.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4.4, p. 329

The book restricts pivoting to diagonal blocks of a fixed size; SchurILU's
`mband` restricts it to a band of columns right of the diagonal instead.
The same section advises, for difficult matrices:

> Do not take a small value for permtol. Reasonable values are between 0.5
> and 0.01, with 0.5 being the best in many cases.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4.4, p. 329

## Usage

Shuffle the columns of a Laplacian, so that almost every diagonal entry is
zero, and factor it with and without pivoting:

```python
import warnings
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(24, 24)
n = A.shape[0]
A = A[:, np.random.default_rng(0).permutation(n)].tocsr()
print("zero diagonal entries:", np.count_nonzero(A.diagonal() == 0), "of", n)
b = np.random.default_rng(0).standard_normal(n)
for permtol, mband in [(0.0, None), (0.1, None), (0.5, None), (0.1, 50)]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zero pivots are replaced with a warning
        M = si.ilutp(A, droptol=1e-3, lfil=20, permtol=permtol, mband=mband)
    history = []
    try:
        x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, maxiter=300,
                            callback=history.append)
        result = f"iterations={len(history)}  info={info}"
    except ValueError:  # the preconditioner returned NaN or Inf
        result = "failed"
    print(f"permtol={permtol}  mband={mband}  swaps={M.npivots}  "
          f"zero pivots={M.nzero_pivots}  {result}")
```

<!-- output -->
```text
zero diagonal entries: 570 of 576
permtol=0.0  mband=None  swaps=0  zero pivots=454  failed
permtol=0.1  mband=None  swaps=552  zero pivots=0  iterations=6  info=0
permtol=0.5  mband=None  swaps=568  zero pivots=0  iterations=6  info=0
permtol=0.1  mband=50  swaps=191  zero pivots=370  iterations=300  info=300
```

Without pivoting, 454 zero pivots are replaced by small values, the
factors overflow to Inf and NaN (ILUTP warns), and FGMRES stops with a
`ValueError`. With pivoting, ILUTP finds a pivot for every row and FGMRES
converges in 6 iterations. Restricting the search to the 49 columns
right of the diagonal (`mband=50`) is not enough here, because the
shuffle scattered the large entries over the whole row; `info=300` means
FGMRES stopped at `maxiter`.

With no dropping and full fill, the factors reproduce the column-permuted
matrix exactly, and the preconditioner solves the original system:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(24, 24)
n = A.shape[0]
A = A[:, np.random.default_rng(0).permutation(n)].tocsr()
M = si.ilutp(A, droptol=0, lfil=n)
L, U = M.to_complete()
b = np.random.default_rng(0).standard_normal(n)
print(np.allclose((L @ U - A[:, M.perm]).toarray(), 0),
      np.allclose(A @ M(b), b))
```

<!-- output -->
```text
True True
```

`M` is an [`ILUTPResult`](/reference/api/#ilutpresult), a subclass of
[`ILUResult`](/reference/api/#iluresult) with these extra attributes:

| Attribute | Meaning |
| --- | --- |
| `perm` | Column permutation: the factors approximate `A[:, perm]` |
| `iperm` | Inverse of `perm` |
| `npivots` | Number of column swaps |
| `nzero_pivots` | Number of zero pivots replaced; also in `n_pivot_replaced` |

`M.solve(b)`, `M(b)` and `M.to_linear_operator()` work in the original
ordering. `M.L`, `M.U` and `M.D` hold the factors of the permuted matrix.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Drop tolerance; one value or a pair `(L, U)`. Absolute for multipliers, relative to the row mean for $U$. |
| `lfil` | `100` | Entries kept per row of $L$ and of $U$, besides the diagonal; one value or a pair `(L, U)`. |
| `permtol` | `0.1` | Swap when `permtol` times the candidate exceeds the diagonal in magnitude; `0` disables pivoting. |
| `mband` | `None` | Search only columns right of the diagonal with `j - i < mband`; `None` searches the whole row, `0` or `1` disables pivoting. |
| `dtype` | input type | Working precision: `float32`, `float64`, `complex64` or `complex128`. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

<References :entries='["saad-1994", "saad-2003"]' />
