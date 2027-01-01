# Crout ILU (ILUC)

Crout ILU computes, at step $k$, row $k$ of $U$ and column $k$ of $L$
together, from the rows of $U$ and columns of $L$ computed so far. $L$ is
built by columns and $U$ by rows, so both factors are dropped in the same
way, and the data structure gives cheap access to the information needed
for dropping rules based on estimates of $\|L^{-1}\|$ and $\|U^{-1}\|$.

[API reference](/reference/api/#iluc)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex |
| Fill control | Drop tolerance `droptol`, drop rule `drop`, and at most `lfil` entries per column of $L$ and row of $U$ |
| Pivoting | None; zero and tiny pivots are replaced |
| Partial factorization | No |
| Working precision | Always double (`float64` or `complex128`); factors are returned in `dtype` |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

ILUC is an alternative to [ILUT](/methods/ilut/) with the same kind of
parameters. Prefer it when:

- you want $L$ and $U$ to be treated symmetrically, for instance on
  matrices with a symmetric pattern, since ILUT limits rows of $L$ while
  ILUC limits its columns;
- ILUT with a plain tolerance gives an unstable factor, and you want to try
  the inverse-based rules `drop=2`, `3` or `4`, which keep entries that
  would perturb $L^{-1}$ or $U^{-1}$ strongly; or
- you need thresholds relative to the original row and column norms,
  with `drop="matlab"`.

ILUC has no pivoting, no `nB` and no modified variant. For zero or tiny
diagonal entries, use [ILUTP](/methods/ilutp/) or a [ddPQ](/orderings/ddpq/)
ordering first.

## How it works

At step $k$, the Crout form of Gaussian elimination applies all earlier
updates to row $k$ right of the diagonal and to column $k$ below it:

$$
z_j = a_{kj} - \sum_{i < k} l_{ki} u_{ij} \quad (j > k), \qquad
w_m = a_{mk} - \sum_{i < k} l_{mi} u_{ik} \quad (m > k).
$$

After dropping, $z$ becomes row $k$ of $U$ and $w / d_k$ becomes column
$k$ of $L$, where $d_k$ is the pivot. SchurILU keeps a running copy of the
whole diagonal: once row and column $k$ are final, every later pivot
$d_m$ with $l_{mk} \ne 0$ and $u_{km} \ne 0$ is updated.

```text
d ← diag(A)
for k = 1, …, n
    z ← a(k, k+1 : n) − Σ_{i < k, l(k,i) ≠ 0} l(k, i) · u(i, k+1 : n)
    w ← a(k+1 : n, k) − Σ_{i < k, u(i,k) ≠ 0} u(i, k) · l(k+1 : n, i)
    if d(k) = 0: replace d(k)
    t_U, t_L ← thresholds of rule `drop`
    keep the entries of z above t_U, at most the lfil largest
    keep the entries of w above t_L, at most the lfil largest
    u(k, k+1 : n) ← z;   l(k+1 : n, k) ← w / d(k)
    for m > k with l(m, k) ≠ 0 and u(k, m) ≠ 0: d(m) ← d(m) − l(m, k) · u(k, m)
```

Lines 3 and 4 need row $k$ of $L$, which is stored by columns, and column
$k$ of $U$, which is stored by rows. Linked lists threaded through the
factors find these entries without searching, which is the main
implementation idea of ILUC.

### Drop rules

Let $\tau$ be `droptol` and $d_k$ the pivot. Each rule sets a threshold
$t_U$ for the entries $z_j$ of the $U$ row and $t_L$ for the entries $w_m$
of the $L$ column, compared before the division by $d_k$:

- **`drop=0` or `"itsol"`** (default), relative to the pivot:
  $t_U = t_L = 0.9\,\tau\,\lvert d_k \rvert$. For $L$ this is the same as
  dropping $l_{mk}$ when $\lvert l_{mk} \rvert \le 0.9\,\tau$.
- **`drop=1`**, relative to the mean magnitude of the working row or
  column, pivot included:

  $$
  t_U = 0.9\,\tau\,\frac{\lvert d_k \rvert + \sum_j \lvert z_j \rvert}{1 + \operatorname{nnz}(z)},
  $$

  and the same formula with $w$ for $t_L$.
- **`drop=2`, `3`, `4`**, inverse-based:

  $$
  t_L = \tau \lvert d_k \rvert \left(0.1 + \frac{0.9}{\max(1, \lvert \xi_k \rvert)}\right),
  \qquad
  t_U = \tau \lvert d_k \rvert \left(0.1 + \frac{0.9}{\max(1, \lvert \eta_k \rvert)}\right).
  $$

  Here $\xi_k$ is component $k$ of $L^{-1} b$ and $\eta_k$ component $k$
  of $\bar U^{-T} c$, where $\bar U$ is the unit upper triangular factor of
  $A \approx L D \bar U$. Both are computed step by step as the factors are built,
  and estimate $\lVert e_k^T L^{-1} \rVert_\infty$ and the norm of column
  $k$ of $\bar U^{-1}$. The rules differ in the vectors $b$ and $c$ of
  $\pm 1$ entries: rule 2 uses all ones; rule 3 picks the sign at step $k$
  that makes $\lvert \xi_k \rvert$ (or $\lvert \eta_k \rvert$) largest;
  rule 4 picks the sign that makes the updated partial sums of the later
  components largest. ITSOL's ILUTC takes $\eta_k$ from $D \bar U$ and leaves
  $\lvert d_k \rvert$ out of $t_U$, so its threshold depends on the units of
  $A$.
- **`drop="matlab"`**, relative to the original matrix:
  $t_U = \tau \lVert A(k, :) \rVert_2$ and $t_L = \tau \lVert A(:, k) \rVert_2$.

Rules 0 to 4 drop entries at or below the threshold; `"matlab"` drops
entries strictly below it. After the threshold, at most `lfil` entries
are kept in each row of $U$ and each column of $L$, the largest in
magnitude, with ties going to the smaller index. The diagonal is always
kept and not counted. `lfil=None` removes the limit. The rules also apply
the earlier rows in different orders (increasing index for `"matlab"`),
which affects only rounding.

SchurILU differs from the paper in a few details. The paper's standard
rule compares entries to the norm of the current row or column; SchurILU
offers pivot-relative (0), mean-relative (1) and original-norm
(`"matlab"`) variants instead. The inverse-based thresholds blend 10% of
the pivot-relative threshold with 90% of the inverse-based one. Rule 4
ranks the two sign choices by the sum of the updated partial sums only;
the paper's weight also adds $\lvert \xi_k \rvert$. The paper's diagonal
compensation (its §4) is not implemented.

### Pivots, patterns and precision

- **Zero and tiny pivots.** A pivot $d_k$ is replaced in four cases, with
  $\epsilon$ the machine precision of `dtype`:
  - it is zero;
  - its reciprocal overflows (below about $5.6 \cdot 10^{-309}$ in double and
    $2.9 \cdot 10^{-39}$ in single precision);
  - $|d_k| < 16 \cdot 2.2 \cdot 10^{-16}\,(|a_{kk}| + \sum_i |l_{ki} u_{ik}|)$. The pivot can
    then be the rounding error of a zero;
  - elimination with it would bury the entries of $A$ in a later row $i$ and
    in a later column $j$ under rounding errors:
    $\epsilon\,|w_i| \max|z| / |d_k| > \max_c |a_{ic}|$ and
    $\epsilon\,|z_j| \max|w| / |d_k| > \max_r |a_{rj}|$.

  Other small pivots stay, also in badly scaled matrices. The new magnitude is
  $(10^{-4} + \tau)$ ($10^{-4}$ in the last case) times the sum of the magnitudes of the original
  entries right of and below the diagonal, divided by the number of
  entries in $z$ and $w$ before dropping, and at least that bound on the
  rounding error and the smallest normal number. If those entries are all zero, it is
  $0.03$ times the mean magnitude of the other entries of row and column
  $k$ of $A$, or of all entries of $A$ if these are zero too and the pivot is exactly zero. Of
  the two signs the new pivot takes the one with which more of the later pivots
  grow instead of cancelling. The routine warns, and
  replacements are counted in
  `M.n_pivot_replaced` and `M.first_pivot_replaced`.
- **`symmetrize_pattern=True`** stores an explicit zero at $(j, i)$ for
  every stored $(i, j)$ before factoring. The values are unchanged, but the
  zeros enlarge the working patterns: they count in the mean of rule 1 and
  in the zero-pivot size, and with `drop="matlab"` and `droptol=0` they are
  kept as stored zeros.
- **Precision.** ILUC always factors in double precision and converts
  the factors to `dtype` (by default the type of `A`). A `float32` matrix
  therefore gets `float32` factors computed in `float64`.

## From the literature

ILUC was introduced by
[Li, Saad and Chow (2003)](/reference/bibliography/#li-saad-chow-2003).
Their abstract states the defining step:

> At step k of the elimination, the k-th row of U and the k-th column of L
> are computed using previously computed rows of U and columns of L.
>
> — [Li, Saad and Chow (2003)](/reference/bibliography/#li-saad-chow-2003), abstract, preprint p. 1

The inverse-based rules approximate this criterion, where the norm is
estimated with a condition-number estimator:

> The guiding criterion is to drop an entry $l_{jk}$ at step k when it
> satisfies $\lvert l_{jk} \rvert \, \lVert e_k^T L^{-1} \rVert \le \epsilon$ where $e_k$ denotes
> the k-th unit vector, and $\epsilon$ is the ILU drop tolerance.
>
> — [Li, Saad and Chow (2003)](/reference/bibliography/#li-saad-chow-2003), §3.2, preprint p. 6

On the fill limit, the authors report:

> It is often observed that it is more effective to use a drop tolerance
> only, rather than to force a limited fill-in.
>
> — [Li, Saad and Chow (2003)](/reference/bibliography/#li-saad-chow-2003), §3.1, preprint p. 6

The same algorithm appears in
[Saad (2003)](/reference/bibliography/#saad-2003), §10.4.6.

## Usage

Compare the drop rules on a slightly indefinite Laplacian, with no fill
limit:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(30, 30, shift=0.05)
b = np.random.default_rng(0).standard_normal(A.shape[0])
runs = [(0, 1e-2), (1, 1e-2), (2, 1e-2), (3, 1e-2), (4, 1e-2),
        ("matlab", 1e-2), (0, 2e-3)]
for drop, droptol in runs:
    M = si.iluc(A, droptol=droptol, lfil=None, drop=drop)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"drop={drop!s:6}  droptol={droptol:g}  fill={fill:.2f}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
drop=0       droptol=0.01  fill=2.46  iterations=21
drop=1       droptol=0.01  fill=9.18  iterations=8
drop=2       droptol=0.01  fill=6.58  iterations=13
drop=3       droptol=0.01  fill=7.07  iterations=12
drop=4       droptol=0.01  fill=7.08  iterations=12
drop=matlab  droptol=0.01  fill=1.75  iterations=27
drop=0       droptol=0.002  fill=7.38  iterations=11
```

At the same tolerance, the rules keep very different amounts of fill,
because their thresholds have different scales. The last line lowers the
tolerance of rule 0 until it reaches the fill of rule 3, and the iteration
counts nearly match. Compare drop rules at equal fill, not at equal
tolerance.

With no dropping and no fill limit, ILUC reproduces the LU factorization
without pivoting. A `float32` matrix gives `float32` factors:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(10, 10, 5)
M = si.iluc(A, droptol=0, lfil=None, drop="matlab")
L, U = M.to_complete()
print(np.allclose((L @ U - A).toarray(), 0))

M32 = si.iluc(A.astype(np.float32), droptol=1e-3)
print(M32.dtype, M32.n_pivot_replaced)
```

<!-- output -->
```text
True
float32 0
```

`M` is an [`ILUResult`](/reference/api/#iluresult): `M.solve(b)` (or
`M(b)`) applies $(LU)^{-1}$, `M.L` and `M.U` hold the strict triangles and
`M.D` the reciprocal pivots.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-2` | Drop tolerance $\tau$, scaled by the rule. |
| `lfil` | `100` | Entries kept per column of $L$ and per row of $U$, besides the diagonal. `None` for no limit. |
| `drop` | `0` | Drop rule: `0` or `"itsol"`, `1`, `2`, `3`, `4`, or `"matlab"`. |
| `dtype` | input type | Type of the returned factors: `float32`, `float64`, `complex64` or `complex128`. The factorization runs in double precision. |
| `symmetrize_pattern` | `False` | Add explicit zeros at missing transpose positions before factoring (keyword only). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

<References :entries='["li-saad-chow-2003", "saad-2003"]' />
