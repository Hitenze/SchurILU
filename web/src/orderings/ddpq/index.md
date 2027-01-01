# ddPQ

ddPQ is a nonsymmetric ordering that splits a matrix into a leading
block $B$ that is safe to factor and a remainder that is left to a Schur
complement. It picks rows whose largest entry dominates the rest of the
row, pairs each with the column of that entry, and accepts the pair only
if $B$ stays diagonally dominant. It returns separate row and column
permutations and the size `nB` of $B$. It drives the level-by-level
reduction of [ARMS](/methods/arms/) and pairs naturally with
[partial ILU](/methods/partial-ilu/).

[API reference](/reference/api/#ddpq)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex (uses magnitudes) |
| Output | Row permutation `p`, column permutation `q` (new-to-old), block size `nB` |
| Guarantee | Every row of the leading block is weakly diagonally dominant in magnitude |
| Parameters | `tol=0.1`, `scan="matlab"` |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use ddPQ when the diagonal is a poor choice of pivots: small or zero
diagonal entries, rows whose largest entry is off the diagonal,
nonsymmetric matrices with uneven rows. Factor the leading block with
[partial ILU](/methods/partial-ilu/) and treat the rest with a Schur
complement solver, or let [ARMS](/methods/arms/) recurse on it. ARMS
calls ddPQ for you (`tol_dd` and `pq_scan` in the ITSOL variant,
`tol_ind` and `pq_scan` in armsC).

ddPQ is not a fill-reducing ordering. It orders the leading block by
how good its rows are, not by sparsity, and leaves the remaining rows
and columns in their original order.

## How it works

**Dominance ratio.** For each nonempty row $i$ let $j^*(i)$ be the
column of its largest entry in magnitude and

$$
w_i = \frac{|a_{i j^*(i)}|}{\sum_j |a_{ij}|} \in (0, 1].
$$

$w_i = 1$ for a row with one entry; $w_i > 1/2$ means the largest entry
outweighs all the others together. Rows with
$w_i \ge \texttt{tol} \cdot \max_k w_k$ are candidates. They are visited
in decreasing order of $w_i / \operatorname{nnz}_i$, where
$\operatorname{nnz}_i$ is the number of nonzero entries of row $i$; this
favours rows that are both dominant and short.

**Greedy matching with a budget.** Each accepted row $i$ is paired with
column $j^*(i)$, so $a_{ij^*}$ becomes a diagonal entry of $B$. To keep
$B$ diagonally dominant, the pivot magnitude is a budget $r$: entries of
row $i$ in columns already in $B$ are charged to it at once, and the row
is rejected if the budget goes negative. Each remaining free column $k$
of the row is then either charged too, or, if its entry is larger than
its fair share $r/m$ of what is left, banned from ever becoming a pivot
column; here $m$ counts column $k$ and the free columns of the row still
to be scanned. Banned columns end up outside $B$.

```text
for each nonempty row i
    j*(i) ← column of the largest |a(i, j)|;  w(i) ← |a(i, j*)| / Σ_j |a(i, j)|
candidates ← rows with w(i) ≥ tol · max w, sorted by w(i) / nnz(i), descending
nB ← 0;  all columns free
for each candidate row i, with j = j*(i)
    if column j is taken or banned: skip i
    r ← |a(i, j)| − Σ |a(i, k)| over taken columns k
    if r < 0: skip i
    nB ← nB + 1;  row i and column j take position nB
    m ← number of free columns k ≠ j in row i
    for each free column k ≠ j of row i, in scan order
        if m · |a(i, k)| > r: ban column k, else r ← r − |a(i, k)|
        m ← m − 1
place the other rows, then the other columns, after position nB by index
```

Because a column can join $B$ later only if it was charged to every
earlier row that touches it, each row of $B$ satisfies
$|b_{ii}| \ge \sum_{j \ne i} |b_{ij}|$. With $p$ and $q$,

$$
A[p][:,\, q] = \begin{pmatrix} B & F \\ E & C \end{pmatrix},
\qquad S = C - E B^{-1} F,
$$

where $B$ is `nB` × `nB`. A partial ILU of this matrix factors $B$ and
forms an approximation of the Schur complement $S$.

SchurILU's details:

- **`tol`** is relative to the best row, in $[0, 1]$. `tol=0` makes
  every nonempty row a candidate; `tol=1` keeps only the rows with the
  largest ratio. A larger `tol` usually gives a smaller $B$ made of more
  dominant rows, and a larger $S$.
- **`scan`** sets the order of the inner loop, the only place where
  order matters. `"matlab"` visits the row's columns in increasing
  order. With `"c"`, the first maximum moves to the front of the scan and
  the first stored entry takes its place. The two can select slightly
  different blocks on general matrices.
- **Row scaling** does not change the result: every test compares
  entries of the same row. Column scaling does. The ITSOL variant of
  ARMS (`scale=True` by default) scales rows and columns before calling
  ddPQ.
- Explicitly stored zeros are removed first. Empty rows are never
  candidates. Ties go to the smaller row index, and $j^*(i)$ is the first
  largest entry in column order.

## From the literature

ddPQ was introduced by [Saad (2005)](/reference/bibliography/#saad-2005)
for multilevel ILU. Saad's book predates it, but its section on
nonsymmetric reorderings states the motivation:

> Nonsymmetric permutations can be applied to enhance the performance of
> preconditioners for matrices with extremely poor structure.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6.2, p. 352

Osei-Kuffuor, Li and Saad place selection by diagonal dominance among
the ways multilevel ILU chooses the nodes to eliminate, next to
independent sets; their reference for the dominance criterion is Saad
(2005):

> For multilevel Schur-based methods, such as multilevel ILU, the
> coarsening strategy may correspond to selecting from the adjacency
> graph of the original matrix, a subset of nodes that form an
> independent set …, or a subset of nodes that satisfy good diagonal
> dominance properties …
>
> — [Osei-Kuffuor, Li and Saad (2015)](/reference/bibliography/#osei-kuffuor-li-saad-2015), §2, preprint p. 3

## Usage

A small matrix shows the mechanics:

```python
import numpy as np
import schurilu as si

A = np.array([[1., 6., 0., 1.],
              [4., 1., 1., 0.],
              [0., 1., 1., 1.],
              [1., 0., 2., 4.]])
p, q, nB = si.ddpq(A, tol=0.5)
print(p, q, nB)
print(A[p][:, q])
```

<!-- output -->
```text
[0 1 3 2] [1 0 3 2] 3
[[6. 1. 1. 0.]
 [1. 4. 0. 1.]
 [0. 1. 4. 2.]
 [1. 0. 1. 1.]]
```

The ratios are $w = (0.75, 0.67, 0.33, 0.57)$. Row 2 is below
$0.5 \cdot 0.75$ and goes to the Schur complement. Rows 0 and 1 are
paired with columns 1 and 0, so their large entries 6 and 4 become
pivots, and row 3 keeps its diagonal. The leading $3 \times 3$ block is
diagonally dominant. With `tol=0.1` row 2 becomes a candidate, but its
largest entry (the first of three equal ones) is in column 1, which row
0 already holds, so the result is the same.

With [partial ILU](/methods/partial-ilu/), ddPQ gives a two-level
preconditioner. `with_schur_solver` takes the permutations and applies
the preconditioner in the original numbering:

```python
import numpy as np
import schurilu as si
from schurilu.utils import rlap2d

A = rlap2d(40, 40, 0.01, np.pi / 6)     # rotated anisotropic diffusion
n = A.shape[0]
b = np.random.default_rng(0).standard_normal(n)
p, q, nB = si.ddpq(A, tol=0.5)
B = abs(si.permute(A, p, q)[:nB, :nB])
dominant = bool(np.all(2 * B.diagonal() >= B.sum(axis=1).A1))
print(f"nB={nB}  Schur size={n - nB}  dominant={dominant}")

M = si.ilut(si.permute(A, p, q), nB=nB, droptol=1e-3, lfil=50)
S_solver = si.ilut(M.S, droptol=1e-3, lfil=50)
P = M.with_schur_solver(S_solver, p=p, q=q)
for name, prec in [("ddPQ two-level", P), ("ILUT", si.ilut(A, droptol=1e-3, lfil=50))]:
    history = []
    x, info = si.fgmres(A, b, M=prec, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:15s} info={info}  iterations={len(history)}  "
          f"fill={si.factor_nnz(prec) / A.nnz:.2f}")
```

<!-- output -->
```text
nB=814  Schur size=786  dominant=True
ddPQ two-level  info=0  iterations=6  fill=4.03
ILUT            info=0  iterations=9  fill=3.26
```

Here the two-level preconditioner needs fewer iterations than plain
ILUT for somewhat more storage. `M.S` is the approximate Schur
complement; any solver with a `solve` method, a callable or a
`LinearOperator` can replace `S_solver`.

`tol` controls the size of the leading block, and `scan` can change it
slightly:

```python
import scipy.sparse as sp
import schurilu as si

A = sp.random(500, 500, density=0.01, random_state=0, format="csr") + sp.identity(500)
for tol in [0.0, 0.1, 0.3, 0.5]:
    sizes = [si.ddpq(A, tol=tol, scan=scan)[2] for scan in ("matlab", "c")]
    print(f"tol={tol}  nB matlab={sizes[0]}  nB c={sizes[1]}")
```

<!-- output -->
```text
tol=0.0  nB matlab=219  nB c=216
tol=0.1  nB matlab=219  nB c=216
tol=0.3  nB matlab=181  nB c=181
tol=0.5  nB matlab=52  nB c=52
```

[ARMS](/methods/arms/) applies ddPQ at every level, to the reduced
matrix of the previous level. Each level records its size `n` and the
block size `nB` that ddPQ chose:

```python
import numpy as np
import schurilu as si
from schurilu.utils import rlap2d

A = rlap2d(40, 40, 0.01, np.pi / 6)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for M in [si.arms(A, 3, tol_dd=0.7), si.arms(A, 3, variant="armsc", tol_ind=0.2)]:
    history = []
    x, info = si.fgmres(A, b, M=M, tol=1e-8, callback=history.append)
    sizes = [(level.n, level.nB) for level in M.levels]
    print(f"{M.variant:6s} levels (n, nB): {sizes}  iterations={len(history)}")
```

<!-- output -->
```text
itsol  levels (n, nB): [(1600, 123), (1477, 81), (1396, 62)]  iterations=4
armsc  levels (n, nB): [(1600, 814), (786, 329), (457, 217)]  iterations=12
```

The ITSOL variant scales rows and columns first and uses `tol_dd=0.7`,
which here gives small leading blocks; armsC uses `tol_ind` on the
unscaled matrix. See the [ARMS page](/methods/arms/) for the other
options.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Square matrix with finite entries, sparse or dense. |
| `tol` | `0.1` | Candidate threshold relative to the best dominance ratio, in `[0, 1]`. |
| `scan` | `"matlab"` | Order of the column scan: `"matlab"` (sorted) or `"c"` (first maximum moved to the front). |
| `backend` | current default | `"python"` or `"cpp"`; see [kernels](/guide/backends/). |

`ddpq` returns `(p, q, nB)`: two `int64` new-to-old permutations and the
leading block size. Use them as `A[p][:, q]` or `permute(A, p, q)`; to
solve, permute the right-hand side with `p` and scatter the solution
with `q` (see [permutation conventions](/orderings/#permutation-conventions)).

<References :entries='["saad-2005", "saad-2003", "osei-kuffuor-li-saad-2015"]' />
