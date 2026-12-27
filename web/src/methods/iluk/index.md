# ILU(k)

ILU(k) allows fill-in, but only up to a structural distance $k$ from the
original pattern. Each entry gets a *level of fill*: zero for the entries
of $A$, and higher for fill that arises from earlier fill. Entries with
level above $k$ are discarded. The pattern depends only on the structure
of $A$, never on its values.

[API reference](/reference/api/#iluk)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex |
| Fill control | Level of fill `lfil`; one value, or `(B, E/F, S)` for partial ILU |
| Pivoting | None; tiny pivots are replaced as in [ILU(0)](/methods/ilu0/#pivot-handling) |
| Variants | Modified ILU(k) with `modified=True` |
| Partial factorization | Yes, with `nB` (see [partial ILU](/methods/partial-ilu/)) |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use ILU(k) when [ILU(0)](/methods/ilu0/) is too weak and the matrix comes
from a discretized PDE or another problem where entries decay with graph
distance. Levels 1 and 2 are the common choices. Because the pattern does
not depend on values, a sequence of matrices with the same structure gives
factors with the same pattern.

Fill grows quickly with $k$, especially on 3-D meshes, and nothing bounds
it except the structure. For indefinite or strongly nonsymmetric matrices,
the level is a poor predictor of an entry's size, and
[ILUT](/methods/ilut/) or [Crout ILU](/methods/iluc/), which drop by value,
usually give a better factor for the same memory.

## How it works

The level of fill models the size of an entry. Initially

$$
\operatorname{lev}(i, j) =
\begin{cases}
0 & \text{if } a_{ij} \text{ is stored or } i = j, \\
\infty & \text{otherwise.}
\end{cases}
$$

Whenever elimination with pivot row $k$ updates entry $(i, j)$, its level
becomes

$$
\operatorname{lev}(i, j) \leftarrow
\min\bigl(\operatorname{lev}(i, j),\;
\operatorname{lev}(i, k) + \operatorname{lev}(k, j) + 1\bigr).
$$

With the level limit $p$ (the k of ILU(k), set by `lfil`), the
factorization keeps the entries with $\operatorname{lev}(i, j) \le p$. In
graph terms, a fill entry has level $\ell$ when the shortest path from $i$
to $j$ through already eliminated vertices has length $\ell + 1$. The
limit $p = 0$ gives ILU(0), and $p$ as large as the matrix order gives the
complete LU factorization without pivoting.

SchurILU works row by row and runs a symbolic and a numeric phase for each
row. The symbolic phase computes the pattern $P_i$ of row $i$ and its
levels from the levels stored with the rows of $U$; fill above the limit
is never created. The numeric phase is then the
[ILU(0)](/methods/ilu0/) elimination of row $i$ on the pattern $P_i$:

```text
for i = 1, …, n
    P_i ← stored columns of row i, and i;  lev(j) ← 0 for j ∈ P_i
    for k ∈ P_i with k < i, in increasing order
            (including columns added to P_i during the loop)
        for j > k with u(k, j) ≠ 0
            c ← lev(k) + lev_U(k, j) + 1
            if c ≤ p:
                if j ∉ P_i: add j to P_i;  lev(j) ← c
                else:       lev(j) ← min(lev(j), c)
    eliminate row i on the pattern P_i, as in ILU(0)
    store lev_U(i, j) ← lev(j) for the entries j > i of row i
```

Only the levels of $U$ are stored, since later rows need
$\operatorname{lev}(k, j)$ only for pivot rows $k$. SchurILU uses the sum
rule above. A common alternative, which replaces the sum by
$\max(\operatorname{lev}(i, k), \operatorname{lev}(k, j)) + 1$, is not
implemented.

With `modified=True`, fill that falls outside $P_i$ is added to the pivot,
as in [MILU(0)](/methods/ilu0/#milu-0). Unlike MILU(0), modified ILU(k)
replaces tiny pivots with the regular ILU(0) rule.

### Levels per block

In a partial factorization with `nB`, the matrix is split as
$\begin{pmatrix} B & F \\ E & C \end{pmatrix}$ and `lfil` may be three
levels `(B, E/F, S)`. The limit for an entry depends on the block its
position falls in: the first level applies inside $B$, the second inside
the couplings $E$ and $F$, and the third inside the Schur complement $S$.
Two values `(x, y)` mean `(x, y, x)`.

## From the literature

The level of fill rests on a simple model of entry size:

> The rationale is that the level of fill should be indicative of the
> size: the higher the level, the smaller the elements.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.3, p. 311

The same section names the main weakness of the approach:

> Most importantly, the level of fill-in for indefinite matrices may not be
> a good indicator of the size of the elements that are being dropped.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.3, p. 314

## Usage

Increase the level on a 3-D Laplacian and watch fill and iterations:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for k in range(5):
    M = si.iluk(A, lfil=k)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"lfil={k}  fill={fill:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
lfil=0  fill=1.00  iterations=27
lfil=1  fill=1.81  iterations=19
lfil=2  fill=3.09  iterations=15
lfil=3  fill=5.56  iterations=12
lfil=4  fill=8.84  iterations=10
```

Each level adds more fill than the previous one and saves fewer
iterations. `M` is an [`ILUResult`](/reference/api/#iluresult), used
exactly like the result of [ILU(0)](/methods/ilu0/#usage).

The next example orders one grid column last as an interface, factors the
rest with partial ILU(k), and solves the Schur complement exactly. It
varies the level separately per block:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import splu
from schurilu.utils import fd3d

A = fd3d(32, 32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
interface = np.arange(A.shape[0]) % 32 == 16
p = np.argsort(interface, kind="stable")
nB = np.count_nonzero(~interface)
for lfil in [0, (1, 0), 1, 2, (3, 3, 0), 3]:
    f = si.iluk(si.permute(A, p), lfil=lfil, nB=nB)
    M = f.with_schur_solver(splu(f.S.tocsc()), p=p)
    history = []
    si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
    print(f"lfil={lfil!s:9}  nnz(E)={f.E.nnz:3d}  nnz(S)={f.S.nnz:3d}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
lfil=0          nnz(E)= 64  nnz(S)= 94  iterations=29
lfil=(1, 0)     nnz(E)= 64  nnz(S)= 94  iterations=20
lfil=1          nnz(E)=158  nnz(S)= 94  iterations=19
lfil=2          nnz(E)=312  nnz(S)= 94  iterations=15
lfil=(3, 3, 0)  nnz(E)=524  nnz(S)= 94  iterations=12
lfil=3          nnz(E)=524  nnz(S)=154  iterations=12
```

`(1, 0)` means level 1 in $B$ and $S$ but level 0 in the couplings, so
$E$ keeps the pattern of the original coupling block. The Schur complement
of a single grid column gains new entries only at level 3: two interface
points two rows apart are joined by a path of length 4 through the
interior. Here that extra fill does not reduce the iteration count.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `lfil` | `1` | Level of fill $k$. One value, or `(B, E/F, S)` for partial ILU. Values above the matrix order are capped. |
| `nB` | `None` | Factor only the leading `nB` rows and columns; see [partial ILU](/methods/partial-ilu/). |
| `modified` | `False` | Add the dropped fill of each row to its pivot. |
| `dtype` | input type | Working precision: `float32`, `float64`, `complex64` or `complex128`. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite`, `check_stability` | `True` | Check `A` for NaN and Inf, and the factors by a trial solve; see [skipping the checks](/guide/backends/#skipping-the-checks). |

<References :entries='["saad-2003"]' />
