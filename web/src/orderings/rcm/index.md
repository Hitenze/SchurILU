# Reverse Cuthill–McKee

Reverse Cuthill–McKee (RCM) numbers the vertices of the matrix graph by
breadth-first search, visiting low-degree neighbours first, and then
reverses the order. The result has its nonzeros clustered near the
diagonal: a small bandwidth and profile. It is cheap, uses only the
sparsity pattern, and is the ordering most often found to help low-fill
incomplete factorizations.

[API reference](/reference/api/#rcm)

| Property | Value |
| --- | --- |
| Matrices | Any square matrix; uses the pattern of $A + A^T$ |
| Output | New-to-old permutation `p`, applied as `A[p][:, p]` |
| Parameters | None besides `backend` |
| Goal | Small bandwidth and profile |
| Kernels | C++; Python mode calls SciPy's `reverse_cuthill_mckee` |
| License | MIT |

## When to use it

Try RCM first when you use ILU(0), ILU(k) with a small level, or ILUT
with a loose tolerance, and the matrix comes with an arbitrary numbering
(unstructured meshes, graphs, matrices assembled out of order).

When you want few entries in an accurate or complete factorization, use
[AMD](/orderings/amd/) or [nested dissection](/orderings/nested-dissection/)
instead: they produce much less fill than RCM for exact factors (see the
[comparison](/orderings/#example-fill-and-iterations)).

## How it works

Let $f_i = \min\{\, j \le i : a_{ij} \ne 0 \,\}$ be the column of the
first entry in row $i$ of a matrix with symmetric pattern. The
**bandwidth** and the **profile** are

$$
\beta(A) = \max_{a_{ij} \ne 0} |i - j|, \qquad
\operatorname{prof}(A) = \sum_{i=1}^{n} (i - f_i).
$$

Gaussian elimination without pivoting creates fill only inside the
envelope $\{(i, j) : f_i \le j < i\}$ and its transpose, so a small
profile bounds the fill of the exact factors and keeps each row's
updates close to the diagonal.

**Level structure.** A breadth-first search from a root $r$ splits the
vertices into levels: $L_0 = \{r\}$, and $L_k$ holds the unvisited
neighbours of $L_{k-1}$. Edges only join vertices in the same or in
adjacent levels, so numbering the vertices level by level gives a
block-tridiagonal matrix whose bandwidth is bounded by the combined size
of two consecutive levels. Long, narrow level structures give small
bandwidth.

**Cuthill–McKee** is this breadth-first numbering with the neighbours of
each vertex taken in order of increasing degree. **Reversing** it keeps
the bandwidth and usually shrinks the profile, and with it the fill of
the exact factors (see the [example](#usage)).

**Start vertex.** A root far from the rest of the graph gives many thin
levels. RCM finds a pseudo-peripheral vertex: start from a vertex of
least degree, search, jump to a vertex of least degree in the last
level, and repeat while the number of levels grows.

```text
for each connected component
    r ← an unnumbered vertex of least degree;  e ← −1
    loop                                        # pseudo-peripheral vertex
        search from r: levels L(0) = {r}, L(1), …, L(m)
        if m ≤ e or m = 0: break
        e ← m;  r ← a vertex of least degree in L(m)
    π ← (r)                                     # Cuthill–McKee
    for each vertex v of π, in order
        append the unnumbered neighbours of v to π, by increasing degree
    append reverse(π) to the ordering           # reversal
```

SchurILU's details:

- **Graph.** The C++ kernel builds the pattern of $A + A^T$ without the
  diagonal. Explicitly stored zeros count as edges. Ties in degree go to
  the smaller index.
- **Components.** Components are visited in order of their lowest-degree
  vertex (ties to the smaller index), and each is reversed on its own, so
  the ordering keeps components contiguous.
- **Python mode.** `backend="python"` calls
  `scipy.sparse.csgraph.reverse_cuthill_mckee` on the pattern of
  $A + A^T$. SciPy can choose different start vertices, so the two
  backends can return different orderings of similar quality. To compare
  factorizations, compute the permutation once and reuse it.

## From the literature

[Cuthill and McKee (1969)](/reference/bibliography/#cuthill-mckee-1969)
introduced the ordering to reduce bandwidth.
Saad's book states the property of level structures that makes it work:

> A major consequence of this property is that the matrix resulting from
> the Cuthill-McKee (or BFS) ordering is block-tridiagonal, with the
> i-th block being of size $|S_i|$.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §3.3.3, p. 85

and the origin of the reversal:

> In 1971, George … observed that reversing the Cuthill-McKee ordering
> yields a better scheme for sparse Gaussian elimination.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §3.3.3, p. 86

For incomplete factorizations, the book reports:

> The Reverse Cuthill McKee ordering seen in Section 3.3.3 is among the
> most common techniques used to enhance the effectiveness of ILU
> factorizations.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6.1, p. 350

## Usage

The example builds an irregular graph: 1500 random points in the unit
square, joined when closer than 0.04. It compares the natural
numbering, Cuthill–McKee (the reverse of RCM) and RCM by bandwidth,
profile and the fill of the complete LU factorization.

```python
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import schurilu as si

points = np.random.default_rng(0).random((1500, 2))
i, j = cKDTree(points).query_pairs(0.04, output_type="ndarray").T
n = len(points)
W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
W = (W + W.T).tocsr()
A = (sp.diags(W.sum(axis=1).A1 + 1.0) - W).tocsr()   # Laplacian plus identity

def bandwidth(B):
    C = B.tocoo()
    return int(np.abs(C.row - C.col).max())

def profile(B):
    C = sp.tril(B).tocoo()
    first = np.arange(n)
    np.minimum.at(first, C.row, C.col)                 # first column of each row
    return int((np.arange(n) - first).sum())

p = si.rcm(A)
orderings = [("natural", np.arange(n)), ("CM", p[::-1]), ("RCM", p)]
for name, perm in orderings:
    B = si.permute(A, perm)
    LU = si.ilut(B, droptol=0, lfil=n)                 # complete LU
    fill = si.factor_nnz(LU) / A.nnz
    print(f"{name:7s}  bandwidth={bandwidth(B):4d}  profile={profile(B):6d}  "
          f"LU fill={fill:5.2f}")
```

<!-- output -->
```text
natural  bandwidth=1475  profile=842403  LU fill=25.50
CM       bandwidth=  80  profile= 61890  LU fill=10.10
RCM      bandwidth=  80  profile= 48823  LU fill= 5.71
```

Cuthill–McKee and RCM have the same bandwidth, but the reversal cuts
the profile by about a fifth and the fill of the exact factors almost in half.
The graph is connected, so `p[::-1]` is exactly the Cuthill–McKee order
from the same start vertex. On the regular grids we tried, the two
orders gave the same fill; the difference shows on irregular graphs like
this one. SciPy's RCM (`backend="python"`) breaks ties between vertices of
equal degree differently from one machine to another, so it is left out
here.

For ILU, permute once and factor the permuted matrix; see
[permutation conventions](/orderings/#permutation-conventions) for
solving in the original numbering.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(30, 30)
A = si.permute(A, np.random.default_rng(1).permutation(A.shape[0]))  # scramble
b = np.random.default_rng(0).standard_normal(A.shape[0])
for name, p in [("natural", np.arange(A.shape[0])), ("rcm", si.rcm(A))]:
    B = si.permute(A, p)
    M = si.iluk(B, lfil=1)
    history = []
    x, info = si.fgmres(B, b[p], M=M, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:8s} fill={si.factor_nnz(M) / A.nnz:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
natural  fill=1.64  iterations=29
rcm      fill=1.38  iterations=21
```

On the scrambled grid, RCM gives ILU(1) less fill and needs about a
quarter fewer iterations.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Square matrix, sparse or dense. Only its pattern is used. |
| `backend` | current default | `"cpp"` uses SchurILU's kernel; `"python"` uses SciPy. See [kernels](/guide/backends/). |

`rcm` returns an `int64` array `p` of length $n$. Use it with
`permute(A, p)` or `A[p][:, p]`; `reorder(A, "rcm")` is equivalent.

<References :entries='["cuthill-mckee-1969", "saad-2003"]' />
