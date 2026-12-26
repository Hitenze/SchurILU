# Nested dissection

Nested dissection finds a small set of vertices, a separator, whose
removal splits the graph in two, numbers the two halves first and the
separator last, and repeats this inside each half. The two halves never
interact during elimination, so fill stays inside the blocks and the
separators, and the halves can be factored independently. SchurILU
finds separators from breadth-first level structures and orders small
pieces with [AMD](/orderings/amd/).

[API reference](/reference/api/#nested_dissection)

| Property | Value |
| --- | --- |
| Matrices | Any square matrix; uses the pattern of $A + A^T$ |
| Output | New-to-old permutation `p`, applied as `A[p][:, p]` |
| Parameters | `leaf_size=256`: pieces this small are ordered by AMD |
| Separators | Middle level of a breadth-first search from a pseudo-peripheral vertex |
| Goal | Little fill and a short, wide elimination tree |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use nested dissection for accurate or complete factorizations of
matrices from 2-D and 3-D meshes, especially when you care about
parallel elimination: it balances the elimination tree, so many blocks
can be eliminated at the same time. On the 2-D grid in the example
below, AMD gives slightly less fill but a taller elimination tree.
Nested dissection is the default ordering of
[`superlu`](/methods/superlu/).

For low-fill ILU, prefer [RCM](/orderings/rcm/). To split a matrix into
$k$ balanced parts with an interface, as GeMSLR does, use the
[graph partitioners](/orderings/partitioning/).

## How it works

Let $S$ be a vertex separator that splits the remaining vertices into
$V_1$ and $V_2$ with no edge between them. Numbering $V_1$, then $V_2$,
then $S$ gives

$$
P A P^T =
\begin{pmatrix}
A_{11} & 0 & A_{1S} \\
0 & A_{22} & A_{2S} \\
A_{S1} & A_{S2} & A_{SS}
\end{pmatrix}.
$$

Eliminating $V_1$ creates fill only in $A_{11}$, $A_{1S}$, $A_{S1}$ and
$A_{SS}$, never in the zero blocks; the same holds for $V_2$. The two
eliminations are independent tasks, and what is left is a Schur
complement on $S$, which is usually dense. Applying the same idea
recursively to $A_{11}$ and $A_{22}$ gives the full ordering. For an
$N \times N$ grid with separators along grid lines, nested dissection
produces $O(N^2 \log N)$ fill and $O(N^3)$ operations, against $O(N^3)$
fill and $O(N^4)$ operations for a band ordering
([George, 1973](/reference/bibliography/#george-1973)).

**Finding separators.** SchurILU uses level structures, in the spirit of
the automatic nested dissection of
[George and Liu (1978)](/reference/bibliography/#george-liu-1978). A
breadth-first search from a root $r$ gives levels $L_0 = \{r\}, L_1,
\dots, L_m$, and every level except the first and the last separates
the levels before it from the levels after it. A middle level gives a
balanced split, and starting from a pseudo-peripheral vertex makes the
levels many and thin, so the separator is small.

```text
order(piece):
    if |piece| ≤ max(leaf_size, 8): return AMD order of the piece
    r ← a vertex of least degree in the piece
    levels L(0..m) ← search from r, then up to 8 times restart from a
        least-degree vertex of the last level while m increases
    if the piece is disconnected: return order(C1), order(C2), … per component
    if m < 2: return AMD order of the piece
    l ← first level where L(0..l) holds at least half the piece; 1 ≤ l ≤ m − 1
    S ← vertices of L(l) with a neighbour in L(l+1)
    V1 ← L(0..l−1) and the rest of L(l);  V2 ← L(l+1..m)
    return order(V1), order(V2), S
```

SchurILU's details:

- **Separator thinning.** Only the vertices of the middle level that
  touch the next level form the separator; the others join the first
  part. The separator keeps its breadth-first order.
- **Leaves.** Pieces with at most `max(leaf_size, 8)` vertices, and
  pieces whose level structure has fewer than three levels, are ordered
  by AMD with its default `dense=10`. With `leaf_size >= n`, the result
  is exactly `amd(A)`. The default `leaf_size=256` gives a hybrid:
  dissection at the top, minimum degree at the bottom.
- **Disconnected pieces.** A disconnected piece is split into its
  connected components, without a separator.
- **Graph.** The pattern of $A + A^T$ without the diagonal; explicitly
  stored zeros count as edges. The Python and C++ kernels implement the
  same steps.

## From the literature

Saad's book defines the separator and notes the link with level sets:

> A set S of vertices in a graph is called a separator if the removal of
> S results in the graph being split in two disjoint subgraphs. For
> example, each of the intermediate levels in the BFS algorithm is in
> fact a separator.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §3.6.2, p. 97

and states the recursion:

> The key idea is to separate the graph in this way and then repeat the
> process recursively in each subgraph. The nodes of the separator are
> numbered last.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §3.6.2, pp. 97–98

## Usage

On a $15 \times 15$ grid, the first separator is the last block of the
ordering. A breadth-first search from a corner has the anti-diagonals
$i + j = \text{const}$ as levels, so the separator is the middle
anti-diagonal and the two parts are triangles:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(15, 15)                        # vertex i + 15 j of a 15 x 15 grid
p = si.nested_dissection(A, leaf_size=8)
separator = p[-15:]                     # the last 15 vertices numbered
print("i + j on the separator:", np.unique(separator % 15 + separator // 15))
B = si.permute(A, p)
print("parts:", [len(c) for c in si.connected_components(B[:-15, :-15])])
```

<!-- output -->
```text
i + j on the separator: [14]
parts: [105, 105]
```

The next example compares RCM, AMD and nested dissection on a
$100 \times 100$ grid by the fill of the complete LU factorization and
by the height of the elimination tree. The height is the length of the
longest chain of eliminations that must happen one after another: a
lower tree means more parallelism.

```python
import numpy as np
import scipy.sparse as sp
import schurilu as si
from schurilu.utils import fd3d

def tree_height(B):
    """Height of the elimination tree of a matrix with symmetric pattern."""
    L = sp.tril(B, -1).tocsr()
    n = L.shape[0]
    parent = np.full(n, -1)
    ancestor = np.full(n, -1)
    for i in range(n):
        for k in L.indices[L.indptr[i]:L.indptr[i + 1]]:
            while ancestor[k] not in (-1, i):       # path compression
                ancestor[k], k = i, ancestor[k]
            if ancestor[k] == -1:
                ancestor[k] = parent[k] = i
    depth = np.ones(n, dtype=int)
    for i in reversed(range(n)):
        if parent[i] >= 0:
            depth[i] = depth[parent[i]] + 1
    return int(depth.max())

A = fd3d(100, 100)
n = A.shape[0]
for name in ["rcm", "amd", "nd"]:
    B = si.permute(A, si.reorder(A, name))
    LU = si.ilut(B, droptol=0, lfil=n)
    print(f"{name:3s}  LU fill={si.factor_nnz(LU) / A.nnz:5.2f}  "
          f"tree height={tree_height(B):5d}")
```

<!-- output -->
```text
rcm  LU fill=27.28  tree height=10000
amd  LU fill= 7.66  tree height=  496
nd   LU fill= 8.47  tree height=  297
```

RCM's tree is a single chain: every elimination depends on the previous
one. AMD and nested dissection store less than a third of RCM's fill.
Nested dissection stores slightly more than AMD at this size, but its
tree is about 40% lower, so more of the factorization can run in
parallel, as with `ordering="nd"` in
[`schurilu.parallel`](/guide/parallel/#orderings-for-parallel-ilu).

`leaf_size` sets where dissection stops. At `leaf_size >= n` the whole
graph is one leaf, ordered by AMD:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12, 12)
n = A.shape[0]
print(np.array_equal(si.nested_dissection(A, leaf_size=n), si.amd(A)))
p = si.nested_dissection(A)
print(np.array_equal(p, si.nested_dissection(A, backend="python")))
```

<!-- output -->
```text
True
True
```

On this matrix the Python and C++ kernels also return the same ordering.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Square matrix, sparse or dense. Only its pattern is used. |
| `leaf_size` | `256` | Pieces with at most `max(leaf_size, 8)` vertices are ordered by AMD. Must be positive. |
| `backend` | current default | `"python"` or `"cpp"`; see [kernels](/guide/backends/). |

`nested_dissection` returns an `int64` array `p` of length $n$.
`reorder(A, "nd", leaf_size=...)` is equivalent.

<References :entries='["george-1973", "george-liu-1978", "saad-2003"]' />
