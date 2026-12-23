# Orderings and fill

Numbering the unknowns differently does not change the solution of
$Ax = b$, but it changes everything about the factorization: how much
fill-in exact LU creates, which entries an ILU drops, and how good the
resulting preconditioner is. This chapter introduces the graph view of
elimination and the three classic orderings: reverse Cuthill–McKee,
minimum degree and nested dissection.

## Permutations

A symmetric reordering replaces $A$ by $PAP^T$ for a permutation matrix
$P$. SchurILU represents $P$ by an integer array `p` in *new-to-old*
form: position `k` of the reordered system is unknown `p[k]` of the
original. Then

- `B = A[p][:, p]` (or [`permute(A, p)`](/reference/api/#permute)) is the
  reordered matrix,
- you solve $B y = b_p$ with `b[p]` as the right-hand side,
- and you recover $x$ by `x[p] = y`.

[`rcm`](/reference/api/#rcm), [`amd`](/reference/api/#amd),
[`nested_dissection`](/reference/api/#nested_dissection) and
[`reorder(A, method)`](/reference/api/#reorder) all return such an array.
[`ddpq`](/reference/api/#ddpq) returns separate row and column arrays
`p, q`, for the nonsymmetric reordering `A[p][:, q]`.

## The graph of a sparse matrix

The *adjacency graph* of a matrix with a symmetric pattern has one vertex
per unknown and an edge $i - j$ whenever $a_{ij} \ne 0$. For the
five-point Laplacian it is the grid itself. (For a nonsymmetric pattern,
orderings use the graph of $A + A^T$.)

Eliminating unknown $k$ subtracts multiples of row $k$ from every row $i$
with $a_{ik} \ne 0$. Row $i$ acquires the nonzeros of row $k$, so in the
graph every pair of neighbours of $k$ becomes connected. The AMD user
guide states it in graph terms:

> The selection of a pivot $a_{ii}$ from the diagonal of A and the first
> step of Gaussian elimination corresponds to one step of graph
> elimination. … Node i is eliminated and edges are added to its neighbors
> so that they form a clique (or element).
>
> — [Amestoy, Davis and Duff (2005)](/reference/bibliography/#amestoy-davis-duff-2005), p. 3

The new edges are exactly the fill-in. A vertex of degree $d$ can create up
to $d(d-1)/2$ fill edges when it is eliminated, so the order of
elimination matters.

## An extreme example

The *arrow matrix* couples one hub unknown to all others. Numbered first,
the hub's elimination connects every pair of the other vertices and $L$
and $U$ become dense. Numbered last, each leaf has only the hub as a
neighbour, so eliminating it creates no edge:

$$
\begin{bmatrix}
\times & \times & \times & \times & \times \\
\times & \times & & & \\
\times & & \times & & \\
\times & & & \times & \\
\times & & & & \times
\end{bmatrix}
\ \longrightarrow\ \text{full fill},
\qquad
\begin{bmatrix}
\times & & & & \times \\
& \times & & & \times \\
& & \times & & \times \\
& & & \times & \times \\
\times & \times & \times & \times & \times
\end{bmatrix}
\ \longrightarrow\ \text{no fill}.
$$

```python
import numpy as np
import schurilu as si
from scipy.sparse import lil_matrix

n = 1000
A = lil_matrix((n, n))
A.setdiag(n)
A[0, :] = 1
A[:, 0] = 1
A[0, 0] = n
A = A.tocsr()  # arrow matrix: dense first row and column
for name, p in [("hub first", np.arange(n)), ("hub last", np.arange(n)[::-1])]:
    lu = si.ilut(si.permute(A, p), droptol=0, lfil=n)  # complete LU
    print(f"{name:9s} nnz(A)={A.nnz}  nnz(L+U)={si.factor_nnz(lu)}")
```

<!-- output -->
```text
hub first nnz(A)=2998  nnz(L+U)=1000000
hub last  nnz(A)=2998  nnz(L+U)=2998
```

Same matrix, same solution: a million stored entries or three thousand.

## Three classic orderings

**Reverse Cuthill–McKee (RCM).** Number the vertices by breadth-first
search ([Cuthill and McKee, 1969](/reference/bibliography/#cuthill-mckee-1969))
from a pseudo-peripheral vertex, visiting neighbours by increasing degree,
then reverse the order. Each BFS level is numbered contiguously, so the
nonzeros cluster near the diagonal. Elimination inside a band only fills
the band, and reversing the order usually reduces the fill further.

```text
s ← a pseudo-peripheral vertex (low degree, far from the others)
order ← [s]
for each vertex v of order, in turn
    append the unnumbered neighbours of v to order, by increasing degree
reverse order
```

**Minimum degree (MD, AMD).** Simulate the graph elimination and always
eliminate a vertex of smallest current degree, which minimizes a local
bound on the fill created at that step. Approximate minimum degree
([Amestoy, Davis and Duff, 1996](/reference/bibliography/#amestoy-davis-duff-1996))
replaces the exact degree by a cheap upper bound.

```text
G ← adjacency graph of A
for k = 1, …, n
    v ← a vertex of minimum degree in G
    number v as k
    connect all neighbours of v pairwise    # the fill edges
    remove v from G
```

**Nested dissection (ND).** Find a small set of vertices $S$, a
*separator*, whose removal splits the graph into two parts with no edges
between them. Number the two parts first and the separator last, and
recurse on each part ([George, 1973](/reference/bibliography/#george-1973)).
Eliminating one part never creates fill in the other, so the fill is
confined to the separators. Good separators for general graphs come from
multilevel graph partitioning
([Karypis and Kumar, 1998](/reference/bibliography/#karypis-kumar-1998a)).

```text
ND(V):
    if |V| ≤ leaf size: number the vertices of V; return
    find a separator S splitting V \ S into V1 and V2
    ND(V1);  ND(V2)
    number the vertices of S
```

The separator structure is the same block structure that Schur complement
methods exploit ([chapter 5](/primer/schur-complements/)).

The demo compares the bandwidth and the fill of exact LU (no dropping) on a
$60 \times 60$ grid:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(60, 60)
n = A.shape[0]
orders = {"natural": np.arange(n), "RCM": si.rcm(A), "AMD": si.amd(A),
          "ND": si.nested_dissection(A)}
for name, p in orders.items():
    B = si.permute(A, p)
    rows, cols = B.nonzero()
    lu = si.ilut(B, droptol=0, lfil=n)
    print(f"{name:8s} bandwidth={np.abs(rows - cols).max():5d}  "
          f"fill={si.factor_nnz(lu) / A.nnz:5.1f}")
```

<!-- output -->
```text
natural  bandwidth=   60  fill= 24.1
RCM      bandwidth=   60  fill= 16.6
AMD      bandwidth= 3528  fill=  6.1
ND       bandwidth= 3554  fill=  6.8
```

On a square grid the natural ordering already has the smallest bandwidth,
so RCM cannot reduce it, but it shrinks the envelope and saves about a
third of the fill. AMD and ND scatter entries far from the diagonal yet
create three to four times less fill than the natural order. On 2-D grids nested dissection
achieves the optimal $O(n \log n)$ fill
([George, 1973](/reference/bibliography/#george-1973)), against
$O(n^{3/2})$ for banded orderings.

## Orderings and ILU quality

For exact LU only the amount of fill matters. For ILU the ordering also
decides which entries are dropped, and fewer fill entries does not mean
better ones. Saad warns:

> A difficulty with such methods, whether in the context of direct or
> iterative solvers, is that a good ordering for reducing fill-in may lead
> to factors of poor numerical quality.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6, p. 350

The demo factors the 3-D Laplacian after each ordering and reports
iterations and fill ratio. ILUT uses `lfil=10` with `droptol=1e-2` and
`lfil=20` with `droptol=1e-3`. The right-hand side is random, and the last
column checks the solution after mapping it back with `x[p] = y`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
n = A.shape[0]
b = np.random.default_rng(0).standard_normal(n)
heads = ["ILU(0)", "ILUT(1e-2)", "ILUT(1e-3)"]
print("ordering  " + "      ".join(f"{h:>10s}" for h in heads))
for name in ["natural", "rcm", "amd", "nd"]:
    p = np.arange(n) if name == "natural" else si.reorder(A, name)
    B = si.permute(A, p)  # B = A[p][:, p]
    cells = []
    for M in [si.ilu0(B), si.ilut(B, droptol=1e-2, lfil=10),
              si.ilut(B, droptol=1e-3, lfil=20)]:
        history = []
        y, info = si.fgmres(B, b[p], M=M, tol=1e-8, restart=30,
                            callback=history.append)
        cells.append(f"{len(history):3d} / {si.factor_nnz(M) / A.nnz:.2f}")
    x = np.empty(n)
    x[p] = y  # back to the original numbering
    solved = np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)
    print(f"{name:8s}  " + "      ".join(cells) + f"    solved={solved}")
```

<!-- output -->
```text
ordering      ILU(0)      ILUT(1e-2)      ILUT(1e-3)
natural    27 / 1.00       18 / 2.34       12 / 5.59    solved=True
rcm        27 / 1.00       16 / 2.45       10 / 5.48    solved=True
amd        41 / 1.00       26 / 1.98       15 / 3.23    solved=True
nd         42 / 1.00       25 / 2.02       15 / 3.40    solved=True
```

ILU(0) has the same fill under every ordering, yet AMD and ND need half
again as many iterations. With ILUT, AMD and ND store less but iterate
more; RCM is as good as or slightly better than the natural order. Under
AMD and ND many unknowns are eliminated before most of their neighbours,
so ILU(0) discards more and larger fill entries: in a separate run,
$\lVert R \rVert_F / \lVert A \rVert_F$ for $R = LU - A$ was 0.066 in the
natural order and 0.12 under AMD and ND. This matches the advice in the
book:

> If ILU(0), or some low-fill, incomplete factorization is being used,
> then it is often reported that it is generally not a good idea to
> reorder the matrix. Among candidate permutations that can be applied,
> the RCM is the most likely to yield an improvement.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6.1, p. 350

The same section notes that the benefit of reordering grows with the
accuracy of the ILU, and that on hard problems a reordered ILU may succeed
where the original ordering fails; see
[Osei-Kuffuor, Li and Saad (2015)](/reference/bibliography/#osei-kuffuor-li-saad-2015)
for orderings designed specifically for ILU. Nonsymmetric permutations
such as [ddPQ](/orderings/ddpq/) target a different problem: small pivots
rather than fill (see the zero-diagonal demo in
[chapter 3](/primer/incomplete-factorizations/#stability)).

## Where to go next

- Ordering pages: [RCM](/orderings/rcm/), [AMD](/orderings/amd/),
  [nested dissection](/orderings/nested-dissection/),
  [ddPQ](/orderings/ddpq/), [graph partitioning](/orderings/partitioning/).
- [Schur complements](/primer/schur-complements/): what to do with the
  separator unknowns.
- [SuperLU](/methods/superlu/): SciPy's sparse LU with AMD or nested
  dissection ordering, for comparison with ILU.

<References :entries='["amestoy-davis-duff-2005", "cuthill-mckee-1969", "amestoy-davis-duff-1996", "george-1973", "karypis-kumar-1998a", "saad-2003", "osei-kuffuor-li-saad-2015"]' />
