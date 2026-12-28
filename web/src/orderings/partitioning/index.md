# Graph partitioning

A graph partitioner splits the vertices of the matrix graph into $k$
parts of about equal size while cutting as few edges as possible. In
matrix terms, it finds a permutation that makes the matrix nearly block
diagonal with $k$ blocks. SchurILU has a multilevel k-way partitioner in
C++ (in the style of METIS), recursive spectral bisection in Python, and
two multilevel orderings built on them that order $k$ independent
domains first and the interface last, level by level, as
[GeMSLR](/methods/gemslr/) needs.

[API reference](/reference/api/#spectral_kway)

| Function | Returns | Kernels |
| --- | --- | --- |
| `kway_partition(A, k)` | Part label per vertex | C++ only |
| `spectral_kway(A, k)` | Part label per vertex | Python and SciPy |
| `multilevel_partition_kway(A, nlev, k)` | `p`, `lev_ptr`, `nlev` (and `dom_ptr`) | C++ only (spectral fallback) |
| `multilevel_partition(A, nlev, k)` | `p`, `lev_ptr`, `nlev` | Python and SciPy |
| `partition_edge_cut(A, part)` | Number of cut edges | Python |

`spectral_kway` and `multilevel_partition` are exported by `schurilu`.
Import `kway_partition`, `multilevel_partition_kway` and
`partition_edge_cut` from `schurilu.reordering`; this page documents
their parameters. All of them use the pattern of $A + A^T$ with unit
vertex and edge weights. License: MIT.
[`schurilu.parallel.GeMSLR`](/guide/parallel/) partitions graphs of 16,384
or more vertices with a separate threaded k-way partitioner, which is LGPL-2.1-only (see [license](/reference/license/)).

## When to use it

- **GeMSLR** with the default `partition="auto"` calls
  `multilevel_partition_kway` when the compiled extension is available,
  and `multilevel_partition` otherwise; `"kway"` or `"spectral"` forces
  one. Call them yourself to inspect or reuse the hierarchy, and pass it
  as `GeMSLR(A, p=p, lev_ptr=lev_ptr)`.
- **Domain decomposition and two-level methods.** Ordering the interior
  of each part first and the boundary last gives a block-diagonal leading
  block, whose blocks can be factored independently, and a small
  interface for a [Schur complement](/methods/partial-ilu/).
- **Distributing work.** Balanced parts with a small cut also balance
  load and limit communication in parallel matrix-vector products.

Prefer the multilevel partitioner (`kway_partition`): on the irregular
graph below it cut about half as many edges as spectral bisection. Use
the spectral one when the extension is missing or when you want a
pure-Python result.

## How it works

The **edge cut** of a partition `part` (a part label `part[v]` for each
vertex) is the number of edges whose ends lie in different parts. The
partitioners minimize it subject to balance: with $n$ vertices and
$k$ parts, each part should hold about $n/k$ vertices.

### Multilevel k-way partitioning

`kway_partition` follows the multilevel scheme of
[Karypis and Kumar (1998a)](/reference/bibliography/#karypis-kumar-1998a)
and [(1998b)](/reference/bibliography/#karypis-kumar-1998b), in three
phases.

**Coarsening.** A matching pairs adjacent vertices; each pair collapses
into one coarse vertex whose weight is the sum of the two, and parallel
edges merge into one edge whose weight is the sum. Heavy-edge matching
pairs each vertex with the free neighbour across the heaviest edge, so
heavy edges disappear inside coarse vertices and the coarse graph
carries less edge weight that could be cut. Repeating this gives a
sequence of graphs $G_0, G_1, \dots, G_m$ of decreasing size.

**Initial partition.** The coarsest graph is small, so several attempts
are affordable. For a bisection, a region is grown breadth-first from a
random vertex until it holds its share of the weight; this is repeated
several times and the best result after refinement is kept. A k-way
partition of the coarsest graph is computed by recursive bisection.

**Uncoarsening.** The partition is projected back one level at a time
(each fine vertex takes the part of its coarse vertex) and refined.
For a bisection, refinement uses Fiduccia–Mattheyses (FM) passes. The
gain of vertex $v$ is the decrease of the cut when $v$ changes side,

$$
g_v = \sum_{\substack{(v,u) \in E \\ \texttt{part}[u] \ne \texttt{part}[v]}} w(v,u)
    - \sum_{\substack{(v,u) \in E \\ \texttt{part}[u] = \texttt{part}[v]}} w(v,u),
$$

and a pass repeatedly moves the boundary vertex of largest gain from
the heavier side, locks it, and at the end rolls back to the best cut
seen ([Fiduccia and Mattheyses, 1982](/reference/bibliography/#fiduccia-mattheyses-1982)).
Unlike Kernighan–Lin, which swaps pairs of vertices, FM moves one vertex
at a time. For $k$ parts, a greedy boundary refinement moves vertices to the
neighbouring part they are most connected to when that lowers the cut
and keeps the parts balanced.

```text
G(0) ← graph of A + Aᵀ, unit weights
l ← 0
while G(l) is larger than the target size
    match vertices along heavy edges; contract the pairs → G(l+1);  l ← l + 1
part ← partition of G(l): grown bisections (k = 2) or recursive bisection (k > 2)
while l > 0
    balance and refine part on G(l)       # FM passes or greedy k-way moves
    project part to G(l−1);  l ← l − 1
balance and refine part on G(0)
repeat ncuts times from new random choices; return the best balanced part
```

SchurILU's details:

- **Methods.** `method="kway"` runs the scheme above on $k$ parts.
  `method="recursive"` bisects recursively, each bisection a full
  multilevel run. `"auto"` (default) uses recursive bisection for
  $k < 8$ and k-way otherwise.
- **Balance.** The imbalance tolerance is
  $u = 1 + \texttt{ufactor}/1000$: with the default `ufactor=30`, parts
  may exceed $n/k$ by about 3% (rounded up to whole vertices). Recursive
  bisection applies $u$ to each bisection.
- **Coarsening.** Vertices are visited low degree first, with a small
  random perturbation. On the input graph all edges weigh 1, so a vertex
  takes its first free neighbour. Vertices left without a free
  neighbour can be paired through a common neighbour, as in METIS 5.
  Bisection coarsens to about 20 vertices; k-way to
  $\max(n / (40 \lfloor \log_2 k \rfloor), 30k)$. Coarsening also stops
  when a level shrinks the graph by less than 15%.
- **Refinement.** At most `niter` passes per level. An FM pass stops
  after $\min(\max(n/100, 15), 100)$ moves without improvement.
- **`contig=True`** keeps the largest connected piece of each part and
  moves the other pieces, smallest first, to the neighbouring part they
  are most connected to. Only the k-way method does this; recursive
  bisection ignores `contig`, so with `method="auto"` it acts only for
  $k \ge 8$. Pieces with no neighbouring part, in a disconnected graph,
  stay where they are.
- **Randomness.** All random choices come from a generator seeded by
  `seed`, so a given seed always gives the same partition. With
  $k \ge n$, every vertex gets its own part.
- The implementation is SchurILU's own C++ code. It follows METIS 5 in
  several choices but does not call METIS and does not reproduce its
  results.

### Spectral bisection

`spectral_kway` uses the graph Laplacian $L = D - W$, where $W$ is the
0/1 adjacency matrix and $D$ the diagonal of vertex degrees. For a
vector $x$,

$$
x^T L x = \sum_{(i,j) \in E} (x_i - x_j)^2 ,
$$

so for $x = \pm 1$ on the two sides of a bisection, $x^T L x$ is four
times the cut. Relaxing $x$ to real values orthogonal to the constant
vector, the minimizer of $x^T L x / x^T x$ is the **Fiedler vector**,
the eigenvector of the second smallest eigenvalue of $L$
([Pothen, Simon and Liou, 1990](/reference/bibliography/#pothen-simon-liou-1990)).
Sorting its entries and cutting at the right position gives a bisection
with a small cut.

SchurILU's details:

- **Uneven splits.** To get $k$ parts, each bisection sends
  $\lfloor k/2 \rfloor$ parts' worth of vertices (rounded) to one side
  and the rest to the other, then recurses with $\lfloor k/2 \rfloor$
  and $\lceil k/2 \rceil$ parts. Part sizes are exact up to rounding.
- **Components.** Connected components are assigned whole while they
  fit the target size; only a component that straddles the split is cut,
  by its own Fiedler vector. The vertices with the largest entries (after
  fixing the sign of the vector) go to the first side.
- **Eigensolver.** Dense `numpy.linalg.eigh` for components with at most
  32 vertices; otherwise SciPy's `eigsh` for the smallest eigenvalues
  from a seeded start vector, then shift-invert near zero if that does
  not converge, and as a last resort a seeded random vector, with a
  warning.
- Only nonzero entries count as edges. Labels are `int32`.

### Multilevel orderings

`multilevel_partition_kway` and `multilevel_partition` turn a
partitioner into a multilevel ordering. At each level the remaining
vertices are split into $k$ parts; every vertex with a neighbour in
another part goes into the separator; the other vertices, the interior,
are numbered next; and the separator becomes the graph of the next
level:

```text
R ← all vertices;  p ← ();  lev_ptr ← (0)
while length(lev_ptr) < nlev and |R| > max(minsep, k)
    partition the graph on R into k parts
    S ← vertices of R with a neighbour in another part
    if S = R or S = ∅: stop
    append R \ S to p;  append length(p) to lev_ptr;  R ← S
append R to p;  append n to lev_ptr
```

The permuted matrix `A[p][:, p]` then has the nested form

$$
\begin{pmatrix} B_0 & F_0 \\ E_0 & C_0 \end{pmatrix},
\qquad B_0 = \operatorname{diag}\bigl(B_0^{(1)}, \dots, B_0^{(k)}\bigr),
$$

where the blocks of $B_0$ are the interiors of the $k$ parts, with no
coupling between them, and $C_0$, the separator, has the same structure
again. Level $\ell$ occupies positions `lev_ptr[ℓ]` up to, but not
including, `lev_ptr[ℓ+1]`.

- The separator contains both ends of every cut edge. It is larger than
  a minimal vertex separator, but needs no extra step.
- `multilevel_partition_kway` numbers the interior part by part and,
  with `return_domains=True`, also returns `dom_ptr`: the start of each
  domain of each partitioned level, in global positions, followed by the
  end of the last one. The last level has no domains.
- `multilevel_partition` (spectral) numbers each level's interior in
  increasing original index, not part by part. The diagonal block of a
  level is still block diagonal up to a permutation.
- `minsep` is raised to at least `k`. The returned number of levels can
  be smaller than `nlev`, when the separator gets small or no split is
  possible. With an empty separator, both number all remaining vertices
  as the last level; the C++ version orders them part by part, the
  spectral one by increasing original index.

## From the literature

Karypis and Kumar describe the multilevel scheme:

> The graph G is first coarsened down to a few hundred vertices, a
> bisection of this much smaller graph is computed, and then this
> partition is projected back towards the original graph (finer graph).
> At each step of the graph uncoarsening, the partition is further
> refined.
>
> — [Karypis and Kumar (1998a)](/reference/bibliography/#karypis-kumar-1998a), §2.1, preprint p. 4

Saad's book states recursive spectral bisection:

> The Recursive Spectral Bisection (RSB) algorithm consists of sorting
> the components of the Fiedler vector and assigning the first half of
> the sorted vertices to the first subdomain and the second half to the
> second subdomain.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §14.6.3, p. 506

The multilevel orderings follow the level-by-level scheme of parGeMSLR;
SchurILU derives each level's separator from the edge cut of a vertex
partition, as described above:

> The multilevel partitioner then proceeds to the next level, l = 1, and
> applies the p-way vertex partitioner to the induced subgraph associated
> with the vertex separator at level l = 0.
>
> — [Xu et al. (2022)](/reference/bibliography/#xu-et-al-2022), §3.2, arXiv v1, p. 5

## Usage

Partition the irregular graph of the [RCM example](/orderings/rcm/#usage)
(1500 random points, joined when closer than 0.04) into 4 and 16 parts
with each method, and compare cut and part sizes:

```python
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import schurilu as si
from schurilu.reordering import kway_partition, partition_edge_cut

points = np.random.default_rng(0).random((1500, 2))
i, j = cKDTree(points).query_pairs(0.04, output_type="ndarray").T
n = len(points)
W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
A = ((W + W.T) + sp.identity(n)).tocsr()

for k in [4, 16]:
    for name, part in [("kway", kway_partition(A, k, method="kway")),
                       ("recursive", kway_partition(A, k, method="recursive")),
                       ("spectral", si.spectral_kway(A, k))]:
        sizes = np.bincount(part, minlength=k)
        print(f"k={k:2d}  {name:9s}  cut={partition_edge_cut(A, part):3d}  "
              f"part sizes {sizes.min()}-{sizes.max()}")
```

<!-- output -->
```text
k= 4  kway       cut= 66  part sizes 356-387
k= 4  recursive  cut= 56  part sizes 368-381
k= 4  spectral   cut=115  part sizes 375-375
k=16  kway       cut=230  part sizes 80-97
k=16  recursive  cut=245  part sizes 89-96
k=16  spectral   cut=434  part sizes 93-94
```

The two multilevel methods cut about half as many edges as spectral
bisection, using their 3% balance allowance; spectral bisection gives
equal parts. Recursive bisection wins at $k = 4$ and k-way at $k = 16$,
which is the choice `method="auto"` makes. In our runs the multilevel
partitioners were also much faster than the spectral one.

Regular grids are different: there the Fiedler vector follows the grid
lines. On a $40 \times 24$ grid, spectral bisection cut 64 edges for
$k = 4$ and 192 for $k = 16$, the cuts of a 2 × 2 and a 4 × 4 split
into rectangles, against 68 and 197 for the k-way method. On square
grids the second eigenvalue of $L$ is repeated, so the Fiedler vector,
and the spectral partition, is not unique.

A three-level ordering with 4 domains per level, its domain pointers,
and its use in GeMSLR:

```python
import numpy as np
import schurilu as si
from schurilu.reordering import multilevel_partition_kway
from schurilu.utils import fd3d

A = fd3d(40, 24)
p, lev_ptr, nlev, dom_ptr = multilevel_partition_kway(
    A, nlev=3, k=4, return_domains=True)
print("levels: ", nlev, lev_ptr.tolist())
print("domains:", dom_ptr.tolist())

B = si.permute(A, p)
interior = B[:lev_ptr[1], :lev_ptr[1]].tocoo()          # level 0
domain = np.searchsorted(dom_ptr, np.arange(lev_ptr[1]), side="right")
print("couplings between level-0 domains:",
      int(np.sum(domain[interior.row] != domain[interior.col])))

M = si.GeMSLR(A, p=p, lev_ptr=lev_ptr)
b = np.random.default_rng(0).standard_normal(A.shape[0])
x, info = si.fgmres(A, b, M=M, tol=1e-8)
print(M.partition, M.nlev, info)
```

<!-- output -->
```text
levels:  3 [0, 812, 950, 960]
domains: [0, 214, 404, 620, 812, 848, 883, 916, 950]
couplings between level-0 domains: 0
custom 3 0
```

Level 0 holds 812 interior vertices in four domains of 190 to 216
vertices with no coupling between them. Its separator (148 vertices) is
split again into four domains and a final interface of 10 vertices.
`M.partition` reports `"custom"` for a supplied hierarchy.

### Parameters

`kway_partition(A, k, *, method="auto", ufactor=30.0, niter=10, ncuts=1, seed=0, contig=False)`

| Parameter | Default | Meaning |
| --- | --- | --- |
| `k` | required | Number of parts, at least 1. |
| `method` | `"auto"` | `"kway"`, `"recursive"`, or `"auto"` (recursive for `k < 8`). |
| `ufactor` | `30.0` | Allowed imbalance in thousandths: parts may exceed `n / k` by the factor `1 + ufactor / 1000`. |
| `niter` | `10` | Refinement passes per level, at least 1. |
| `ncuts` | `1` | Independent multilevel runs; the best balanced one is kept. |
| `seed` | `0` | Seed of the internal random generator, in `[0, 2**64)`. |
| `contig` | `False` | Reassign disconnected pieces of parts (k-way method only). |

It returns an `int64` array of labels in `0, …, k−1` and raises
`RuntimeError` without the compiled extension.

`multilevel_partition_kway(A, nlev=2, k=4, minsep=16, *, method="auto", ufactor=30.0, niter=10, ncuts=1, seed=0, contig=False, return_domains=False)`

| Parameter | Default | Meaning |
| --- | --- | --- |
| `nlev` | `2` | Maximum number of levels, at least 1. |
| `k` | `4` | Parts per level, at least 2. |
| `minsep` | `16` | Stop when at most `max(minsep, k)` vertices remain. |
| `method`, `ufactor`, `niter`, `ncuts`, `seed`, `contig` | as above | Passed to the partitioner; each level derives its own seed from `seed`. |
| `return_domains` | `False` | Also return `dom_ptr`. |

It returns `(p, lev_ptr, nlev)`, or `(p, lev_ptr, nlev, dom_ptr)` with
`return_domains=True`. Without the extension it warns and returns
`multilevel_partition(A, nlev, k, minsep)`, or raises `RuntimeError` if
`return_domains=True`.

`spectral_kway(A, k)` takes `k >= 1` and returns `int32` labels.
`multilevel_partition(A, nlev=2, k=4, minsep=16)` returns
`(p, lev_ptr, nlev)` with the same meaning as above.
`partition_edge_cut(A, part)` counts the undirected edges of the stored
pattern of $A + A^T$, without the diagonal, whose ends have different
labels.

<References :entries='["karypis-kumar-1998a", "karypis-kumar-1998b", "fiduccia-mattheyses-1982", "pothen-simon-liou-1990", "saad-2003", "xu-et-al-2022"]' />
