# Approximate minimum degree

Approximate minimum degree (AMD) eliminates, at each step, a vertex with
the fewest neighbours in the current elimination graph, because that
limits the fill it can create. It works on a compact quotient graph and
replaces exact degrees by a cheap upper bound, which makes it fast even
on large irregular graphs. It is the standard fill-reducing ordering for
sparse direct solvers, and the default ordering of `reorder`.

[API reference](/reference/api/#amd)

| Property | Value |
| --- | --- |
| Matrices | Any square matrix; uses the pattern of $A + A^T$ |
| Output | New-to-old permutation `p`, applied as `A[p][:, p]` |
| Parameters | `dense=10.0`: threshold for rows treated as dense |
| Goal | Little fill in the exact factors |
| Kernels | Python and C++ (SchurILU's own implementations) |
| License | MIT |

## When to use it

Use AMD when the factorization is accurate: complete LU, SuperLU, ILUT
with a small tolerance and a large fill limit. On meshes and irregular
graphs it typically stores several times fewer entries than the natural
or RCM orderings (see the
[comparison](/orderings/#example-fill-and-iterations), where AMD cuts
the fill of complete LU from 50 to 5.4 times `A.nnz`).

For low-fill ILU, AMD does not reliably help and can slow convergence;
[Saad (2003)](/reference/bibliography/#saad-2003), §10.6.1, reports the
same for minimum degree orderings. In the comparison above, ILUT with
`droptol=1e-2` needed 21 iterations after AMD and 15 after
[RCM](/orderings/rcm/). Try both.

AMD also handles a few dense rows well, such as a global constraint or
an averaging row: it moves them to the end, where they cause no fill.

## How it works

**Elimination graph.** Eliminating vertex $v$ from the graph of a
symmetric pattern removes $v$ and connects all its neighbours into a
clique: every new edge is a fill entry. A vertex with $d_i$ neighbours
creates at most $d_i(d_i - 1)/2$ new edges, so minimum degree picks a
vertex of least degree at each step.

**Quotient graph.** Storing the cliques explicitly would need more and
more memory. AMD represents each clique by the eliminated vertex,
called an **element** $e$, and the list $L_e$ of variables it connects.
A variable $i$ then has a list $A_i$ of variable neighbours and a list
$E_i$ of adjacent elements; its neighbours in the elimination graph are
$A_i \cup \bigcup_{e \in E_i} L_e$. When $v$ is eliminated, its own
elements merge into the new element $v$ with

$$
L_v = \Bigl(A_v \cup \bigcup_{e \in E_v} L_e\Bigr) \setminus \{v\},
$$

so the graph never needs more storage than the original one.

**Approximate degree.** Recomputing exact degrees after each
elimination is the expensive part of minimum degree. AMD instead
updates, for each $i \in L_v$, an upper bound on its external degree
(the number of neighbours outside $i$'s own supervariable):

$$
\bar d_i = \min\Bigl\{\, n_k - |i|,\;\;
\bar d_i^{\,\mathrm{old}} + |L_v \setminus i|,\;\;
|A_i \setminus L_v| + |L_v \setminus i|
+ \sum_{e \in E_i \setminus \{v\}} |L_e \setminus L_v| \,\Bigr\},
$$

where $n_k$ is the number of variables not yet eliminated and $|i|$ the
size of $i$'s supervariable. The sizes $|L_e \setminus L_v|$ are
computed for all elements adjacent to $L_v$ in one pass.

**Supervariables.** Variables with the same adjacency (the same $A_i$
and $E_i$) are indistinguishable: they would be eliminated one after
the other. AMD merges them into one supervariable and outputs them
together (mass elimination).

```text
put rows with more than max(16, dense·√n) neighbours aside; they go last
d(i) ← number of neighbours of i, for each remaining variable i
while variables remain
    v ← a variable of least approximate degree
    output v and the variables merged into it
    L(v) ← variables adjacent to v directly or through v's elements
    absorb v's elements into the new element v
    for each variable i in L(v)
        remove L(v) from A(i); replace v's elements by v in E(i)
        absorb every element e of E(i) with L(e) ⊆ L(v)
        d(i) ← approximate degree bound above
    merge indistinguishable variables of L(v) into supervariables
```

SchurILU's details:

- **Graph.** Both kernels use the pattern of $A + A^T$ without the
  diagonal. Explicitly stored zeros count as edges.
- **Dense rows.** A row with more than
  $t = \max(16, \lfloor \texttt{dense}\cdot\sqrt{n} \rfloor)$ neighbours is
  removed before ordering and appended at the end, in increasing index
  order. If $t > n - 2$, no row is treated as dense. `dense` is clamped
  to $[0, n]$: a negative value acts like `0` (threshold 16), unlike
  SuiteSparse AMD where a negative value turns dense handling off. To
  turn it off, pass a value of at least $\sqrt{n}$, such as `dense=n`.
- **Absorption.** Every element whose variables all lie in $L_v$ is
  absorbed into $v$, whether or not it was adjacent to $v$ (aggressive
  absorption, always on).
- **Not SuiteSparse.** SchurILU's AMD is an independent implementation.
  It does no elimination tree post-ordering (which does not change
  fill), and its orderings may differ from SuiteSparse's. The Python and
  C++ kernels follow the same steps.

## From the literature

The algorithm is due to
[Amestoy, Davis and Duff (1996)](/reference/bibliography/#amestoy-davis-duff-1996).
The AMD user guide summarizes the minimum degree step:

> Node i is eliminated and edges are added to its neighbors so that they
> form a clique (or element). To reduce fill-in, node i is selected as
> the node of least degree in the graph.
>
> — [Amestoy, Davis and Duff (2005)](/reference/bibliography/#amestoy-davis-duff-2005), §1, p. 3

and what the approximation changes:

> Rather than keep track of the exact degree, the approximate minimum
> degree algorithm finds an upper bound on the degree that is easier to
> compute. For nodes of least degree, this bound tends to be tight.
>
> — [Amestoy, Davis and Duff (2005)](/reference/bibliography/#amestoy-davis-duff-2005), §1, p. 3

SchurILU's `dense` parameter follows the same rule as the guide's
`Control[AMD_DENSE]` for nonnegative values:

> … rows/columns with more than Control[AMD_DENSE]√n entries are
> ignored during the ordering, and placed last in the output order. …
> Rows/columns with 16 or fewer off-diagonal entries are never
> considered "dense."
>
> — [Amestoy, Davis and Duff (2005)](/reference/bibliography/#amestoy-davis-duff-2005), §4.1, p. 6

## Usage

The example adds one dense row and column to a 5-point Laplacian on a
$40 \times 40$ grid: vertex 0 is coupled to every other vertex. In the
natural ordering vertex 0 is eliminated first, which fills the whole
matrix. AMD moves it to the end.

```python
import numpy as np
import scipy.sparse as sp
import schurilu as si
from schurilu.utils import fd3d

G = fd3d(40, 40)
m = G.shape[0]
border = sp.csr_matrix(np.ones((1, m)))
A = sp.bmat([[sp.identity(1) * (m + 1), border], [border.T, G]], format="csr")
n = A.shape[0]                  # vertex 0 is coupled to all other vertices

for name, p in [("natural", np.arange(n)),
                ("amd", si.amd(A)),
                ("amd dense=n", si.amd(A, dense=n))]:
    LU = si.ilut(si.permute(A, p), droptol=0, lfil=n)
    where = int(np.flatnonzero(p == 0)[0])
    fill = si.factor_nnz(LU) / A.nnz
    print(f"{name:12s} vertex 0 at {where:4d}  LU fill={fill:6.2f}")
```

<!-- output -->
```text
natural      vertex 0 at    0  LU fill=232.15
amd          vertex 0 at 1600  LU fill=  3.94
amd dense=n  vertex 0 at 1564  LU fill=  3.94
```

With the default `dense=10`, the threshold is
$\max(16, \lfloor 10\sqrt{1601} \rfloor) = 400$ neighbours, so vertex 0
(1600 neighbours) is set aside and placed last. With `dense=n`, AMD
orders it with the others; its large degree still keeps it near the end
and the fill is the same, but the ordering does more work, which is
noticeable in Python mode.

To use AMD before an incomplete factorization, permute once and factor
the permuted matrix:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(12, 12, 12)
b = np.random.default_rng(0).standard_normal(A.shape[0])
p = si.amd(A)                   # same as si.reorder(A) or si.reorder(A, "amd")
B = si.permute(A, p)
for name, C, c in [("natural", A, b), ("amd", B, b[p])]:
    M = si.ilut(C, droptol=1e-3, lfil=50)
    history = []
    si.fgmres(C, c, M=M, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:8s} fill={si.factor_nnz(M) / A.nnz:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
natural  fill=7.11  iterations=7
amd      fill=4.84  iterations=7
```

Here AMD saves about a third of the storage of the accurate ILUT at the
same number of iterations.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Square matrix, sparse or dense. Only its pattern is used. |
| `dense` | `10.0` | Rows with more than `max(16, int(dense * sqrt(n)))` neighbours are ordered last. Must be finite; clamped to `[0, n]`. |
| `backend` | current default | `"python"` or `"cpp"`; see [kernels](/guide/backends/). |

`amd` returns an `int64` array `p` of length $n$.

<References :entries='["amestoy-davis-duff-1996", "amestoy-davis-duff-2005", "saad-2003"]' />
