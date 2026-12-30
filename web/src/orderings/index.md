# Orderings and partitioning

An ordering renumbers the unknowns and equations of $Ax = b$ before a
factorization. It does not change the solution, but it changes how much
fill an incomplete factorization creates, which entries it drops, how
stable its pivots are, and how much of the work can run in parallel.
SchurILU provides fill-reducing orderings (RCM, AMD, nested dissection),
a nonsymmetric ordering for diagonal dominance (ddPQ), and graph
partitioners that split a matrix into independent blocks and an
interface.

[API reference](/reference/api/#reorder)

| Function | What it returns |
| --- | --- |
| [`rcm`](/orderings/rcm/) | Reverse Cuthill–McKee permutation `p` |
| [`amd`](/orderings/amd/) | Approximate minimum degree permutation `p` |
| [`nested_dissection`](/orderings/nested-dissection/) | Nested dissection permutation `p` |
| `reorder` | One of the three above, chosen by name |
| [`ddpq`](/orderings/ddpq/) | Row and column permutations `p`, `q` and a block size `nB` |
| [`spectral_kway`, `kway_partition`](/orderings/partitioning/) | A part label for each vertex |
| [`multilevel_partition`, `multilevel_partition_kway`](/orderings/partitioning/#multilevel-orderings) | A permutation and level pointers |
| `permute` | The permuted matrix `A[p][:, q]` |
| `connected_components`, `unweighted_laplacian` | Graph helpers |

`kway_partition` and `multilevel_partition_kway` are not exported by
`schurilu`; import them from `schurilu.reordering`.

## Why orderings matter for ILU

**Fill.** Eliminating an unknown couples all of its remaining
neighbours. If a vertex with many neighbours comes first, the factors
become dense at once; if it comes last, eliminating it adds no fill.
Orderings from sparse direct methods ([AMD](/orderings/amd/),
[nested dissection](/orderings/nested-dissection/)) choose the
elimination order to keep the exact factors sparse. For an incomplete
factorization, fewer fill entries also means fewer entries to drop, so
the factors stay closer to the exact ones.

**Accuracy and stability.** An ordering also decides which entries
become pivots and in which order rows are combined. A banded ordering
such as [RCM](/orderings/rcm/) keeps each row's updates local, which
tends to help low-fill ILU. A nonsymmetric ordering such as
[ddPQ](/orderings/ddpq/) moves large entries to the diagonal and defers
rows with poor pivots to a Schur complement.

**Parallelism.** Nested dissection and
[graph partitioning](/orderings/partitioning/) order independent blocks
first and their separators last. The blocks can then be factored at the
same time, and the separator becomes a smaller interface problem, as in
[partial ILU](/methods/partial-ilu/), [ARMS](/methods/arms/) and
[GeMSLR](/methods/gemslr/).

The ILU routines do not take an ordering argument: you permute the
matrix yourself, as below. [`superlu`](/methods/superlu/) takes
`ordering=` (default `"nd"`, also `"amd"`, `"rcm"` or `"natural"`) or an
explicit `perm=`. ARMS calls ddPQ internally, and GeMSLR calls the
multilevel partitioners.

## Permutation conventions

Every ordering in SchurILU returns **new-to-old** index arrays: `p[k]` is
the original index of the unknown placed at position `k`. The permuted
matrix is

$$
B = A[p][:,\, q], \qquad B_{kl} = A_{p_k,\, q_l},
$$

that is, $B = P A Q^T$ with $P = I[p, :]$ and $Q = I[q, :]$. The
symmetric orderings (RCM, AMD, nested dissection, the multilevel
partitioners) return one array and use $q = p$. ddPQ returns two.

To solve $Ax = b$ through $B$:

1. permute the right-hand side, $c = b[p]$;
2. solve $By = c$;
3. scatter the result back, `x[q] = y`.

The inverse permutation `pinv = np.argsort(p)` (or `pinv[p] = np.arange(n)`)
maps old indices to new ones, and `permute(B, pinv)` gives back `A` for a
symmetric ordering.

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import schurilu as si
from schurilu.utils import fd3d

# shifted Laplacian (diagonal 0.5, neighbours -1) plus random nonsymmetric entries
A = fd3d(10, 10, shift=3.5) + sp.random(100, 100, density=0.02, random_state=0)
n = A.shape[0]
x_true = np.random.default_rng(0).random(n)
b = A @ x_true

p = si.rcm(A)                       # symmetric: q = p
B = si.permute(A, p)                # B = A[p][:, p]
x = np.empty(n)
x[p] = spsolve(B.tocsc(), b[p])
print("rcm ", np.allclose(x, x_true), (si.permute(B, np.argsort(p)) != A).nnz)

p, q, nB = si.ddpq(A, tol=0.5)      # nonsymmetric: rows by p, columns by q
B = si.permute(A, p, q)             # B = A[p][:, q]
x = np.empty(n)
x[q] = spsolve(B.tocsc(), b[p])
print("ddpq", np.allclose(x, x_true), bool(np.any(p != q)))
```

<!-- output -->
```text
rcm  True 0
ddpq True True
```

To precondition the original system with a factorization of the
permuted matrix, wrap the permutation around the solve:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
p = si.rcm(A)
M = si.ilut(si.permute(A, p), droptol=1e-3, lfil=20)

def apply(r):
    z = np.empty_like(r)
    z[p] = M.solve(r[p])
    return z

x, info = si.fgmres(A, b, M=apply, tol=1e-8)
print(info, np.linalg.norm(b - A @ x) / np.linalg.norm(b) < 1e-8)
```

<!-- output -->
```text
0 True
```

A Python callable runs in Python at each application. To keep the
iteration in C++, solve the permuted system instead, as in the
[example below](#example-fill-and-iterations).

## Helpers

- `permute(A, perm, q=None, *, backend=None)` returns `A[perm][:, q]` as
  CSR. Omitting `q` uses `perm` for both axes. Both arrays are checked to
  be permutations.
- `reorder(A, method="amd", **kwargs)` calls `rcm`, `amd` or
  `nested_dissection` by name (`"rcm"`, `"amd"`, `"nd"` or
  `"nested_dissection"`, any case) and forwards keyword arguments such as
  `dense=`, `leaf_size=` or `backend=`.
- `connected_components(A)` returns a list of components of the
  symmetrized graph, each a list of vertices in breadth-first order,
  starting at the smallest unused vertex.
- `unweighted_laplacian(A)` returns `(L, W, D)`: the graph Laplacian
  $L = D - W$, the 0/1 adjacency matrix $W$ of the symmetrized pattern
  without the diagonal, and the degree matrix $D$.

```python
import numpy as np
import scipy.sparse as sp
import schurilu as si
from schurilu.utils import fd3d

A = sp.block_diag([fd3d(3, 2), fd3d(4)], format="csr")   # two blocks
print(si.connected_components(A))
L, W, D = si.unweighted_laplacian(A)
print(D.diagonal(), abs(L @ np.ones(10)).max())
```

<!-- output -->
```text
[[0, 1, 3, 2, 4, 5], [6, 7, 8, 9]]
[2. 3. 2. 2. 3. 2. 1. 2. 2. 1.] 0.0
```

RCM, AMD, nested dissection and the partitioners work on the pattern of
$A + A^T$ with the diagonal removed; numerical values do not matter.
ddPQ works on the magnitudes of the entries of each row. RCM, AMD,
nested dissection, the k-way partitioners and `partition_edge_cut` use
the stored pattern, so explicitly stored zeros count as edges.
`connected_components`, `unweighted_laplacian` and the spectral
partitioners use only nonzero entries.

## Comparing the orderings

| Ordering | Symmetric | Uses values | Goal | Typical use |
| --- | --- | --- | --- | --- |
| [RCM](/orderings/rcm/) | Yes | No | Small bandwidth and profile | Low-fill ILU, ILU(k), scrambled inputs |
| [AMD](/orderings/amd/) | Yes | No | Little fill in exact factors | Accurate ILUT, complete LU, SuperLU |
| [Nested dissection](/orderings/nested-dissection/) | Yes | No | Little fill, short elimination tree | Meshes, accurate factorizations, parallel elimination |
| [ddPQ](/orderings/ddpq/) | No | Yes | Diagonally dominant leading block | ARMS, partial ILU of hard nonsymmetric matrices |
| [k-way and spectral partitioning](/orderings/partitioning/) | Yes | No | Balanced parts, small edge cut | GeMSLR, domain decomposition |

## Example: fill and iterations

The 5-point Laplacian on a $40 \times 40$ grid, numbered at random,
stands in for a mesh with an arbitrary numbering. The table reports the
fill ratio `factor_nnz(M) / A.nnz` and the number of FGMRES iterations
for two ILUT settings, and the fill of the complete LU factorization
(`droptol=0`, `lfil=n`). The row `grid` undoes the scrambling and
recovers the lexicographic grid numbering.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

grid = fd3d(40, 40)
n = grid.shape[0]
scramble = np.random.default_rng(0).permutation(n)
A = si.permute(grid, scramble)          # same matrix, random numbering
b = np.random.default_rng(0).standard_normal(n)

orderings = {"natural": np.arange(n), "grid": np.argsort(scramble)}
for method in ["rcm", "amd", "nd"]:
    orderings[method] = si.reorder(A, method)

print("ordering  ILUT(1e-2,10)  ILUT(1e-3,50)  LU fill")
for name, p in orderings.items():
    B = si.permute(A, p)
    row = f"{name:8s}"
    for droptol, lfil in [(1e-2, 10), (1e-3, 50)]:
        M = si.ilut(B, droptol=droptol, lfil=lfil)
        history = []
        si.fgmres(B, b[p], M=M, tol=1e-8, restart=30, callback=history.append)
        row += f"  {si.factor_nnz(M) / A.nnz:5.2f} {len(history):4d}   "
    LU = si.ilut(B, droptol=0, lfil=n)
    row += f"{si.factor_nnz(LU) / A.nnz:6.2f}"
    print(row)
```

<!-- output -->
```text
ordering  ILUT(1e-2,10)  ILUT(1e-3,50)  LU fill
natural    2.63   20      5.02    9    50.53
grid       2.51   18      5.10   10    16.13
rcm        2.45   13      4.26    8    11.28
amd        2.31   21      3.98    8     5.38
nd         2.31   20      4.00    9     6.02
```

Three things stand out:

- **Complete LU** depends strongly on the ordering. The random numbering
  stores 50 times the entries of $A$; AMD and nested dissection store
  about 5 to 6 times.
- **Loose ILUT** (`droptol=1e-2`, `lfil=10`) stores about the same amount
  under every ordering; AMD and nested dissection store the least. The
  iteration count differs: RCM needs 13 iterations and the others 18
  to 21.
- **Tighter ILUT** (`droptol=1e-3`, `lfil=50`) behaves more like a direct
  method: RCM, AMD and nested dissection store 4.0 to 4.3 times `A.nnz`
  against 5.0 or 5.1 for the natural and grid orderings, with the same number
  of iterations or up to two fewer.

This matches the general experience reported in the literature (below):
reordering helps most when the factorization is accurate, and RCM is the
safe choice for low-fill ILU.

## From the literature

Saad's book explains why orderings designed for direct solvers need care
with incomplete factorizations:

> A difficulty with such methods, whether in the context of direct or
> iterative solvers, is that a good ordering for reducing fill-in may
> lead to factors of poor numerical quality.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6, p. 350

After experiments with RCM, minimum degree and nested dissection under
ILUT, it concludes:

> This conclusion, namely that reordering is most beneficial when
> relatively accurate factorizations are computed, is borne out by other
> experiments in the literature…
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6.1, p. 352

Osei-Kuffuor, Li and Saad give the same motivation for using
fill-reducing orderings with ILU:

> However, for poorly structured matrices, ILU factorizations could
> generate significant fill-in, making the resulting L and U factors
> dense and hence inefficient as preconditioners.
>
> — [Osei-Kuffuor, Li and Saad (2015)](/reference/bibliography/#osei-kuffuor-li-saad-2015), §1, preprint p. 1

<References :entries='["saad-2003", "osei-kuffuor-li-saad-2015"]' />
