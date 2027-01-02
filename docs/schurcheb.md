# The low end of a spectrum by domain decomposition

New after version 0.3.0.

`eigen.schurcheb` computes the smallest eigenvalues of `A x = λ M x` in an interval `[a, b]`
for a sparse symmetric `A` and a symmetric positive definite `M`. It splits the graph of the
matrices into subdomains, interpolates eigenvectors of the Schur complement on their
interface at Chebyshev nodes in `[a, b]`, and factors only the subdomains. It is meant for
several processes. On one process [another solver](#choice-of-the-solver) is usually faster.

```python
from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(40, 40)
r = eigen.schurcheb(A, a=0., b=0.1, nev=15)
assert r.info["converged"] and len(r.eigenvalues) == 10
assert r.residuals.max() < 1e-6
```

`nev` is the number of smallest eigenvalues that the search aims at. It has to cover all
eigenvalues up to `b`, also those below `a`, and the result holds those in `[a, b]`.
`eigen.eigenvalue_count` with `a` below the spectrum estimates it.

If more than `nev` eigenvalues lie below `b`, or if a residual is too large, the solver warns
and `info["converged"]` is false. Pairs with a large residual stay in the result. Raise `ndom`
first, then `nnode` or `node_vectors`.

| Option | Default | Meaning |
|---|---|---|
| `ndom` | one for 500 rows, from 8 to 32 | Number of subdomains. More of them give smaller factors, a larger interface and smaller residuals. |
| `nnode` | 8 | Number of Chebyshev nodes, with one factorization each |
| `node_vectors` | `2 nev` | Vectors per node in the search space |
| `tol` | 1e-5 | Largest `‖A x − λ M x‖` of a converged pair relative to `max(\|a\|, \|b\|) ‖M x‖`, or to `‖A‖∞ ‖x‖` if that is smaller |
| `m`, `node_tol`, `maxiter` | `2 nev + 20`, 1e-8, 100 | Lanczos steps per cycle, relative tolerance and largest number of cycles at each node |
| `partition` | `"auto"` | `"kway"`, `"spectral"` or a pair `(perm, dom_ptr)`. `"spectral"` can need a factorization of the whole graph, and `"auto"` uses it where the compiled `"kway"` is missing. |

`info["relative_residuals"]` holds the errors that `tol` limits and `info["ritz_values"]` the
smallest values of the search space, up to `nev`. Those above `b` need not be accurate. In `near`
and `extreme` `tol` is an absolute limit.

The search also counts as not converged if it cannot tell on which side of `b` an eigenvalue
lies. Choose `b` in a gap of the spectrum, and `a` a little below the smallest eigenvalue,
which `eigen.extreme(A, 1)` can supply. The nodes lie in `[a, b]`, so an `a` far below it costs
accuracy.

## Distributed matrices

Pass [distributed matrices](distributed.md) `A` and `M` with the same rows on all processes:

```python
# mpiexec -n 4 python example.py
from schurilu import distributed as dist, eigen
from schurilu.utils import fd3d

K = fd3d(40, 40)
rows = dist.RowLayout.from_global_size(K.shape[0])
A = dist.matrix(K[rows.rows], layout=rows)
r = eigen.schurcheb(A, a=0., b=0.1, nev=15)
assert r.info["converged"] and r.eigenvectors.shape == (rows.nloc, 10)
```

Each process splits and factors its own rows, in about `ndom` subdomains over all processes and
at least one each. A process whose unknowns are all coupled to others has none, and
`info["ndom"]` does not count it. The interface holds the unknowns that are coupled to other processes, so
distribute the rows in a way that keeps neighbours together. The eigenvectors hold the rows of
each process.

## Choice of the solver

On one process [`eigen.near`](near.md) with a shift below the spectrum is faster where the whole
matrix is cheap to factor, and [`eigen.extreme`](extreme.md) with a preconditioner for large
problems in three dimensions. `schurcheb` suits several processes and matrices whose factors
do not fit in memory.

The method is described in [T. Xu, A. P. Austin, V. Kalantzis and Y. Saad, SIAM J. Sci.
Comput. 46 (2024)](https://doi.org/10.1137/22M1501155). Eigenvectors of the subdomains with an
eigenvalue in or close to `[a, b]` are added to the search space.
