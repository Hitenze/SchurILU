# The low end of a spectrum by domain decomposition

`eigen.schurcheb` computes the smallest eigenvalues of `A x = λ M x` in an interval `[a, b]`
for a sparse symmetric `A` and a symmetric positive definite `M`. It splits the graph of the
matrices into subdomains, interpolates eigenvectors of the Schur complement on their
interface at Chebyshev nodes in `[a, b]`, and factors only the subdomains.

```python
from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(40, 40)
r = eigen.schurcheb(A, a=0., b=0.1, neig=15)
assert r.info["converged"] and len(r.eigenvalues) == 10
assert r.residuals.max() < 1e-6
```

`neig` is the number of smallest eigenvalues that the search aims at. It has to cover all
eigenvalues up to `b`, and the result holds those in `[a, b]`. If `[a, b]` holds more, or if a
residual is too large, the solver warns and `info["converged"]` is false.

| Option | Default | Meaning |
|---|---|---|
| `ndom` | 8 | Number of subdomains. More of them have smaller factors and a larger interface. |
| `nnode` | 8 | Number of Chebyshev nodes, with one factorization each |
| `node_vectors` | `2 neig` | Vectors per node in the search space |
| `m`, `tol`, `maxiter` | `2 neig`, 1e-8, 100 | Lanczos steps per cycle, tolerance and cycles at each node |
| `residual_tol` | 1e-5 | Largest `‖A x − λ M x‖ / (max(\|a\|, \|b\|) ‖M x‖)` of a converged pair |
| `partition` | `"auto"` | `"kway"`, `"spectral"` or a pair `(perm, dom_ptr)` |

For a more accurate result raise `nnode` or `node_vectors`. `info["relative_residuals"]` holds the
errors that `residual_tol` limits and `info["ritz_values"]` all `neig` values.

## Distributed matrices

Pass [distributed matrices](distributed.md) `A` and `M` with the same rows on all processes:

```python
# mpiexec -n 4 python example.py
from schurilu import distributed as dist, eigen
from schurilu.utils import fd3d

K = fd3d(40, 40)
rows = dist.RowLayout.from_global_size(K.shape[0])
A = dist.matrix(K[rows.rows], layout=rows)
r = eigen.schurcheb(A, a=0., b=0.1, neig=15)
assert r.info["converged"] and r.eigenvectors.shape == (rows.nloc, 10)
```

Each process splits and factors its own rows, in about `ndom` subdomains over all processes and
at least one each. The interface holds the unknowns that are coupled to other processes, so
distribute the rows in a way that keeps neighbours together. The eigenvectors hold the rows of
each process.

## Choice of the solver

[`eigen.near`](near.md) with a shift below the spectrum is faster where a factorization of
the whole matrix is cheap, as for most matrices on one process.

The method is described in [T. Xu, A. P. Austin, V. Kalantzis and Y. Saad, SIAM J. Sci.
Comput. 46 (2024)](https://doi.org/10.1137/22M1501155). Eigenvectors of the subdomains with an
eigenvalue in or close to `[a, b]` are added to the search space.
