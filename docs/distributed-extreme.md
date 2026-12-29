# Extreme eigenpairs over MPI

`schurilu.eigen.mpi.extreme` is [`eigen.extreme`](extreme.md) for operators
distributed over a [RowLayout](distributed.md), with the same methods,
options and stopping rules.

Use the same arguments on each rank, except that the operator
and the optional starting vector `v0` each hold local rows.

```python
import numpy as np
from schurilu import distributed as dist, eigen

rows = dist.RowLayout.from_global_size(51)
d = np.maximum(0., np.arange(rows.start, rows.stop) - 2.)
A = dist.RowOperator(rows, lambda x: d*x)
r = eigen.mpi.extreme(A, k=3, m=15, tol=1e-9)
assert r.converged
assert r.local_eigenvectors.shape == (rows.nloc, 3)
np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-9)
# Call this on every rank only if root needs a complete copy.
V_root = r.gather_vectors(root=0)
```

The MPI solver takes its communicator from `A.layout`. Random directions
derive from `seed` and global row numbers, so changing the partition does
not change them. Rounding in reductions may still change the iterations.
The tridiagonal or restart projection is solved on rank zero. Krylov
vectors and the final eigenvectors remain distributed. The MPI result
unpacks as `(eigenvalues, local_eigenvectors)`.

Pass `A` and `M` on compatible row layouts, local rows of
`v0` and `constraints`, and a preconditioner acting on local rows.
A plain local matrix or solve callback applies a block Jacobi step.
A row operator can exchange remote data. Only small projected matrices,
factorizations and decisions on ranks and active columns are replicated.
For a real operator and complex input, the driver applies the operator
separately to real and imaginary parts.

With `allow_dense=True` the dense path uses quadratic storage on every rank.
The iterative path stores local rows of the basis and a replicated projection.
Large values of `k` or `m` can also make this storage quadratic.
