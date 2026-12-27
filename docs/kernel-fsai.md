# Geometry-based FSAI

```python
import numpy as np
import schurilu as si
from schurilu import kernels

X = np.linspace(0., 1., 500)[:, None]
K = kernels.matrix(X, kind="matern32", length_scale=.2, noise=.03)
P = kernels.fsai(K, neighbors=12, batch_size=64)
x, info = si.pcg(K, np.cos(4*X[:, 0]), M=P, tol=1e-9)
assert info == 0
P2 = kernels.fsai(K.with_params(length_scale=.16), pattern=P.pattern)
```

This endpoint uses a [geometric predecessor pattern](kernel-neighbors.md)
and only evaluates neighborhood blocks. It is separate from `si.fsai`
for explicit sparse matrices. For each support including the diagonal
last, factor the corresponding covariance block as L Lᵀ. Place the row
e_lastᵀ L⁻¹ in the sparse lower triangular inverse factor G. Thus
diag(G K Gᵀ) = 1 when jitter is zero, and full support gives an exact
inverse for a positive definite K up to rounding.

- `P.solve(B)` applies GᵀG using two sparse products. This is the PCG path.
- `P @ B` applies P = G⁻¹ G⁻ᵀ with two triangular solves.
- `P.factor(B)` applies F = G⁻¹. The inverse transpose uses `G.T`.
- `P.logdet()` computes −2 times the sum of log diagonal entries of G.
- `P.G_local` returns a CSR copy with local rows and global columns.

`neighbors` defaults to 16 preceding points. Local Cholesky factorizations
use double precision, including for FP32 kernels. FSAI and AFN add the
noise variance and jitter after converting FP32 signal blocks to double
precision, preserving small shifts at repeated points. `batch_size` bounds
the number of simultaneous dense neighborhoods. Their storage scales as
batch_size times (neighbors + 1)². A positive `jitter` adds a constant to
the preconditioner's diagonal blocks. The original operator is unchanged.
A singular neighborhood raises an error. Reusing `P.pattern` skips the
geometry search and rebuilds the numerical rows for the new kernel.

With a row layout the nearest predecessors can be on other ranks. The
factor deduplicates those dependencies once, then gathers boundary values
or returns their transposed contributions. `P.remote_columns` counts
distinct external IDs. Triangular solves proceed in row-owner order,
exchanging just the required rows after each local substitution. This
dependency chain can cost much more than the two sparse products in PCG.
