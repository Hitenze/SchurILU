# AFN preconditioning

```python
import numpy as np
import schurilu as si
from schurilu import kernels

rng = np.random.default_rng(15)
X = rng.random((320, 2))
K = kernels.matrix(X, kind="matern32", noise=.03, length_scale=.14)
P = kernels.afn(K, rank=24, neighbors=12, seed=11)
B = rng.normal(size=(320, 3))
U, info = si.pcg(K, B, M=P, method="pseudo", tol=1.e-9)
assert np.all(info == 0)
np.testing.assert_allclose(K @ U, B, atol=1.e-7)
P2 = kernels.afn(K.with_params(noise=.1), pattern=P.pattern)
```

Select **distinct global landmarks** by `rank` and `seed` or give
`landmarks` in the desired pivot order. Rank is user-controlled. The
algorithm requires the landmark covariance D to admit a Cholesky
factorization. It raises on singular blocks without dropping pivots.
Set `jitter` explicitly to add a constant to the preconditioner's diagonal.
Noise and jitter enter both diagonal blocks. Neither enters cross terms.

In landmark-first order write D = L Lᵀ, E for the remaining rows of the
landmark columns and V = E L⁻ᵀ. On the remaining samples construct the
[geometric FSAI](kernel-fsai.md) G from neighborhoods in the Schur
complement K₂₂ − V Vᵀ. This yields P = F Fᵀ with

```text
F = [ L    0  ]
    [ V   G⁻¹ ] .
```

Every user-facing vector stays in the original order. `P.factor(B)` applies
F in that order. `P.factor(B, inverse_transpose=True)` applies F⁻ᵀ.
`P.solve(B)` uses two landmark triangular solves, both cross terms and
two sparse multiplications. `P @ B` and `P.logdet()` apply P and compute
its log determinant. `P.G_local` exposes the residual inverse factor in
original order with identity rows for the landmarks. With all predecessors
included the factor represents the full stabilized covariance.

Supply `pattern=P.pattern` to retain both pivot order and the neighborhood
structure when rebuilding the numerical factors. The same compatibility
rules as for [neighbor patterns](kernel-neighbors.md) apply. In MPI mode
each rank stores its local cross rows, its sparse factor and the small
landmark matrix. Construction retrieves only selected cross rows for each
neighborhood batch. Applying P⁻¹ uses a landmark projection and sparse
halo traffic. All operations are collective, even on zero-row partitions.

Consider citing the adaptive factorized Nyström (AFN) paper and the
relevant HiGP and PTSS work when using this method in research.

## Differentiable factors

Both `kernels.afn` and `kernels.fsai` expose `P.derivative(name, axis=...)`
for hyperparameters, including individual ARD scales. For that operator D,
`D @ B` applies dP to fixed right-hand sides. To differentiate a solve use
`-P.solve(D @ P.solve(B))`. `D.logdet_derivative()` equals
`P.gradient_trace(name, axis=...)`. Reuse D across multiple products at
one parameter value.

The differential holds the landmark order, neighborhoods and jitter
fixed. It differentiates each normalized inverse row using the same
neighborhood covariance and accounts for both terms in the low-rank
Schur correction. A change of geometry is a discrete operation. With an
ARD-scaled metric, the derivative is local to parameter values where the
selected support is unchanged.

The trace uses the derivative of the landmark log determinant and
−2 times the sum of the relative diagonal derivatives of G. Applying dP
requires triangular substitutions. This extra cost is worth measuring
when considering control variates on a large communicator.
