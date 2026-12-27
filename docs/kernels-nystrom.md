# Nyström preconditioning

```python
import numpy as np
import schurilu as si
from schurilu import kernels

X = np.random.default_rng(3).random((96, 2))
K = kernels.matrix(X, length_scale=.2, amplitude=1.5, noise=.1)
P = kernels.nystrom(K, rank=16, seed=15)
B = np.column_stack([X, np.ones(len(X))])
U, info = si.pcg(K, B, M=P, method="pseudo", tol=1e-9)
assert np.all(info == 0)
np.testing.assert_allclose(K @ U, B, atol=1e-8)
```

For signal columns `C` and their landmark submatrix `W`, this builds
`P = noise I + C (W + jitter I)⁺ Cᵀ`. Noise is a strictly positive
variance. Jitter is a separate, optional constant for the landmark block.
Supply `landmarks=[...]` to choose distinct global indices explicitly.
The same seed gives the same landmarks for different row partitions.

Eigenvalues at or below `rtol` times the largest landmark eigenvalue are
dropped. By default `rtol` is the landmark count times machine epsilon.
Inspect `P.rank`, `P.effective_rank` and `P.factor_bytes`. Storage scales
with the number of local rows times the rank plus small square factors.
Actions compute the diagonal and low-rank terms in at least double
precision, then cast to the joint dtype of the kernel and right-hand side.

- `P.solve(B)` applies the approximate inverse of the original kernel.
- `P @ B` applies the approximate matrix P.
- `P.factor(B)` applies its symmetric square root. Set `inverse_transpose=True`
  for the inverse transpose of that factor.
- `P.logdet()` computes the log determinant of P.

When the kernel has a distributed row layout, all construction and products
are collective. A rank holds only its own rows of the low-rank factor.
Construction gathers one rank-by-rank triangle per process, and each
application sums the rank-by-number-of-right-hand-sides projection, twice
in the inverse when the noise is small. Covariance parameter
changes require rebuilding the numerical factors.

The low-rank columns are stored as an orthonormal basis and singular
values. The inverse acts on that basis and on its complement separately,
so a noise variance far below the signal costs no accuracy beyond the
condition number of P.

## Control variates

`D = P.derivative("length_scale")` is a reusable linear operator. `D @ B`
computes the differential of P. For the inverse action the chain rule gives
`-P.solve(D @ P.solve(B))`. `D.logdet_derivative()` returns the analytic
trace `tr(P⁻¹ D)`, also available as `P.gradient_trace("length_scale")`.
All derivatives keep landmarks and jitter fixed. Noise gives the identity.

For the other parameters write Z = C W⁺ (including the constant jitter in W).
For full rank, B = dC − Z dW / 2 and dP = B Zᵀ + Z Bᵀ. With rank truncation
the basis is parameter dependent. B also includes the cross-eigenspace
divided differences of the thresholded inverse. This formula assumes the
retained rank is locally constant. An eigenvalue on the cutoff is singular
for this operation. Reusing derivatives for another parameter value or
another landmark selection would give the wrong control variate.
