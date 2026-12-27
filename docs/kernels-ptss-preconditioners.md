# PTSS Nyström and AFN preconditioners

These adapters use the same optional [PTSS installation](kernels-ptss.md)
and sample-major inputs as the hierarchical operators. Use the positive
**noise variance** and positive signal amplitude of the system being approximated.
The external backend
chooses landmarks and handles its own numerical regularization.

```python
import numpy as np
import schurilu as si
from schurilu.kernels import matrix, ptss

rng = np.random.default_rng(9)
x = rng.random((320, 2))
b = rng.normal(size=(len(x), 3))
params = dict(kind="matern32", length_scale=.3, amplitude=1., noise=.04)
a = matrix(x, **params)
p = ptss.preconditioner(x, rank=32, lfil=12, **params)
answer, info = si.pcg(a, b, M=p, method="pseudo", tol=1e-9, maxiter=600)
print(info, np.linalg.norm(a @ answer - b, axis=0) / np.linalg.norm(b, axis=0))
```

`rank` is the number of landmarks, between one and `n`. With `lfil=0`
(the default), PTSS builds a Nyström approximation. With `1 <= lfil <= n-rank`,
PTSS builds an adaptive factorized Nyström (AFN) preconditioner using a sparse
inverse factor of the remaining Schur complement. A changed kernel needs a
new setup, for example `p.with_params(noise=.12)`.

If `P = F Fᵀ`, the following operations support vectors and blocks.

| Operation | Action |
| --- | --- |
| `p.solve(b)` | `P⁻¹ b` |
| `p.factor(b)` | `F b` |
| `p.factor(b, inverse_transpose=True)` | `F⁻ᵀ b` |
| `p.derivatives(b)` | Three products `(∂P) b` |
| `p.gradient_traces()` | Three values `tr(P⁻¹ ∂P)` |

The last two return values in `p.derivative_names` order, which is
`length_scale`, `amplitude` and `noise`. These partials describe the
preconditioner itself. For an inverse partial, apply `-P⁻¹ (∂P) P⁻¹`.
The native interface stores its trace results in a float64 array even when
the underlying computation uses float32.

PTSS exposes no standalone log determinant through its current public Python
preconditioner API. For small validation cases, `p.dense_logdet(max_bytes=...)`
computes `2 log |det(F)|` using dense LU. The budget covers storage for the
factor and two blocks of up to 32 columns, with a minimum of `n*(n+2)`
values. Native workspace, LU pivot indices and diagonal work arrays are extra.
This check costs cubic time. `p.storage_stats()` reports setup time and adapter
copies. The native factor storage size is unavailable.

For research using these methods, consider citing the AFN, HiGP and PTSS papers.
