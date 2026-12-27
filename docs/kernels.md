# CPU kernel matrices

`schurilu.kernels.matrix` accepts a point array `X` of shape `(n, d)` and
returns a SciPy `LinearOperator`. Right hand sides have shape `(n,)` or
`(n, k)`. The default `engine="scipy"` uses only NumPy and SciPy.

```python
import numpy as np
import schurilu as si
from schurilu import kernels

rng = np.random.default_rng(17)
X = rng.random((257, 2))
B = rng.standard_normal((len(X), 3))
K = kernels.matrix(X, length_scale=.23, amplitude=1.0, noise=.2,
                   kind="gaussian", block_size=128)
U, info = si.pcg(K, B, method="pseudo", tol=1e-9)
assert np.all(info == 0)
assert np.max(np.linalg.norm(K @ U - B, axis=0) / np.linalg.norm(B, axis=0)) < 1.1e-9
result = si.eigen.trlan(K.matvec, len(X), 3, which="LA", tol=1e-9)
assert result.converged
```

## Covariance and derivatives

A self-covariance is `K = f² k(X,X) + s I`. Here `f` is `amplitude`,
`s` is `noise` (a variance), and `r` is the Euclidean distance divided
by the positive `length_scale`. Available stationary kernels are

| `kind` | `k` |
|---|---|
| `"gaussian"` | `exp(−r²/2)` |
| `"matern32"` | `(1+t) exp(−t)`, with `t = √3 r` |
| `"matern52"` | `(1+t+t²/3) exp(−t)`, with `t = √5 r` |

`kernels.matrix(X, Y, ...)` gives a rectangular cross-covariance with Y
of shape `(m, d)`. It always omits observation noise, including when X
and Y contain identical samples. Its transpose maps `n` rows to `m` rows.
Cross-covariances reject nonzero `noise`.

- `K.diag()` returns the main diagonal. `K.block(rows, cols)` returns a
  Cartesian submatrix. Indices can be integers, slices, masks or vectors
  with repeats. Observation noise depends on sample indices. Duplicate
  coordinates alone do not share noise. Specify `include_noise=False`
  for the pure signal block.
- `V, D = K.block_with_derivative(rows, cols, name="length_scale")` returns
  independent arrays for the block and its physical derivative. Select
  `name` and `axis` as in [`K.derivative`](kernels-derivatives.md).
  The same `include_noise` flag applies to both arrays, so setting it to
  `False` also makes the noise partial zero. Check for
  `"block_with_derivative"` in `K.capabilities` before using this operation.
- `K.derivative("length_scale") @ B` applies a parameter derivative.
  The other names are `"amplitude"` and `"noise"`. The derivative with
  respect to noise is the identity for a self-covariance and zero for a
  cross-covariance. All derivatives use physical parameters.
- `K.with_params(length_scale=.5)` builds a new operator with updated
  parameters. The original holds read-only point snapshots.
- The default precision is float32 if all point arrays are float32 and
  float64 otherwise. Set `dtype=np.float64` for use with the symmetric
  eigensolvers. Ensure the points themselves resolve the desired scale
  before conversion, particularly for large offsets in float32.

## Storage and cost

`storage="blocked"` evaluates one tile at a time. For self-covariances
the transpose of each off-diagonal tile is reused. With block size `b`
the signal evaluation uses `O(b²)` temporary space, besides points and
right hand sides. An exact product still evaluates quadratically many
pairs.

For scalar length scales, the joint call can share one distance calculation
and one exponential per Gaussian or Matérn 3/2 or 5/2 tile. This works with
SciPy and direct Torch evaluation, including compiled full tiles. Centered
Torch products keep their original value calculation and evaluate the
derivative on uncentered coordinates. Cached values, other partials and
custom callbacks retain their usual block semantics.

`K.cached(max_bytes=...)` or `storage="cached", max_bytes=...` allocates
a dense cache after checking the budget. The bound covers the persistent
matrix, `n * m * K.dtype.itemsize` bytes. Allow extra space for points,
tiles, right hand sides and solver work arrays. Updates and derivatives
default to blocked operators, so additional dense caches require separate
requests. Use `K.storage` and `K.cache_bytes` to inspect the current choice.

For research using kernel methods, see the
[suggested citations](../README.md#kernel-matrix-computations).
