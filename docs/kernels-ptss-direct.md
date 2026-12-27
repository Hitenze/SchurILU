# Direct PTSS kernel products

Use the optional [PTSS installation](kernels-ptss.md) for uncompressed
CPU products. Both `kernels.matrix(..., engine="ptss")` with the default
`storage="blocked"` and `kernels.ptss.direct(...)` use the PTSS
`krnlmat.setup(use_h2=0)` interface. The default engine remains SciPy.

```python
import numpy as np
from schurilu import kernels

rng = np.random.default_rng(41)
x = rng.normal(size=(129, 2))
y = rng.normal(size=(83, 2))
b = rng.normal(size=(len(x), 3))
options = dict(kind="matern52", length_scale=.7, amplitude=1.3, nthreads=1)
k = kernels.matrix(x, engine="ptss", noise=.15, **options)
kb, dl, df, ds = k.with_grad(b)
np.testing.assert_allclose(ds, b)
np.testing.assert_allclose(dl, k.derivative("length_scale") @ b)
np.testing.assert_allclose(kb, k.with_params(engine="scipy") @ b, atol=1.e-10)

cross = kernels.ptss.direct(y, x, **options)
out = cross @ b
assert (cross.T @ out).shape == b.shape
print(cross.storage_stats())
```

## Evaluation and storage

- PTSS evaluates tiles during multiplication. Each call still performs
  quadratic work for a self-covariance. Setup stores point snapshots and
  native point copies. The adapter has no matrix cache. The first transpose
  of a cross-covariance builds a second native plan with swapped point sets.
  Derivative views reuse the plans. `storage_stats()` records adapter-side
  copies, native setup time, plan count and calls. PTSS exposes no total
  allocation count for this path.
- `with_grad(B)` returns four products in matrix, length scale, amplitude,
  noise variance order. Use real vectors or blocks with points along axis
  zero. Each native call uses the operator's float32 or float64 precision.
  A one-point source requires one call per input column. Empty RHS blocks
  keep their shape.
- Passing `Y` explicitly makes a cross-covariance. It requires `noise=0`.
  The adapter keeps the noise derivative zero even when PTSS identifies
  equal point coordinates as the same samples. Omitting `Y` gives a
  self-covariance with noise derivative equal to the identity.
- `block`, `diag` and `local_blocks` use the indexed SciPy evaluator on
  the same physical parameters. `block_size` tunes these operations.
  PTSS chooses its own native tile dimensions. GP prediction and Nyström
  landmark sampling use the existing SciPy signal path for PTSS operators.
- `V, D = k.block_with_derivative(rows, cols, name="length_scale")` uses
  the same SciPy reference for both arrays. Select one scalar parameter
  from `"length_scale"`, `"amplitude"` and `"noise"`. The call accepts no
  axis or second derivative. `include_noise=False` omits the observation
  variance and makes the noise derivative zero.

## Limits

Supply nonempty point sets, one positive scalar length scale and a Gaussian,
Matérn 3/2, Matérn 5/2 or general Matérn kernel.
General Matérn needs `1 < nu < 128` because the
native code uses the C++ Bessel function. Coordinate derivatives and ARD
remain available through the [SciPy evaluator](kernels.md).

For more than three coordinates, the Gaussian, Matérn 3/2 and Matérn 5/2
kernels expand squared distances through dot products. The adapter subtracts
a common center first and rejects length scales too small to resolve at the
working precision. General Matérn uses direct differences. Use SciPy
for data spanning extreme ranges of distances. For very large or small
length scales the adapter rescales both points and length by a power of
two and converts native derivatives back to physical units.

This backend works within one process. Set `nthreads` to request a PTSS
OpenMP thread count. PTSS can change the calling thread's OpenMP settings.
For [distributed products](kernels-mpi.md) pass a layout with the SciPy or
Torch engine.
