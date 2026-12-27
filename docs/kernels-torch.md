# CPU kernel evaluation with PyTorch

Install `schurilu[parallel]` to enable the optional Torch engine. A pure
Python SchurILU wheel can use it. The separate `schurilu.parallel.SpMV`
sparse product needs the native SchurILU extension.

```python
import numpy as np
import torch
from schurilu import kernels

torch.set_num_threads(4)  # choose once in the application
rng = np.random.default_rng(5)
X = rng.normal(size=(1025, 2))
B = rng.normal(size=(len(X), 3))
A = kernels.matrix(X, kind="matern32", noise=.1, block_size=512,
                   engine="torch")
Y = A @ B
dY = A.derivative("length_scale") @ B
ids = rng.integers(0, len(X), size=(64, 32))
blocks = A.local_blocks(ids)
assert blocks.shape == (64, 32, 32)
```

The [kernel operator interface](kernels.md) accepts NumPy arrays and
detached CPU tensors. Results are NumPy arrays. Torch operations run in
the application's intra-op pool. This interface is for numerical solves,
with explicit derivatives. It has no autograd or GPU execution path.

- `engine="torch"` uses eager execution by default. Add `compile=True` for
  a long-running workload where the first compilation can be amortized.
  It requires a working local Torch compiler. On Python 3.10 and 3.11,
  Torch 2.10 also imports `setuptools` when compiling CPU kernels. The
  `parallel` extra includes it on those versions. If you installed Torch
  separately in a minimal environment, run `python -m pip install setuptools`
  before compiling. Eager evaluation does not need that compiler setup.
  Complete tiles use compiled code. Partial edge tiles use eager operations.
  If the point sets are
  smaller than the chosen block size, the entire product stays eager.
  Fixed-size local neighborhoods can also be compiled. The compiled paths
  use contiguous full tiles and gather each neighborhood before entering
  the graph. This keeps the graph independent of the source partition length
  and number of distinct points exchanged. Changing the neighborhood width,
  batch size, dimension, kernel or derivative can still compile another graph.
- `local_blocks(indices)` evaluates a batch of square submatrices, one per
  index row. It omits observation noise by default. Use `include_noise=True`
  for the full covariance. Group neighborhoods by size, and batch them
  so that the result and work arrays of size `(batch, k, k)` fit in memory.
- For up to three coordinates the evaluator uses direct differences.
  At higher dimensions it uses a common center and matrix multiplication
  for both self and cross-covariances when the estimated cancellation
  error is small. `direct=True` always uses direct differences. Set
  `direct=False` to request the centered formula in higher dimensions,
  still subject to range checks. Inspect `A.direct` to see the selection.
  At very large length scales, Torch divides the coordinate differences
  by their length scales before squaring. This keeps finite kernel values
  and derivatives when the unscaled squared distance would overflow.
  For centered products, coincident samples receive the exact kernel
  value at zero distance, even across tiles. Noise is still indexed
  by observation. When there are repeats, the evaluator retains one
  integer label per sample to identify them.
  Length and coordinate derivatives always use direct differences of
  the original samples. When the parent operator uses centered products,
  the first such derivative creates an uncentered coordinate layout
  shared by subsequent derivatives.
  For full compiled tiles, the centered path computes the dot products
  first so Torch can fuse the norm adjustment with the kernel profile.
  With direct differences and a scalar length scale, full compiled tiles
  expand the coordinate sum through dimension 16. Higher dimensions use
  a distance routine to limit graph size. Extreme scales and per-coordinate
  lengths have separate safeguards. Compare both choices on your data.
  Prefer direct evaluation for unusually short length scales. The
  [evaluation benchmark](kernels-evaluation.md) also covers per-coordinate
  scales, cross products and factor setup.
- Avoid oversubscribing CPU cores with nested MPI, BLAS and Torch pools.
  Compare complete solves at the desired residual. Include setup, the first
  compilation, cache memory, and the number of products per parameter update.

Run the [benchmark](../benchmarks/kernels.py) once per thread count.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/kernels.py \
  --threads 4 --n 1024 --rhs 1 --compile --cache-bytes 8388608 --solve
```

The existing threaded sparse product also works with the public polynomial
eigensolvers. With a compiled wheel, the following example uses the same
Torch pool for the sparse operator.

```python
import schurilu as si
from schurilu.parallel import SpMV
from schurilu.utils import fd3d

A = SpMV(fd3d(20, 20)).to_linear_operator()
r = si.eigen.solve(A, (.4, .8), bounds=(0., 8.), method="PLanR")
assert len(r.eigenvalues) == 13
```
