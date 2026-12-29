# Kernel matrices

A covariance operator can supply products for a linear solve, a
[spectral calculation](/solvers/spectrum/) and a Gaussian process model.
This is useful when the number of samples makes a dense matrix expensive.
The default evaluator needs only NumPy and SciPy.

## Apply and solve

Store one point per row of `X`. With a scalar length scale $\ell$, the
default Gaussian kernel gives the matrix

$$K_{ij} = a^2\exp\!\left(-\frac{\|X_i-X_j\|^2}{2\ell^2}\right)
          + s\,\delta_{ij}.$$

`amplitude` is $a$ and `noise` is the observation **variance** $s$. The
shift belongs to a training matrix built with `matrix(X)`. Explicitly
passing a second point set builds a cross-covariance without that shift,
even if the two sets have identical coordinates.

```python
import numpy as np
import schurilu as si

X = np.linspace(0., 1., 64)[:, None]
K = si.kernels.matrix(X, length_scale=.12, noise=.1, block_size=16)
P = si.kernels.nystrom(K, rank=12)
y = np.sin(7 * X[:, 0])
x, info = si.pcg(K, y, M=P, tol=1e-9)
assert info == 0
assert np.linalg.norm(K @ x - y) <= 1e-9 * np.linalg.norm(y)
C = si.kernels.matrix(X[:3], X, length_scale=.12)
assert (C @ x).shape == (3,)
np.testing.assert_allclose(K.diag()[:3] - C.diag(), .1)
```

Use `K @ B` to share evaluation across several columns. `K.block(i, j)`
evaluates a Cartesian product of indices and `K.derivative("length_scale")`
applies a parameter derivative. `K.with_params(noise=.2)` constructs a new
operator. Rebuild the numerical factor when its parameters change.

## Choose the representation

| Setting | Cost and use |
| --- | --- |
| `storage="blocked"` | Evaluate one tile at a time. Choose `block_size` to balance working memory against the number of calls. |
| `storage="cached"` | Store all entries. Pass an explicit `max_bytes`. One FP64 self-covariance costs $8n^2$ bytes in total. |
| `storage="h2"` | Keep near pairs dense and use nested bases for well separated interactions. |
| `storage="hss"` | Compress sibling interactions. For a positive definite approximation, reuse a ULV factor to apply the inverse or evaluate its log determinant. |

For Gaussian and Matérn 3/2 or 5/2 kernels try `engine="torch"` on CPU
with the `parallel` extra. Measure the first product separately if using
`compile=True`. General Matérn evaluation uses SciPy. An independently
installed PTSS extension provides additional local H² and HSS routines.
Use `engine="ptss"` for uncompressed PTSS products with a scalar length
scale and `nthreads` to request a native thread count. In this mode
indexed blocks still use SciPy. Compare warm time and setup separately
with `python benchmarks/kernels.py --ptss --solve --rank 32 --output costs.json`.
See [method references](/reference/bibliography/#kernel-matrices).

An approximate matrix can be useful even when solving the original
problem to higher accuracy. The following example uses a compressed
factor as the PCG preconditioner. The final check uses `K`.

```python
import numpy as np
import schurilu as si

X = np.linspace(-1., 1., 48)[:, None]
K = si.kernels.matrix(X, kind="matern32", length_scale=.06, noise=.15)
H = si.kernels.hss(K, leaf_size=8, compression_tol=1e-6)
P = H.factorize()
b = np.cos(7 * X[:, 0])
x, info = si.pcg(K, b, M=P, tol=1e-9)
assert info == 0
assert np.linalg.norm(K @ x - b) <= 1e-9 * np.linalg.norm(b)
assert np.isfinite(P.logdet())
```

`P.logdet()` describes `H`. Inspect `H.check_error()` and storage statistics.
A rank limit may increase the error and a poorly compressible point set
can leave a large dense root. Other choices include Nyström for a
low-rank signal, FSAI for short-range interactions and AFN to combine
landmarks with a sparse correction.

## Estimate a log determinant and predict

`estimators.logdet` uses stochastic Lanczos quadrature. A complete basis
of probes at full depth gives a small, deterministic reference check.
The GP example predicts the latent signal at two new points.

```python
import numpy as np
import schurilu as si

X = np.linspace(0., 1., 12)[:, None]
K = si.kernels.matrix(X, length_scale=.2, noise=.15)
r = si.estimators.logdet(K, probes="basis", m=12)
reference = np.linalg.slogdet(K.block(slice(None), slice(None)))[1]
np.testing.assert_allclose(r.value, reference, atol=1e-9)
model = si.gp.fit_regressor(K, np.sin(7 * X[:, 0]), rank=4)
pred = model.predict(np.array([[.2], [.65]]), batch_size=2)
assert np.all(pred.variance >= 0.)
```

For larger runs use `probes=32, seed=17`, then compare two depths at fixed
probes. The standard error measures sampling uncertainty. Truncation
and compression can contribute additional error. `estimators.ptss_logdet`
and `estimators.ptss_loss` sample increments up to a finite terminal depth.
`gp.fit_classifier` supports classification. Both fitting interfaces
use fixed hyperparameters unless optimization is requested.

## Distribute rows

Install the `distributed` extra with a compatible MPI runtime. Create a
`distributed.RowLayout` and pass each rank's own point rows to
`kernels.matrix(..., layout=rows)`. All ranks enter the same sequence of
products and solves. The default ring passes source points and right-hand
sides between peers. A dense cache holds each rank's output rows. The
hierarchical path repartitions leaves and distributes the tree operations.

From a source checkout, compare the example on one process and four ranks.
`--verify` constructs small dense references for three eigenpairs and
three right-hand sides.

```sh
python examples/05_kernel_solvers.py --verify
mpiexec -n 4 python examples/05_kernel_solvers.py --mpi --verify
mpiexec -n 2 python examples/05_kernel_solvers.py --mpi --engine torch --threads 2 --verify
```

Match thread counts and MPI ranks to the available cores. Count setup,
communication and iterations when comparing time to solution.
