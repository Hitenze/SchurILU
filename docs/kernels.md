# Kernel matrices

New after version 0.3.0. `kernels.matrix` turns a point array `X` of shape
`(n, d)` into a SciPy `LinearOperator` for its covariance matrix. Products
evaluate the matrix block by block and do not store it.

```python
import numpy as np
import schurilu as si

rng = np.random.default_rng(17)
X = rng.random((257, 2))
B = rng.standard_normal((257, 3))
K = si.kernels.matrix(X, length_scale=.23, noise=.2)
U, info = si.pcg(K, B, tol=1e-9)
assert np.all(info == 0)
np.testing.assert_allclose(K @ U, B, atol=1e-7)
```

[Preconditioners](kernel-preconditioners.md) reduce the number of products, and
[H² and HSS compression](kernel-hierarchies.md) makes each product cheaper for
many points.

The matrix is `K = f² k(X, X) + s I`, where `f` is `amplitude` and `s` is
`noise`, a variance. `r` is the Euclidean distance divided by `length_scale`.

| `kind` | `k` |
|---|---|
| `"gaussian"` | `exp(-r²/2)` |
| `"matern32"` | `(1 + t) exp(-t)`, `t = √3 r` |
| `"matern52"` | `(1 + t + t²/3) exp(-t)`, `t = √5 r` |
| `"matern"` with `nu` | `2^(1-ν) z^ν K_ν(z) / Γ(ν)`, `z = √(2ν) r` |

`nu` = 1/2, 3/2 and 5/2 have closed forms, and `nu=.5` is the exponential
kernel `exp(-r)`. Other orders evaluate a Bessel function for every entry, which
takes over ten times as long.

A vector of `d` length scales divides each coordinate by its own scale.
`kernels.matrix(X, Y, ...)` gives the cross-covariance of two point sets. It
has no noise, also when `Y` is `X`.

The precision is float32 when all points are float32, and float64 otherwise.
`dtype` sets it explicitly and rounds the points to that precision. Subtract a
common offset first if float32 cannot tell your points apart. In float32 a noise
below about `3e-8 f²` does not change the diagonal. `with_params(dtype=...)`
starts from the points that the matrix stores.

## Blocks

| Method | Result |
|---|---|
| `K @ B`, `K.T @ B` | Products with a vector or several columns |
| `K.diag()` | Main diagonal |
| `K.block(rows, cols)` | Submatrix for integers, slices, masks or repeated indices |
| `K.local_blocks(ids)` | One `(k, k)` matrix per row of `ids`, without noise by default |
| `K.block_with_derivative(rows, cols, name)` | A submatrix and one of its derivatives |
| `K.with_params(length_scale=.5)` | A new matrix with other parameters |
| `K.cached(max_bytes=...)` | The same matrix, stored once |

Noise belongs to the sample index. Two samples at the same coordinates do not
share it. `include_noise=False` leaves it out of a block.

A product evaluates tiles of `block_size` by `block_size` entries, 512 by
default, and uses each off-diagonal tile of a symmetric matrix twice.
`cached` allocates `n * m` entries and raises `MemoryError` above `max_bytes`.
Several products with the same parameters are much faster from the cache.

## Derivatives

`K.derivative(name)` is the matrix of partial derivatives. It has the methods of
`K` apart from `derivative` and `block_with_derivative`.

```python
X = np.array([[0., 1.], [1., 1.], [1., 2.]])
Y = np.array([[.2, 1.], [.3, 4.]])
K = si.kernels.matrix(X, Y, kind="matern52", length_scale=[.7, 1.3])
B = np.ones((2, 2))
dlength = K.derivative("length_scale", axis=1) @ B
dx = K.derivative("x", axis=0) @ B
dxy = K.derivative("xy", axis=(0, 1)) @ B
```

| `name` | `axis` | Derivative with respect to |
|---|---|---|
| `"amplitude"`, `"noise"` | none | `f`, `s` |
| `"length_scale"` | none, or `i` for a vector | the length scale |
| `"x"`, `"y"` | `i` | coordinate `i` of the first or second argument |
| `"xy"` | `(i, j)` | `x_i` and `y_j` |

For `kind="matern"`, `"x"` and `"y"` need `nu > 1/2` and `"xy"` needs `nu > 1`.
`K.derivative_names` lists what a matrix supports. The derivatives with respect
to a coordinate are not symmetric in general, which `is_symmetric` tells.
A derivative can underflow to zero when distances or length scales are below about
`1e-150`. Choose units in which they are of ordinary size.

## Your own kernel

A `CustomKernel` holds a function that evaluates a block:

```python
def linear(X, Y, *, length_scale):
    return X @ Y.T / length_scale**2

def dlength(X, Y, *, length_scale):
    return -2. * (X @ Y.T) / length_scale**3

kind = si.kernels.CustomKernel(linear, name="linear", symmetric=True,
                               derivatives={"length_scale": dlength})
X = rng.normal(size=(257, 2))
K = si.kernels.matrix(X, kind=kind, noise=.2, length_scale=2.)
b = np.ones(257)
np.testing.assert_allclose(K @ b, X @ (X.T @ b) / 4. + .2*b)
np.testing.assert_allclose(K.derivative("length_scale") @ b, -X @ (X.T @ b) / 4.)
```

The function returns finite values of shape `(len(X), len(Y))` in the precision
of its inputs. Amplitude and noise are applied afterwards. Set `symmetric=True`
only if exchanging the arguments transposes the block, because products then
evaluate half of the tiles.

- `dtypes=(np.float32, np.float64)` declares both precisions. The default is
  float64 alone.
- Derivatives with respect to `"x"`, `"y"`, `"xy"` and one of several length
  scales also receive `axis`. Declare `smoothness=1` for `"x"` and `"y"`, and
  `smoothness=2` for `"xy"`.
- `derivatives` can have other names too, for parameters that your function
  keeps itself. Their products evaluate every tile, as nothing is known about
  their symmetry.
- With `engine="torch"`, here and in `matrix`, the function receives and
  returns CPU tensors.

## Several threads

`engine="torch"` evaluates tiles and products in the thread pool of PyTorch.
Install it with `schurilu[parallel]`.

```python
import torch

torch.set_num_threads(4)
X = rng.normal(size=(2048, 2))
K = si.kernels.matrix(X, kind="matern32", noise=.1, engine="torch")
Y = K @ rng.normal(size=(2048, 3))
```

Inputs can be NumPy arrays or detached CPU tensors. Results are NumPy arrays.

`compile=True` compiles complete tiles with `torch.compile`. The first product
takes several seconds, so this pays off for many products. Each block size,
dimension, kernel and derivative needs its own compilation. On Python 3.10 and
3.11 the compiler needs `setuptools`.

With more than three coordinates Torch can compute squared distances by a matrix
product of centered points, which is faster and loses some digits by
cancellation. For float32 the product is formed in float64 and the entries keep
float32 accuracy, except that `compile=True` subtracts the coordinates up to 16
dimensions, where this is faster. In float64 the default uses the product while
the error of `r²` is expected to stay below about `3e-14`. In up to eight
dimensions that holds for points within four length scales of their center, in
1000 dimensions within 1.6. `direct=True` always subtracts the coordinates. `direct=False` takes the
product wherever it does not overflow. For points in `d` dimensions within `R`
length scales of their center the error of `r²` is then up to about
`(16 + d/32) * 2.2e-16 * R²`, and up to `d * 2.2e-16 * R²` when all
coordinates of a point are equal. `K.direct` tells which way is in use.

`kind="matern"` runs only with the default engine.

## MPI

With a [row layout](distributed.md) each process passes its own points. Products
take and return local rows.

```python
import schurilu as si
from schurilu import distributed
from schurilu.distributed import RowLayout

rows = RowLayout.from_global_size(1025)
X = rows.random(seed=17, columns=2)
B = rows.random(seed=18, columns=3)
K = si.kernels.matrix(X, layout=rows, length_scale=.23, noise=.2)
U, info = distributed.pcg(K, B, tol=1e-9)
```

`K.shape` and all indices are global. Every method is collective, also `diag`,
`block` and `derivative`. The ranks may ask for different blocks, and `diag`
returns the entries of the local rows. For a cross-covariance,
`matrix(X, Y, layout=rows, column_layout=cols)` takes layouts on the same
communicator.

Each process keeps its own points and passes a copy of them around a ring
together with the matching rows of `B`, so its memory does not grow with the
number of processes. Two processes compute the block between them once each, so
symmetry saves work only within a process. `exchange="allgather"` copies
everything to every process instead. `max_bytes` in `cached` limits the local
rows of the matrix. With Torch each pair of processes chooses by its own points
how distances are computed, so there is no `K.direct`.

`K.redistribute(layout)` builds the same matrix on a smaller communicator, for
example one per group of processes, without its cache. All processes take part.

A `CustomKernel` must be the same function on every rank. Only its name and
options are compared, so give different functions different names.
