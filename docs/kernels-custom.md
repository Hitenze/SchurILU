# Custom kernel blocks

A `CustomKernel` declares how to evaluate a block and which operations are
valid. It works with the same [matrix interface](kernels.md) as the built-in
kernels. For example, a linear covariance can support a length derivative.

```python
import numpy as np
from schurilu import kernels

def linear(X, Y, *, length_scale):
    return X @ Y.T / length_scale**2

def dlength(X, Y, *, length_scale):
    return -2. * (X @ Y.T) / length_scale**3

spec = kernels.CustomKernel(linear, name="linear", symmetric=True,
                            derivatives={"length_scale": dlength})
X = np.random.default_rng(1).normal(size=(257, 2))
K = kernels.matrix(X, kind=spec, noise=.2, length_scale=2., block_size=64)
b = np.ones(len(X))
np.testing.assert_allclose(K @ b, X @ (X.T @ b) / 4. + .2*b)
np.testing.assert_allclose(K.derivative("length_scale") @ b, -X @ (X.T @ b) / 4.)
```

The callback receives `X` and `Y` tiles of shape `(n, d)` and `(m, d)`
and the keyword `length_scale`. Return exactly `(n, m)` real finite
values, in the same precision as the inputs. SchurILU applies the amplitude
and observation noise separately. Callback results may be views or reused
buffers. Keep the function and any captured parameters unchanged while
an operator or its cache is in use.

- Set `symmetric=True` only when exchanging the two arguments gives the
  transposed block. SchurILU trusts this promise when reusing tiles.
  It cannot infer positive definiteness.
- `dtypes` defaults to `(np.float64,)`. Declare `(np.float32, np.float64)`
  to support both. For a [Torch CPU](kernels-torch.md) callback, specify
  `engine="torch"` in both the descriptor and `matrix`. Inputs, including
  the length scale, are then CPU tensors. Return a detached CPU tensor.
  The callback may be compiled separately using Torch. The built-in
  `compile` and `direct` options do not apply to user callbacks.
- `derivatives` maps names to callbacks with the same shape contract.
  `"amplitude"` and `"noise"` are supplied by the operator. An individual
  ARD length, `"x"`, `"y"` or `"xy"` partial also receives the keyword
  `axis` as described in the [derivative interface](kernels-derivatives.md).
  Declare `smoothness` at least 1 for first coordinate derivatives and
  at least 2 for `"xy"`. It defaults to 0. Register each supported
  operation explicitly.
