# Anisotropy, coordinate derivatives and general Matérn kernels

Both SciPy and Torch evaluate the Gaussian and Matérn 3/2 and 5/2
[kernel operators](kernels.md) with scalar or per-coordinate length
scales. A vector of `d` positive scales defines automatic relevance
determination (ARD) distances

```text
r²(x,y) = sum_i ((x_i - y_i)/length_scale[i])².
```

```python
import numpy as np
from schurilu import kernels

X = np.array([[0., 1.], [1., 1.], [1., 2.]])
Y = np.array([[.2, 1.], [.3, 4.]])
K = kernels.matrix(X, Y, kind="matern52", length_scale=[.7, 1.3])
B = np.ones((len(Y), 2))
dell = K.derivative("length_scale", axis=1) @ B
dx = K.derivative("x", axis=0) @ B
dxy = K.derivative("xy", axis=(0, 1)) @ B
assert dell.shape == dx.shape == dxy.shape == (len(X), 2)
```

- A scalar length scale takes no axis. For ARD, `axis=i` differentiates
  the physical length parameter for coordinate `i`. Axes are zero-based.
- `"x"` and `"y"` differentiate the first and second kernel arguments
  respectively. `"xy"` with `axis=(i, j)` gives `∂²k / ∂x_i ∂y_j`.
  Coordinates are differentiated entry by entry before evaluating the
  kernel at the samples, even for self-covariances. Noise contributes
  zero. A coordinate derivative of a stationary self-covariance can be
  skew-symmetric. Use `is_symmetric` when choosing a solver.
- Only first parameter derivatives and the listed coordinate derivatives
  are exposed. Request mixed coordinate partials directly on the underlying
  kernel, without chaining `derivative` calls. Check `derivative_names`
  for the supported operations on the current operator.
- Coordinate partials use the same direction and distance at coincident
  points, with analytic limits. The Torch evaluator takes coordinate
  differences directly for these partials to avoid cancellation.
- Very small physical units can make the squared amplitude and squared
  length vanish separately. The built-in SciPy and Torch evaluators
  combine the scale factors before applying them to the radial partial.
  For example, Gaussian `xy` on a shared axis has diagonal `(amplitude /
  length_scale)²`, which can remain finite even when the signal itself
  underflows. Use units in which both the covariance and its derivatives
  are representable for training.
- For Gaussian and Matérn 3/2 and 5/2 kernels, the CPU reference keeps
  small distances and physical scale factors separate when squaring first
  could erase a length or mixed derivative. Torch checks for this risk
  on the first such request and uses the CPU reference on affected tiles,
  including in `block_with_derivative`. Unaffected tiles keep their normal
  Torch path. Converting coordinates to the chosen dtype must still preserve
  distinct inputs. A tail exponential below floating-point range can be zero.

## General Matérn covariance

For a finite `nu > 0`, choose `kind="matern", nu=nu, engine="scipy"`.
The radial profile is `2^(1−ν) z^ν K_ν(z) / Γ(ν)` with `z = √(2ν) r`
and `K_ν` the modified Bessel function of the second kind. The signal is
scaled by amplitude squared. At the origin the profile is one. The
implementation uses `scipy.special.kve` with log scaling, small-argument
limits and the [large-order expansion](https://dlmf.nist.gov/10.41)
for orders of at least 50. The latter avoids overflow of the Bessel
function before normalization.

The first coordinate partials require `nu > 1/2` and mixed coordinate
partials require `nu > 1` for the coincident-point limits. For
`nu > 1` the same-axis mixed partial at zero distance has value
`amplitude² × ν / ((ν−1) × length_scale[i]²)`. The smoothness `nu`
itself is fixed when differentiating. Use `with_params(nu=...)` to
choose another smoothness.
