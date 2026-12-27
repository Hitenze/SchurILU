# Gaussian process regression

Fit a zero-mean Gaussian process to a vector or matrix of real observations.
Use a [kernel self-covariance](kernels.md) including the observation noise
variance. For independent output columns the same covariance applies to each.

```python
import numpy as np
from schurilu import kernels
from schurilu.gp import fit_regressor, regression_loss

X = np.linspace(0., 1., 12)[:, None]
y = np.sin(7.*X[:, 0])
K = kernels.matrix(X, length_scale=.55, noise=.2)
training = dict(probes="basis", m=12, parameters="length_scale",
                bounds={"length_scale": (.1, 1.)}, max_steps=10)
model = fit_regressor(K, y, rank=4, optimize=training, tol=1e-10)
out = model.predict(np.array([[.2], [.65]]), batch_size=2)
assert np.all(out.variance >= 0.)
print(out.mean, np.sqrt(out.variance))
print(model.training.message, model.training.final.loss)
```

By default `optimize=False` keeps the kernel fixed. Set `optimize=True`
or supply [training options](gp-training.md) to optimize physical parameters
such as noise, amplitude or individual ARD scales. The model exposes the
fitted covariance as `model.kernel` and leaves the input unchanged. The
optimizer's `converged` flag concerns the likelihood fit. Independently,
the posterior coefficients solve `K x = y` using the final parameters and
checked PCG. An unconverged linear solve raises an error.

## Controlling cost and checking scores

- A positive `rank` builds a [Nyström preconditioner](kernels-nystrom.md).
  This requires positive observation noise. Alternatively provide a factory
  `preconditioner(K)`. The factory receives a fresh kernel for every
  parameter candidate and again for the final posterior solve.
- `model.info` reports PCG iterations, true relative residuals and effective
  Nyström rank when applicable. The matrix-free iterative method still
  evaluates all pairs in a full blocked kernel product.
- `regression_loss` evaluates the Gaussian objective and physical gradient
  without optimizing. Multiple responses contribute additively. With SLQ,
  shared covariance trace terms are computed once. For example, this
  evaluates the fitted kernel with a deterministic coordinate basis and
  compares the likelihood at the returned parameters.

```python
score = regression_loss(model.kernel, y, probes="basis", m=12, tol=1e-10)
print(score.parameters, score.gradient)
np.testing.assert_allclose(score.loss, model.training.final.loss, atol=1e-8)
```

The small checks above solve for a full basis. For larger problems use a
finite number of random probes. `method="ptss"` selects [randomized
truncation](truncation.md). Choose `base < m` and inspect `score.info`
for the depth law and draws.

## Predictive uncertainty

For cross-covariance `C = k(X, Xnew)` the mean is `Cᵀ x`. Each latent
variance subtracts the matching diagonal of `Cᵀ K⁻¹ C` from the prior
variance at the test point. `include_noise=True` adds observation noise
once. Independent outputs share one variance vector and one set of
variance solves. `variance=False` skips these solves and returns
`variance=None`.

The default `batch_size=32` bounds the number of cross-covariance columns
per solve. No full test covariance is built. `out.info` includes batches,
the number of individual variance systems and the worst relative residual.
For positive semidefinite signal and positive observation noise `s`,
`variance_error_bound` is the maximum `‖b‖₂ ‖b − K x‖₂ / s` over the
solved cross-covariance columns. It covers solve error only. With zero
noise this bound is unavailable. The driver counts variances clipped
to zero within numerical tolerance and raises on larger negative values.

## MPI

Use `K = kernels.matrix(X, layout=rows, ...)` with local coordinates,
local `y` and local rows of `Xnew`. Ranks can own different proportions
of training and test points. Every rank supplies identical scalar options
and enters all fit and prediction calls. Weights and predictions remain
distributed. Run the [worked example](../examples/gp_regression.py)
in either mode.

```sh
python examples/gp_regression.py
mpiexec -n 2 python examples/gp_regression.py --mpi
```

For Gaussian process work, please consider the [HiGP, PTSS and related
citations](../README.md#kernel-matrix-computations).

## Compressed training

Regression and [classification](gp-classification.md) accept symmetric
[H² and HSS training operators](hierarchies.md) on local or distributed
rows. The optional native PTSS H² provider also works locally. The two
halves of native PTSS HSS are compressed independently, so that provider
does not promise the symmetry required by PCG.

Choose which covariance defines the model.

* To **keep the original covariance**, pass the blocked kernel to the fit
  and use an HSS factor as a preconditioner. For the `X` and `y` above:

  ```python
  from schurilu import gp, kernels

  def prepare(A):
      return kernels.hss(A, leaf_size=8, compression_tol=1e-5).factorize()

  model = gp.fit_regressor(K, y, preconditioner=prepare)
  ```

  PCG verifies its residual on K, including for the prediction solves.
* To **use a compressed covariance**, pass `kernels.hss(K)` or
  `kernels.h2(K)` to the fit. Then the residuals refer to that
  approximation. Kernel partials are compressed separately. The training
  gradient does not differentiate changes in the compression basis.

In either case the built-in `rank=` option samples Nyström landmarks from
the original physical kernel, with any class noise floor added. Prediction
uses blocked, unshifted cross-covariances. Native H² uses the corresponding
SciPy evaluator for these blocks. The prediction report records
`training_storage` and `cross_storage`. For a compressed training system
or a custom kernel, `variance_error_bound` is unavailable because the
signal may lack a certified nonnegative lower bound. An inconsistent
cross-covariance can produce negative marginal variances. Tighten
compression or use the original training covariance if that occurs.
