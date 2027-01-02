# Gaussian processes

New after version 0.3.0. `schurilu.gp` fits Gaussian processes with zero mean to a
[kernel matrix](kernels.md), using products and PCG instead of a dense Cholesky
factorization.

## Regression

```python
import numpy as np
from schurilu import gp, kernels

rng = np.random.default_rng(1)
X = np.linspace(0., 1., 200)[:, None]
y = np.sin(7*X[:, 0]) + .1*rng.standard_normal(200)
K = kernels.matrix(X, length_scale=.5, noise=.1)
model = gp.fit_regressor(K, y, optimize=True)
p = model.predict(np.array([[.2], [.65]]))
print(p.mean, np.sqrt(p.variance))
print(model.kernel.length_scale, model.kernel.noise, model.training.final.loss)
```

`noise` in `K` is the variance of the observations. `y` can have several columns,
which share the kernel. The process has mean zero, so subtract the mean of `y`
first if it is far from zero. The parameters of `K` stay fixed unless `optimize`
is given.

If the matrix fits in memory, pass `K.cached(max_bytes=...)`. Training and the
fitted model then keep a cache of the same size.

`p.variance` is the variance of the function at each point. `include_noise=True`
adds the noise, and `variance=False` computes the mean alone, without further
solves. `batch_size` is the number of points per solve.

## Classification

```python
import numpy as np
from schurilu import gp, kernels

points = np.linspace(-1., 1., 40)[:, None]
labels = np.where(points[:, 0] < 0., "west", "east")
K = kernels.matrix(points, length_scale=.3, noise=.02)
model = gp.fit_classifier(K, labels)
p = model.predict(np.array([[-.5], [.5]]))
assert list(p.labels) == ["west", "east"]
print(model.classes, p.probabilities)
```

The classifier replaces the labels by Gaussian targets with a separate noise for
each point and class (Milios et al., 2018), so each class needs linear solves
only. `alpha`, 0.01 by default, is the prior count of each class. Two classes
use quadrature for the probabilities, more classes use `samples` random draws.
`p.probability_error` estimates the error of either.

## Preconditioners

A kernel matrix with positive noise gets a Nyström preconditioner of rank 100 by
default. Set a larger `rank` for a small noise or a short length scale, or
`rank=0` for none. Any other preconditioner comes from a function of the kernel
matrix:

```python
import numpy as np
from schurilu import gp, kernels

def prepare(A):
    return kernels.afn(A, rank=10, neighbors=8)

X = np.random.default_rng(0).random((300, 2))
K = kernels.matrix(X, length_scale=.3, noise=.01)
model = gp.fit_regressor(K, np.sin(6*X[:, 0]), preconditioner=prepare)
```

A [compressed matrix](kernel-hierarchies.md) can serve the same way, as
`kernels.hss(A).factorize()`, or replace `K` itself. In the second case the model
belongs to the compressed kernel, and cross-covariances stay exact.

All solves use the tolerance `tol`, 1e-8 by default, and check the true residual.
One that does not converge in `maxiter` steps, 500 by default, raises a
`LinAlgError`. `model.info` and `p.info` list
steps and residuals.

## Fitting the parameters

`optimize=True` minimizes the negative log marginal likelihood

```text
½ (yᵀ A⁻¹ y + log det A + n log 2π)
```

with L-BFGS-B over the logarithms of the positive parameters. Start with a length
scale that suits the coordinates and a positive noise, since a noise of zero stays
fixed. A dictionary sets options:

| Option | Meaning | Default |
|---|---|---|
| `parameters` | `"length_scale"`, `"amplitude"`, `"noise"` or `("length_scale", j)` | all positive ones |
| `bounds` | Limits per parameter, for example `{"noise": (1e-3, 1.)}` | 0.01 to 100 times the start |
| `max_steps` | Largest number of iterations | 100 |
| `ftol`, `gtol` | Stopping tolerances for the loss and its gradient | `1e-8`, `1e-5` |
| `probes`, `m` | Number of random probes and Lanczos steps for the determinant | 8, 30 |
| `control_variate` | Reduce the variance of the gradient with `P.derivative` | on if the preconditioner has it |

The determinant and its gradient come from the [estimators](estimators.md). All
trials use the same probes, so the estimated loss is a smooth function. Its
`info` tells how far to trust it: `loss_stderr` and `gradient_stderr` for the
number of probes and `loss_truncation` for the number of Lanczos steps. A better
preconditioner improves all three. The gradient needs one with `factor` and
`derivative`, such as `nystrom` or `afn`. With another one the optimizer can stop
early, so compare a few starting points.
`probes="basis"` with `m=n` gives the exact likelihood of a small problem.

`model.training` holds `initial`, `final` and all trials in `history`, with
`converged` and `message`. The estimates limit the accuracy of the minimum, so
`converged` means that gradient and curvature promise a further decrease of the
loss by less than 0.5. Training that does not converge gives a warning, and so does
a parameter that ends at a bound. When a trial fails, for example at a tiny noise,
the optimizer takes a shorter step and `failures` lists it. If it stops there,
`converged` is false.

`gp.regression_loss(K, y)` and `gp.classification_loss(K, labels)` evaluate the loss
and gradient once.

## MPI

With a row layout each process passes its own points, observations and prediction
points, and receives the predictions for its own points. All calls are
collective. The determinant uses a preconditioner of your own only if it acts on
all rows and has the `layout` of `K`.

```python
# mpiexec -n 4 python example.py
import numpy as np
from schurilu import distributed as dist, gp, kernels

X = np.linspace(0., 1., 200)[:, None]
y = np.sin(7*X[:, 0]) + .1*np.random.default_rng(1).standard_normal(200)
rows = dist.RowLayout.from_global_size(len(X))
K = kernels.matrix(X[rows.rows], length_scale=.5, noise=.1, layout=rows)
model = gp.fit_regressor(K, y[rows.rows], optimize=True)
```

## References

- G. Pleiss, J. Gardner, K. Weinberger and A. G. Wilson, Constant-time predictive
  distributions for Gaussian processes, *ICML* (2018).
- D. Milios, R. Camoriano, P. Michiardi, L. Rosasco and M. Filippone,
  Dirichlet-based Gaussian processes for large-scale calibrated classification,
  *NeurIPS* (2018).
- H. Huang, T. Xu, Y. Xi and E. Chow, HiGP: A high-performance Python package for
  Gaussian processes, *J. Open Source Softw.* 10 (2025).
  [doi](https://doi.org/10.21105/joss.08621)
