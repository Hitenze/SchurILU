# Gaussian process classification

Fit a serial or distributed [kernel self-covariance](kernels.md) to
integer or string labels. Each class gets a latent Gaussian process.
The model uses one common signal kernel and independent, class-dependent
diagonal variances.

```python
import numpy as np
from schurilu import kernels
from schurilu.gp import fit_classifier

X = np.linspace(-1., 1., 40)[:, None]
y = np.where(X[:, 0] < 0., "west", "east")
K = kernels.matrix(X, length_scale=.3, noise=.02)
model = fit_classifier(K, y, rank=10, seed=4)
p = model.predict(np.array([[-.5], [.5]]), batch_size=2)
np.testing.assert_array_equal(p.labels, ["west", "east"])
np.testing.assert_allclose(p.probabilities.sum(axis=1), 1.)
print(model.classes, p.probabilities)
```

The columns of `mean`, `variance`, `probabilities` and `probability_error`
follow the sorted `model.classes`. `labels` selects the class with the
highest integrated probability. `model.predict_proba(Xnew)` returns just the
probability matrix. Latent variances exclude observation and label noise.

## Training and prediction

For training label `yᵢ` and class `c` let `a = alpha + 1[yᵢ = c]`,
`d = log(1 + 1/a)` and `t = log(a) − d/2`. The default `alpha=.01`
and uncentered targets follow the PTSS and HiGP convention. For each class
the training system is `(K + diag(d)) w = t`. The covariance `K` already
includes the supplied observation noise. Duplicate training coordinates
are allowed because the additional diagonal is positive.

The model fits coefficients with checked PCG. `rank` requests a common
[Nyström preconditioner](kernels-nystrom.md), built once with the
minimum label variance added to the training noise. Alternatively,
`preconditioner(K)` can build an inverse action for that same covariance.
This approximation affects the solver, while the posterior uses the
original kernel with class-specific noise. Check `model.info` for the
iterations and true relative residual of each class. An unconverged PCG
solve raises an error.

A prediction batch solves one system per test point and class for the
cross-covariance columns. The default `batch_size=32` bounds their width.
Only marginal moments are computed. `p.info` includes the solve count,
maximum true relative residual and a variance error bound from the linear
solves. For a positive semidefinite kernel with diagonal noise floor `s`,
this bound is the maximum `‖b‖₂ ‖b − A x‖₂ / s` over predicted columns.
It excludes kernel approximation and roundoff. Small negative variances
within numerical uncertainty are clipped to zero and counted.

- Two classes integrate the difference of independent logits by
  Gauss–Legendre quadrature with `quadrature=16` nodes on each of 20 panels.
  The panels adapt to the mean and variance, so a large latent variance
  loses no accuracy. The integral evaluates the less likely class directly to
  preserve small probabilities. `probability_error` is the absolute change
  from half that order.
- Three or more classes use antithetic Gaussian draws and a stable softmax.
  `samples=512` counts independent pairs. `probability_error` estimates
  the Monte Carlo standard error for each point and class. The seed
  defaults to the fit seed. Draws are reused across points and batches,
  so estimates for different points are correlated.

## Optional parameter optimization

The default fit keeps the physical parameters of `K` fixed. A dictionary
in `optimize` selects [training options](gp-training.md) for fitting one
shared kernel across all classes. `classification_loss` sums the Gaussian
negative log likelihoods and gradients at fixed Dirichlet targets. The
class-specific diagonal terms remain constant as the kernel changes.

```python
import numpy as np
from schurilu import kernels
from schurilu.gp import classification_loss, fit_classifier

X = np.linspace(-1., 1., 8)[:, None]
y = X[:, 0] > 0.
K = kernels.matrix(X, length_scale=.28, amplitude=.7, noise=.1)
settings = dict(parameters="amplitude", probes="basis", m=len(X),
                bounds={"amplitude": (.5, 4.)}, max_steps=5)
model = fit_classifier(K, y, rank=3, tol=1e-10, optimize=settings)
score = classification_loss(model.kernel, y, probes="basis", tol=1e-10)
np.testing.assert_allclose(score.loss, model.training.final.loss, atol=1.e-8)
print(model.training.message, score.parameters, score.gradient)
```

Check `model.training.converged` independently of PCG convergence. The
optimizer uses SLQ by default. Set `method="ptss"` and choose `base < m`
in the options dictionary to use randomized truncation. In both modes the
final class coefficients use fresh solves at the returned parameters.

## Running with MPI

Pass local labels and coordinates with `K = kernels.matrix(X, layout=rows, ...)`.
Every rank calls `fit_classifier` and `predict` with identical scalar options.
Ranks can hold different numbers of training and prediction points,
including zero. Each rank receives only its own test predictions. The
set of classes is shared across ranks.

The [three-class example](../examples/gp_classification.py) runs in either mode.

```sh
python examples/gp_classification.py
mpiexec -n 2 python examples/gp_classification.py --mpi
```

This is the Dirichlet approximation described by Milios et al.,
*Dirichlet-based Gaussian Processes for Large-scale Calibrated Classification*,
NeurIPS 2018. For kernel and Gaussian process research, please also consider
the [HiGP and related citations](../README.md#kernel-matrix-computations).
