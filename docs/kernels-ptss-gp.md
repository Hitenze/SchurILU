# Gaussian processes with optional PTSS

After [installing PTSS](kernels-ptss.md), use `schurilu.kernels.ptss.gpr` or
`gpc` to retain its single-process training, optimizers and prediction routines.
Inputs are real sample rows `(n, d)` and one target per row. The GP problem
snapshots training data in float32 or float64. `setup_stats()` gives native
setup time, training array size and the adapter's point-layout copy size.

## Regression

```python
import numpy as np
from schurilu.kernels import ptss

x = np.linspace(0., 1., 80)[:, None]
y = np.sin(10. * x[:, 0])
z = np.linspace(.1, .8, 11)[:, None]
model = ptss.gpr(x, y, kind="matern52", exact=True)
raw = np.array([-2., .2, -4.])
loss, gradient = model.loss_grad(raw)
fit = model.minimize(raw, maxiter=25, bounds=[(-10., 5.)] * 3)
print(fit.success, fit.message, model.physical_params(fit.x))
pred = model.predict(z, fit.x)
print(pred.mean, pred.variance)
```

PTSS trains on **raw parameters**. Each triple is in length scale, amplitude,
noise variance order. The backend applies softplus to obtain positive physical
values. `model.physical_params(raw)` makes that conversion explicit for reuse
with the kernel operators. `loss_grad` differentiates in raw coordinates.
The reported `stddev` and `variance` are for a future observation and include
the noise variance. PTSS evaluates these marginal variances in blocks.
Classification instead forms the full prediction covariance for sampling,
so its prediction memory grows quadratically in the number of new points.

The native PTSS solver evaluates `log(1 + exp(r))` for raw
values below 20 and uses `r` otherwise. With very negative inputs, the
addition can round to one even when the PTSS Python helper's `log1p`
calculation remains positive. For example, `r=-37` yields zero in the
solver. The adapter follows the solver's rounding in `physical_params`
and rejects parameters that round to zero. It checks inputs and final
optimizer parameters. PTSS controls the intermediate optimizer steps.
Use the SciPy driver's bounds to keep those steps in a suitable range.

PTSS training varies the length scale while keeping the point layout fixed.
When the third or fourth powers in a native gradient would exceed the working
precision, `loss_grad` and the optimizer parameter checks ask you to rescale
the coordinates and length scales together. `physical_params` still reports
the transformed parameters. In more than three dimensions, training and
prediction use the [same center](kernels-ptss.md) for native dot products.

## Classification

```python
labels = np.where(y >= 0., "positive", "negative")
classifier = ptss.gpc(x, labels, exact=True)
history = classifier.minimize_torch(initial=(-2., .2, -3.), lr=.03, maxiter=20)
pred = classifier.predict(z, history.x, seed=7, nsample=256)
print(pred.classes, pred.labels, pred.probabilities)
```

Integer or string labels are encoded in sorted order, one raw triple per class.
With `c` classes, `loss_grad` and `predict` take a flat vector of length `3*c`.
The optimizer initial triple and SciPy bounds are repeated per class. `classes`
gives the column order of the returned `(len(z), c)` arrays `mean` and
`probabilities`. The labels use the original class names. PTSS draws `nsample`
samples for classification probabilities even with exact training.
Its classifier averages the objective over training samples and draws
logits with observation noise. See the [comparison with SchurILU GP](gp-ptss-validation.md)
for matching parameters, gradient conversion and separate checks of the two
probability conventions.

## Iterative methods and sampling

```python
sampling = ptss.Sampling(minits=3, maxits=12, nsamples=4, seed=17, reorth=5)
model = ptss.gpr(x, y, rank=12, lfil=4, niter=10, nvec=8, seed=23,
                 sampling=sampling, resample=False)
loss, gradient = model.loss_grad(raw)
pred = model.predict(z, raw, niter=60, tol=1e-7)
```

- `exact=True` explicitly selects dense training and prediction. Memory scales
  quadratically with the training set. Use small reference problems.
- The default iterative solver uses stochastic Lanczos quadrature (`niter` and
  `nvec`) with on-demand kernel products. `matvec="h2"` requests H² in one to
  three coordinates. `"aot"` allows PTSS to form dense matrices when possible,
  and `"auto"` delegates that decision to PTSS.
- `rank=0` disables preconditioning. A positive rank selects native Nyström,
  or AFN with a positive `lfil`. The options have the same size restrictions
  as the [standalone preconditioner](kernels-ptss-preconditioners.md).
- `Sampling` enables the native truncation corrections. Custom `pdf` weights
  have length `maxits`, with entry `j` corresponding to depth `j+1`. Supply
  positive weights above `minits`. The adapter scales those weights together
  before converting to the solver precision. Entries through `minits` have
  no effect. With `nsamples=0` the depth is fixed at
  `minits > 0`. `reorth` is the native reorthogonalization window.
- `resample=False` freezes the training draws. `True` advances the random
  streams on each evaluation. Use `loss_grad` to keep the loss and gradient
  paired. PTSS's GP interface does not expose individual sampled depths.
  A finite depth limit can leave truncation error. Evaluate against small
  exact references before interpreting the estimates.

`minimize` returns PTSS's SciPy L-BFGS-B result including the termination
status. `minimize_torch` uses Adam by default and accepts another Torch optimizer
factory with a `lr` argument. It returns `losses` and `raw_params` including the
initial row. `history.x` is the final raw vector. The native PTSS
Torch loss history uses `(loss - 2π) / n`. Use `loss_grad` for the
unscaled native objective. `torch_model` provides the underlying CPU model for
custom loops. No autograd graph is retained for training coordinates.

Consider citing PTSS and the relevant HiGP, AFN and H2Pack work when using the
corresponding methods.
