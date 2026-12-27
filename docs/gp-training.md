# Gaussian process parameter fitting

Gaussian process fitting accepts a positive definite training system for each
latent response. All responses use the same kernel parameters. The estimated
negative log marginal likelihood sums

```text
½ [ n log(2π) + log det A + yᵀ A⁻¹ y ]
```

over the responses. For a classification model, `A` and `y` include
the class-specific Dirichlet targets and variances. The resulting objective
is a Gaussian approximation to the classification likelihood.

## Optimizer options

Set `optimize=True` for the default fit or pass a dictionary of options.
`optimize=False` keeps all physical kernel parameters fixed. The model
receives a newly built kernel after optimization. Its posterior coefficients
are obtained with a fresh, convergence-checked PCG solve.

| Option | Meaning |
|---|---|
| `parameters` | Sequence of `length_scale`, `amplitude`, `noise` or `("length_scale", axis)` keys. A full ARD vector expands into its components. |
| `bounds` | Mapping from a selected key to positive lower and upper bounds in physical units. A shared `length_scale` bound applies to all selected axes unless overridden. |
| `max_steps` | Maximum L-BFGS-B iterations, default 10. Line searches may evaluate several candidates per iteration. |
| `ftol`, `gtol` | Relative objective and projected gradient stopping tolerances, default `1e-8` and `1e-5`. |
| `method` | `"slq"` by default, or `"ptss"` for finite-depth sampling. |
| `probes` | Number of independent sign probes, default 8. Use `"basis"` for all coordinate vectors on small reference problems. |
| `m` | Lanczos depth or PTSS endpoint, default `min(n, 30)`. |
| `batch_size` | Maximum number of probes per batched PCG solve, default 8. |
| `control_variate` | Use derivative control variates with a compatible preconditioner, default false. |
| `base`, `nsamples`, `depth_seed` | PTSS base depth, draw count and depth seed. Defaults are `m//2`, one draw and a separate stream derived from the fit seed. |

An example configuration for a reference run follows.

```python
training = dict(parameters=["length_scale", "noise"],
                bounds={"length_scale": (.05, 2.), "noise": (.001, 1.)},
                probes="basis", m=24, max_steps=5)
```

By default all supported, strictly positive physical parameters are
optimized, with bounds of 0.01 to 100 times each initial value. Parameters
starting at zero remain fixed unless the caller provides a positive start.
The input values must lie within the supplied bounds.

The optimizer works in log coordinates and minimizes the average objective
per scalar observation. `GPObjective.loss` and `gradient` report the total
loss and its gradient in physical units, ordered by `parameters`.
`GPTraining` records `initial`, `final`, the distinct candidates in `history`,
`iterations`, `converged` and the optimizer's `message`. Reaching the step
limit can still produce a useful fit. Check optimizer convergence separately
from posterior solve accuracy.

## Reproducibility and accuracy

Each trial uses fixed probe, depth and landmark streams. With MPI the
optimizer runs on rank zero and broadcasts candidates. All ranks build
local operators, evaluate the objective collectively and receive the
same final parameters and history. A custom preconditioner factory should
rebuild its numeric factors when the kernel changes.

- `method="slq"` uses [Lanczos quadrature and trace scores](estimators.md).
  For each physical parameter θ the data derivative is
  `−xᵀ (∂A/∂θ) x / 2` with `A x = y`. The trace term uses PCG solves.
  The loss and gradient standard errors in `info` cover random probes
  only. Scores are combined by probe across classes before computing
  these errors. A solve-only preconditioner accelerates PCG, while
  preconditioned quadrature requires `factor`, `solve` and `logdet`.
  For single-precision training kernels, a tight PCG tolerance promotes
  the trace solves to double precision. The original kernel still supplies
  all products. Fixed-precision providers may require a float64 kernel to
  meet the requested tolerance.
- `method="ptss"` applies [finite-depth corrections](truncation.md) to
  the data and probe terms, including differences of data quadratic forms.
  `info` records the sampled depths, their full probability law and seed.
  A supplied preconditioner must support all three factor operations.
- A sampled gradient estimates the physical likelihood gradient. Finite
  probe counts and truncation can cause disagreement with differences of
  the estimated loss, including line search failures. For a small direct
  comparison use `probes="basis"`, `m=n`, tight PCG tolerance and float64.
  For PTSS choosing `base=n-1` then makes the final depth deterministic.
  Compare multiple independent seeds when assessing a large sampled fit.
