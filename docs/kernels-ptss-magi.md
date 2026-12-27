# MAGI inference for ODEs with PTSS

This optional adapter uses the installed [PTSS](kernels-ptss.md) MAGI solver.
One row represents one time point. `times` must be strictly increasing.
`observations` has shape `(N, D)` for `N` times and `D` states. Use `np.nan`
for missing observations. State initializers `x_init`, prior means `mu` and
their derivatives `dotmu` have the same orientation. MAGI works in float64.

The following small exponential decay problem exercises a custom ODE and both
Jacobians. Its short chain is a smoke test. Use longer runs and convergence
diagnostics for inference.

```python
import numpy as np
from schurilu.kernels.ptss import magi

decay = magi.ode_system(
    "decay", n_dims=1, n_params=1, theta_lower=[.05], theta_upper=[2.],
    f=lambda x, p, t: -p[0] * x,
    jac_x=lambda x, p, t: np.full((len(t), 1, 1), -p[0]),
    jac_theta=lambda x, p, t: -x[:, :, None],
)
t = np.linspace(0., 2., 11)
x0 = np.exp(-.6 * t)[:, None]
obs = x0 + .01 * np.random.default_rng(13).normal(size=x0.shape)
checks = magi.check_gradients(decay, t, x0, [.6])
assert checks["jac_x_ok"] and checks["jac_theta_ok"]
fit = magi.solve(
    decay, t, obs, theta_init=[.6], x_init=x0,
    amplitude=1.2, length_scale=.7, noise=.01**2, use_fixed_sigma=True,
    n_samples=8, n_warmup=4, hmc_step_size=.001, hmc_n_leapfrog=3, seed=37,
    backend="cpp", linear_backend="hss", hss_build="matrix_free",
    hss_refinement="never", record_acceptance_trace=True,
)
print(fit.theta_mean(), fit.x_mean().shape, fit.accept_rate)
```

## ODE systems

Pass a native `ptss.magi.ODESystem` or choose `"fhn"`, `"lotka_volterra"` or
`"hes1_log"` to use a built-in system. `magi.ode_system` wraps time-major
callbacks into a native system. All three callbacks take `(x, theta, times)`.
The expected outputs are `(N, D)` for the dynamics, `(N, D, D)` for its
state Jacobian and `(N, D, P)` for the parameter Jacobian, with `P` parameters.
The adapter transposes inputs and outputs at the native boundary. Each
callback registered through `magi.ode_system` receives independent copies of
the states, parameters and times. They remain valid after the callback and
can be saved for diagnostics.

## Kernels and inference

`kind` accepts `"gaussian"`, `"matern52"` and `"matern"` with `1 < nu < 128`. The
default matches PTSS MAGI's general Matérn with `nu=2.01`. Supply **physical**
amplitudes, length scales and positive noise variances. Scalars broadcast to
all states. With `use_scalar_sigma=True` a single variance is shared across
states. `use_fixed_sigma=True` keeps the supplied variance fixed. PTSS may
refine supplied starts during initialization. It fits missing GP parameters.

Additional PTSS `MagiSolver` options pass through, including initialization
controls, temperatures, `hss_tol` and `hss_blk`. The HMC `backend` can be
`"python"` or `"cpp"`. The `linear_backend` can be `"dense"`, `"banded"` or
`"hss"`. The default HSS path uses dense construction and can refine solves.
`hss_build="matrix_free"` with `hss_refinement="never"` requests PTSS's
compressed joint state and derivative covariance. Some GP initialization
steps can still be dense. Check accuracy against small dense results.

## Results

- `theta_samples` and `x_samples` have shapes `(draws, P)` and `(draws, N, D)`.
  `theta_mean()`, `x_mean()`, `theta_ci()` and `x_ci()` use the same order.
- `noise_samples` holds variances, `sigma_samples` holds standard deviations.
  `log_probs` records PTSS's unnormalized target evaluated in the sampler's
  standard-deviation coordinates.
- `diagnostics` and `gp_params` preserve the upstream metadata, including GP
  initializers and posterior summaries. `native` is the original PTSS result
  with state axes in the upstream order.

Consider citing MAGI and PTSS, and the relevant HiGP or H2Pack work when
using those methods.
