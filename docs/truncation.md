# Finite-depth single-sample truncation

```python
import numpy as np
from schurilu import kernels, estimators as est

X = np.random.default_rng(23).random((75, 2))
A = kernels.matrix(X, noise=.15, length_scale=.2)
P = kernels.nystrom(A, rank=12)
estimate = est.ptss_logdet(A, base=4, maxiter=20, P=P, probes=8,
                           nsamples=3, seed=99)
print(estimate.value, estimate.plan.depths, estimate.plan.prob)
```

Given prefix estimates q₀, …, qⱼ, choose a base b and a finite endpoint J.
Each draw j from b+1 through J contributes

```text
q_b + (q_j - q_(j-1)) / p_j .
```

Every tail probability must be positive. The default weights decay as
exp(−0.5 j). Use `truncation_probabilities(base, maxiter, decay=0.)` for
uniform depths. Supply `probabilities` with exactly J − b weights, starting
at b+1. `depth_plan` stores this normalized law, the realized depths with
duplicates, and the depth seed. The default depth stream is independent
of the probe stream. Explicit `depths` replay a chosen set without changing
the probabilities. An unweighted average of one copy of every possible
depth is valid for uniform probabilities only.

For log determinants q₀ = log det P, zero without preconditioning. Each
Lanczos projection stops at the largest draw or earlier convergence. Later
prefixes extend the last value. `baselines` has one entry per probe,
`increments` has shape (draws, probes), and `draws` includes the correction.
Sampling a common depth set for all probes saves work but induces
correlations. A variance calculation treating every entry as independent
would be misleading. Compare multiple independent seeds, including the
depth stream, to estimate run-to-run variability.

With independent full-support draws the expectation over depth is exactly
the chosen J-step statistic, conditional on the probes. A finite endpoint
can still be biased relative to a converged quantity. Kernel compression,
finite precision and incomplete inner solves introduce separate errors.

## Gaussian process objective

```python
y = np.sin(4*X[:, 0])
result = est.ptss_loss(A, y, P=P, base=4, maxiter=20, probes=8,
                       control_variate=True, nsamples=4, seed=83)
print(result.loss, result.parameters, result.gradient)
print(result.plan.depths, result.pcg_steps, result.lanczos_steps)
```

The model has zero mean and real observations. One draw contributes half
of each of the following terms, plus n log(2π) / 2 to the loss.

| Component | Loss | Gradient |
|---|---|---|
| Observations | yᵀ x | −xᵀ (dA) x |
| Covariance | log det A | tr(A⁻¹ dA) |

Here x solves Ax = y, and all entries use the parameter units of A. Set
`gradient=False` for loss alone. See [estimators](estimators.md) for
control variates, derivative mappings and the two MPI layouts. In row
mode, provide local observations. For `probe_comm`, observations and
their solves are replicated and the loss counts this term only once.
The estimate of x is available as `alpha`. A randomized value can be a
poor choice for prediction. Use a converged solve for a fitted posterior.
Double-precision observations retain their precision in the data solve
even when the probes are single precision. Kernel products still use the
supplied operator. A nonfinite correction to `alpha` raises an error even
if the scalar loss is finite.

For a step δ = xⱼ − xⱼ₋₁ the observation gradient increment is
−δᵀ (dA) (2xⱼ₋₁ + δ). This differences the nonlinear statistic before
dividing by its sampling probability. Squaring a single corrected solve
would add a second-moment error. The probe gradient uses linear PCG
increments against a fixed dA action. Its target is the corresponding
finite-solve trace score. At a finite endpoint this can differ from the
derivative of the truncated loss.

`data_terms` and each slice of `probe_terms` contain the base and raw
increments. The first column is the scalar component and the remaining
columns are its parameter scores. `baseline` and `increments` combine
both components and include the factor 1/2. `draws` contains the corrected
loss and scores. The Lanczos quadrature and PCG snapshots use separate
recurrences so the chosen reorthogonalization window affects quadrature
only. `tol` controls early stopping of each PCG column. The default uses
32 times machine epsilon.

Run `python benchmarks/ptss_sampling.py --seeds 64` to compare independent
trials to a dense reference on a small problem. Sampling error and finite
iteration error are both present. For research using the estimator, see
the PTSS citation in the project references.
