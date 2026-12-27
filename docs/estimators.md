# Traces from matrix products

```python
import numpy as np
from schurilu import estimators, kernels

X = np.random.default_rng(2).random((200, 2))
K = kernels.matrix(X, length_scale=.14, noise=.25)
P = kernels.nystrom(K, rank=24)
result = estimators.logdet(K, P=P, probes=12, seed=17, m=30)
print(result.value, result.stderr, result.steps)
```

`trace(A)` computes a Hutchinson estimate of tr(A) for a Hermitian
operator. It rejects quadratic forms whose imaginary parts exceed
roundoff after the sum over all rows. `batch_size` bounds the number
of probes per product. `slq(A, f)` integrates a real function
of a Hermitian operator by stochastic Lanczos quadrature. `m` bounds the
projection dimension. The default is full reorthogonalization. A shorter
`reorth` window reduces storage at the risk of losing orthogonality.

For P = F F* and an isotropic probe z, preconditioned SLQ starts at Fz
and applies P⁻¹ in the Lanczos inner product. Consequently
`slq(A, f, P=P)` targets tr f(F⁻¹ A F⁻*). The dedicated `logdet` function
adds log det P exactly once to every sample to target log det A. A is
assumed positive definite. A nonpositive Ritz value is an error. The
algorithm cannot certify definiteness outside the sampled subspaces.
Supply `P.factor`, `P.solve` and `P.logdet()` or an independently computed
`logdet_P`. A solve callback alone cannot supply this normalization.

## Probes and uncertainty

- An integer `probes` draws independent Rademacher signs or complex fourth
  roots of unity. The seed and global probe index determine the stream.
  Set `probe_start` to resume a run without reusing early probes.
- A two-dimensional array supplies individual columns. Samples are averaged
  with no rescaling. For exact trace checks with coordinate vectors use
  `probes="basis"`, equivalent to the columns of √n I, generated on demand.
  An exactly zero column skips Lanczos. A nonzero column whose initial
  quadratic form falls outside the float64 range raises an error.
- `samples` includes the analytic `offset`. `stderr` is the sample standard
  deviation divided by the square root of the number of random probes.
  It is unavailable for explicit probes, basis sums or a single probe.
  It excludes Krylov truncation, rounding, inexact inverse and kernel
  approximation errors. Compare multiple depths at fixed probes to assess
  truncation separately. A finite number of steps can bias the answer.

## Two MPI layouts

Use a row operator to share each probe across ranks. All ranks enter the
same sequence of products. Explicit probes then contain only the rows on
that rank. Alternatively, use an identical local A on every process and
set `probe_comm=comm` to split complete batches of probes. In that mode
each application of A, P and the integrand must be local. No distributed
operator is allowed. Results are collected in global probe order. A larger
batch size can leave ranks idle for a short run. Keep scalar options,
operator values and callbacks consistent between ranks.

## Log determinant derivatives

```python
gradient = estimators.logdet_gradient(
    K, P=P, control_variate=True, probes=24, seed=17, tol=1e-9)
for name, value in zip(gradient.parameters, gradient.value):
    print(name, value)
print(gradient.relative_residuals.max())
```

The target is tr(A⁻¹ dA). Hyperparameters are in physical units. For an
ARD scale, name one component with `parameters=[("length_scale", j)]`.
Supply a mapping `derivatives={"theta": D}` for an arbitrary dA. The
default uses all length scales, amplitude and noise when available.

With only `P.solve` the estimator solves AX = Z and averages the real part
of X* dA Z on the diagonal. With `control_variate=True`, form V = F⁻* Z,
solve AX = F Z and use the diagonal of

```text
X* dA V − V* dP V + tr(P⁻¹ dP) I .
```

The subtracted term has the same expectation as the analytic correction.
It can reduce variance when dP tracks dA well. A useful control must return
the derivative of P itself with respect to the same parameter, and the
corresponding analytic log determinant derivative. Fixed landmarks and
neighborhoods avoid jumps between nearby parameter values.

PCG uses independent recurrences in batches. An unconverged solve raises
an error. A successful result includes a true relative residual per probe
and one score per probe and parameter. For `tol` below single-precision
machine epsilon, `logdet_gradient` promotes single-precision probes and
iterates to double precision and checks the residual on the supplied
operator. Kernel entries and compression stay unchanged. Providers with
fixed-precision products, including native float32 PTSS, can still fail
a tight residual check. Build the provider in float64 for tighter solves.

A finite PCG tolerance can still bias the scores. They estimate the
derivative of log det A. Differentiating the truncated SLQ algorithm
gives a different quantity.
