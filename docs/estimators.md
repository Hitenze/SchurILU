# Traces and log determinants from products

New after version 0.3.0. `schurilu.estimators` estimates traces and log
determinants of a Hermitian matrix from products with random vectors, the
probes.

```python
import numpy as np
from schurilu import estimators, kernels

X = np.random.default_rng(2).random((200, 2))
K = kernels.matrix(X, length_scale=.14, noise=.25)
P = kernels.nystrom(K, rank=24)
r = estimators.logdet(K, P=P, probes=12, m=30)
print(r.value, "+/-", r.stderr)
exact = np.linalg.slogdet(K @ np.eye(200))[1]
assert abs(r.value - exact) < 5*r.stderr
```

| Function | Estimates |
|---|---|
| `trace(A)` | `tr A` |
| `slq(A, f)` | `tr f(A)` by stochastic Lanczos quadrature with `m` steps |
| `logdet(A)` | `log det A`, for positive definite `A` |
| `logdet_gradient(A)` | `tr(A⁻¹ dA)` for each parameter |

`A` can be a matrix, a `LinearOperator`, a [kernel matrix](kernels.md) or an object of your own
with `shape` and `@`. Your own operators, also those in `derivatives`, get one vector at a time.
With `accepts_blocks = True` they get several columns together, which can be much faster.

## Preconditioning

A preconditioner `P = F Fᴴ` needs `P.solve`, `P.factor` and `P.logdet()`. The
[kernel preconditioners](kernel-preconditioners.md) have them, and the same `P` serves as `M`
in `pcg(K, b, M=P)`. `logdet(A, P=P)` adds `log det P` to an estimate of the remaining part,
which needs fewer steps and has less variance. `logdet_P` supplies the log determinant when
`P` has no such method. In a class of your own, `factor(x, inverse_transpose=False)` returns
`F x` or, if true, `F⁻ᴴ x`. Its methods get one vector at a time, or several columns with
`accepts_blocks = True`. For a distributed matrix it also needs the `layout` of `A`.
`slq(A, f, P=P)` estimates `tr f(F⁻¹ A F⁻ᴴ)`.

## Errors

- `r.stderr` is the standard error from the random probes, `r.samples` holds one
  value per probe. `r.stderr` is NaN for a single probe and for probes of your own.
- `r.truncation` tells how much the value changed over the second half of the
  Lanczos steps. Too few steps bias the value, and more probes do not help.
  `m` is large enough when `truncation` is well below `stderr`. With `m=1` it is infinite.
- `seed` fixes the probes, for any number of processes. `probe_start` continues
  with further ones.
- `batch_size` probes run together, with one product of `A` in each step: by default 8,
  which is much faster for kernel matrices, and one for a SciPy sparse matrix. `slq` and
  `logdet` keep `m` vectors for each of these probes, `2m` with `P`. A smaller
  `batch_size` or a window `reorth` needs less memory.
- `probes` can also be an array with one probe `z` per column, drawn so that the mean of
  `z zᴴ` is the identity. `probes="basis"` uses all coordinate directions, for an exact trace.

`logdet` raises a `LinAlgError` when it meets a value that is not positive, or not above
`2e-16` times the largest one.

## Derivatives of the log determinant

```python
g = estimators.logdet_gradient(K, P=P, control_variate=True, probes=24, tol=1e-9)
for name, value, error in zip(g.parameters, g.value, g.stderr):
    print(name, value, error)
```

Each probe is one right-hand side for PCG, shared by all parameters. `parameters` selects
some of them, with `("length_scale", j)` for one of several length scales. By default these
are all parameters that `A` has derivatives for. For a distributed matrix `P` can also act on
the rows of each process, as in `pcg`.
`derivatives={"theta": D}` passes the matrices of derivatives for an `A` without a
`derivative` method.

`control_variate=True` subtracts the same estimate for `P` and adds the exact
value. This reduces the variance when `P` is close to `A`, and needs
`P.derivative`. A solve that does not reach `tol` raises a `LinAlgError`.

## MPI

There are two ways to use several processes:

- With a [row operator](distributed.md) all processes share every probe. Arrays
  of probes hold local rows.
- With the same local `A` on every process, `probe_comm=comm` divides the probes.

## References

- S. Ubaru, J. Chen and Y. Saad, Fast estimation of tr(f(A)) via stochastic
  Lanczos quadrature, *SIAM J. Matrix Anal. Appl.* 38 (2017), 1075–1099.
- J. Wenger, G. Pleiss, P. Hennig, J. P. Cunningham and J. R. Gardner,
  Preconditioning for scalable Gaussian process hyperparameter optimization, *ICML*
  (2022), for the use of `P` in the log determinant and its derivatives.
