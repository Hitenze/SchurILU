# Spectral and kernel computing

Start with a local NumPy array or SciPy sparse matrix. Pass an operator
when you can apply a matrix more cheaply than storing it. To partition a
problem across ranks, put the points or matrix rows in a
[`RowLayout`](distributed.md). A single script for all three execution
modes is [kernel solvers](../examples/05_kernel_solvers.py).

## Select the operation

| Problem | Local API | Distributed API and ownership |
|---|---|---|
| [Hermitian extremes](extreme.md) | `eigen.extreme` chooses TRLan or LOBPCG | [`eigen.mpi.extreme`](distributed-extreme.md) keeps vectors by row. The small LOBPCG problem uses globally reduced Gram matrices. |
| [Interval and spectral density](eigen.md) | `eigen.solve`, `spectrum_bounds`, `spectral_density`, `eigenvalue_count`, `slice_spectrum` under `eigen` | Corresponding `eigen.mpi` functions. A row operator retains local vectors. The original explicit interval driver returns complete vectors by default. |
| [Shift targets](eigen.md#eigenpairs-nearest-a-shift) | `eigen.near` with reusable sparse LU or `solve_shift` | `eigen.mpi.near` accepts a collective shifted solve on local rows. |
| [SchurCheb](eigen.md#schurcheb) | Low-end projection on a real symmetric explicit pencil | A process grid distributes nodes and domains. For explicit row input, the root holds a structural graph and the dense projection. |
| [General eigenpairs](eigs.md) | `eigen.eigs` for nonsymmetric or non-Hermitian operators | [`eigen.mpi.eigs`](distributed-eigs.md) keeps right, optional left and Schur vectors by row. |
| [Linear systems](distributed-pcg.md) | `pcg` with an inverse action | `distributed.pcg` offers a shared block space or independent recurrences in one batch. |
| [Krylov statistics](distributed-statistics.md) | [`lanczos_tridiagonal`](lanczos.md) and [`pcg_snapshots`](pcg-snapshots.md) | Same names under `distributed`. Projection coefficients are replicated. Sampled vectors are local. |
| [Trace, log determinant and scores](estimators.md) | `estimators.trace`, `slq`, `logdet`, `logdet_gradient`, [`ptss_logdet` and `ptss_loss`](truncation.md) | The same functions split each probe across rows, or use `probe_comm` with a complete operator per process. |
| [Regression](gp-regression.md) and [classification](gp-classification.md) | `gp.fit_regressor`, `gp.fit_classifier` and [optimization](gp-training.md) | The same functions work on distributed kernels. Training and test row counts can differ. |

Use double precision for matrix-free spectral work. `extreme` and `eigs`
infer the real or complex path. Request `hermitian=True` for complex
interval, density and `near` drivers. A Hermitian pencil requires a positive
definite mass matrix. A general singular pencil with infinite eigenvalues
is outside the `eigs` interface.

**Check the original equations.** In an eigenproblem `M` multiplies by the
mass matrix, so the residual is `A @ V - (M @ V) * w`. For `pcg` the same
keyword requests an approximate inverse. Use `preconditioner=P` for that
role in LOBPCG. Inspect convergence, residuals and orthogonality. A residual
certifies one candidate to the measured accuracy. A stochastic count or an
independent restart can still miss multiplicity.

## Choose a covariance and representation

A [kernel matrix](kernels.md) takes sample-major coordinates of shape
`(n, d)`. On MPI ranks, replace `n` with the local count at the API boundary.
The self-covariance is `amplitude**2 * k(X, X) + noise * I`. Noise is a
variance. `matrix(X, Y)` forms a rectangular signal even if the two arrays
hold the same points. Use zero noise for cross-covariances.

| Choice | Local | MPI rows |
|---|---|---|
| [Blocked](kernels.md) or cached `storage` | SciPy or [Torch CPU](kernels-torch.md). Caching requires an explicit byte limit. | [Ring exchange](kernels-mpi.md) or explicit allgather. The cache budget applies to each rank's rows. |
| [H² and HSS](hierarchies.md) | Nested skeleton bases using SciPy or Torch for evaluation. Symmetric HSS supports SPD ULV. | Repartitioned Morton leaves, distributed interactions and ULV fronts. High ranks can leave a dense root problem. |
| [Nyström](kernels-nystrom.md), [FSAI](kernel-fsai.md), [AFN](kernel-afn.md) | Low-rank, sparse or combined inverse and factor actions | Globally selected landmarks, [predecessor neighborhoods](kernel-neighbors.md) and sparse exchanges across ranks. |
| [PTSS providers](kernels-ptss.md) | Separately installed extension with [direct products](kernels-ptss-direct.md), native hierarchy, [preconditioner](kernels-ptss-preconditioners.md), [GP](kernels-ptss-gp.md) and [MAGI](kernels-ptss-magi.md) interfaces | [Independent MAGI chains](kernels-ptss-magi-chains.md) distribute complete chains. Each native operator lives in one process. |

Gaussian, Matérn 3/2 and Matérn 5/2 support SciPy and Torch CPU evaluation.
SciPy also supports general Matérn. The optional `engine="ptss"` direct
path requires a scalar length scale and nonempty real point sets. It
supports these kernels with a restricted range of general Matérn smoothness.
See [length scales and coordinate derivatives](kernels-derivatives.md)
and the [custom callback contract](kernels-custom.md). Use a positive
noise variance or another explicit regularization when required for a
well-conditioned solve. No implicit observation noise is added.

## Reuse one factor

```python
import numpy as np
import schurilu as si

X = np.linspace(-1., 1., 48)[:, None]
K = si.kernels.matrix(X, kind="matern32", length_scale=.06, noise=.15)
S = si.kernels.hss(K, leaf_size=8, compression_tol=1e-9)
P = S.factorize()
b = np.cos(7 * X[:, 0])

x, status = si.pcg(K, b, M=P, tol=1e-9)
assert status == 0
assert np.linalg.norm(K @ x - b) <= 1e-9 * np.linalg.norm(b)

def unshifted(z, rhs):
    assert z == 0.
    return P.solve(rhs)

modes = si.eigen.near(S, 2, 0., m=24, solve_shift=unshifted)
assert modes.info["converged"]
w, V = modes
print(np.linalg.norm(K @ V - V*w, axis=0))
print(S.check_error(), P.logdet())
```

Here `P.solve` applies the inverse of **S**. PCG corrects the solution
against **K**. The shift-zero eigenproblem and `P.logdet()` use S. In
contrast, `estimators.logdet(K, P=P)` estimates the log determinant of
K using the factor to precondition the projection. A finite probe count
introduces sampling error. Finite Krylov depth can introduce bias even
when the reported sampling error is small.

## Run on several cores

```sh
python examples/05_kernel_solvers.py --verify
python examples/05_kernel_solvers.py --engine torch --threads 4 --verify
mpiexec -n 4 python examples/05_kernel_solvers.py --mpi --verify
mpiexec -n 2 python examples/05_kernel_solvers.py --mpi --engine torch --threads 2 --verify
```

The example checks all three extreme pairs and three solves against small
dense references only when `--verify` is given. Set BLAS and OpenMP thread
counts before launching. Fit the combined worker count to the allocated
cores. For large problems compare storage, communication, build time,
first product and warm [time to solution](kernels-evaluation.md). Dense
caching costs `n² * dtype.itemsize` bytes per matrix across all rows.
A small point set may run faster in one process.

When reporting results, distinguish exact blocked evaluation, compressed
products and a compressed preconditioner applied to the exact operator.
Compare GP implementations in [the same parameter units](gp-ptss-validation.md).
For a research paper, please consider the
[kernel method references](../README.md#kernel-matrix-computations).
