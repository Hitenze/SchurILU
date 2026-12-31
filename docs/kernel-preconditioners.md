# Preconditioners for kernel matrices

New after version 0.3.0. These preconditioners approximate a
[kernel matrix](kernels.md) `K` from a few of its blocks.

| Function | Approximation | Suits |
|---|---|---|
| `kernels.nystrom(K, rank)` | Low rank plus noise | Long length scales |
| `kernels.fsai(K, neighbors)` | Sparse inverse factor from the nearest points | Short length scales |
| `kernels.afn(K, rank, neighbors=)` | Low rank, then a sparse inverse factor for the rest if it is needed | Any length scale |

At long length scales `fsai` can take several times as many steps as no
preconditioner at all, while `nystrom` often needs fewer than five. For smooth
kernels in five or more dimensions compare `nystrom` with `afn`. It can take two
to four times fewer steps there although `afn` builds the sparse factor.

```python
import numpy as np
import schurilu as si

rng = np.random.default_rng(15)
X = rng.random((320, 2))
B = rng.normal(size=(320, 3))
K = si.kernels.matrix(X, kind="matern32", length_scale=.14, noise=.03)
P = si.kernels.afn(K, rank=24, neighbors=12)
U, info = si.pcg(K, B, M=P, tol=1e-9)
assert np.all(info == 0)
np.testing.assert_allclose(K @ U, B, atol=1e-7)
```

All three have the same methods:

| Method | Result |
|---|---|
| `P.solve(B)`, `P(B)` | `P⁻¹ B`, used by PCG |
| `P.to_linear_operator()` | `P⁻¹` for SciPy solvers, on one process |
| `P @ B` | `P B` |
| `P.factor(B)` | `F B` with `P = F Fᵀ`, and `F⁻ᵀ B` with `inverse_transpose=True` |
| `P.logdet()` | `log det P` |
| `P.derivative(name)` | The derivative of `P` with respect to a parameter of `K` |
| `P.gradient_trace(name)` | `tr(P⁻¹ dP)`, the derivative of `log det P` |
| `P.factor_bytes` | Bytes in the factors on this process |

`P.kernel` keeps `K` alive, with the blocks that `K.cached()` stored. A new length scale, amplitude or noise needs new factors.

## Nyström

For `rank` landmark points with columns `C` and landmark matrix `W`,
`P = s I + C (W + jitter I)⁺ Cᵀ` where `s` is the noise, which must be positive.
`seed` selects the landmarks at random, or `landmarks` lists them. Eigenvalues
of `W` below `rtol` times the largest are dropped, and `P.effective_rank` is the
number that remains. By default the cutoff is the size of the rounding errors in
`W`, or up to 1000 times that where it stays below `1e-9 s`. Smooth kernels with
little noise take more steps in `float32`, for a Gaussian kernel with noise `1e-5`
30 instead of 5.

A noise far below the signal costs no accuracy beyond the condition number
of `P`, because the inverse treats the low-rank part and its complement
separately.

## FSAI

`G` is sparse and lower triangular, and `P⁻¹ = Gᵀ G`. Row `i` uses point `i` and
its `neighbors` nearest predecessors, 16 by default. It comes from the Cholesky
factor of the small covariance matrix of these points, so `diag(G K Gᵀ) = 1`.
With all predecessors `P` equals `K`. Points in random order often need fewer
steps than points sorted by a coordinate.

Distances are measured after dividing each coordinate by its length scale.
`metric="euclidean"` ignores the length scales, and takes many more
steps when they differ strongly between the coordinates.

```python
P = si.kernels.fsai(K, neighbors=12)
Q = si.kernels.fsai(K.with_params(noise=.1), pattern=P.pattern)
```

`pattern` reuses the neighbors for other parameters. After a large change of
the length scales, a new search gives better ones. `kernels.neighbor_pattern`
runs the search alone, and `workers` sets its number of threads.

`P.solve` needs two sparse products. `P @ B` and `P.factor` need triangular
solves. `P.G_local` is a copy of `G`. A neighborhood that is singular up to
rounding errors raises a `LinAlgError`, and a positive `jitter` on the diagonal
avoids it.

## AFN

With the landmarks first,

```text
K ≈ F Fᵀ,   F = [ L   0  ]
                [ V  G⁻¹ ]
```

`L` is the Cholesky factor of the landmark matrix, `V` the coupling, and `G` the
FSAI factor of the Schur complement of the remaining points. Vectors stay in
the order of `X`. `seed`, `landmarks`, `neighbors`, `pattern` and `jitter` have
the meaning above.

When the landmarks alone describe `K` well, the sparse factor only costs steps.
So `kernels.afn` first computes the Nyström residual at up to 512 random points,
and returns the `Nystrom` preconditioner of the same landmarks if the mean is
below a tenth of the noise. Zhao et al. choose between the two by an estimate of
the rank. `kernels.AFN` takes the same arguments and always builds the sparse
factor. Landmarks are drawn uniformly in any dimension.

A `Nystrom` result has no `pattern`. To reuse the neighbors in a loop over
parameters, search them once for fixed landmarks:

```python
ids = np.sort(rng.choice(len(X), 24, replace=False))
pattern = si.kernels.neighbor_pattern(K, 12, landmarks=ids)
for noise in (.01, .1, 1.):
    P = si.kernels.afn(K.with_params(noise=noise), landmarks=ids, pattern=pattern)
```

## Derivatives

```python
D = P.derivative("length_scale")
D @ B                   # dP B
D.logdet_derivative()   # tr(P⁻¹ dP)
```

With one length scale per coordinate, `axis` selects one of them:
`P.derivative("length_scale", axis=0)`.

Landmarks, neighbors and jitter are held fixed. `-P.solve(D @ P.solve(B))` is
the derivative of `P.solve(B)`. A truncated Nyström factor has no derivative
when an eigenvalue lies exactly on the cutoff, and raises a `ValueError` there.

The Nyström derivative divides by the eigenvalues that remain. Landmarks that
almost coincide give small ones with few correct digits. The default cutoff drops
most of these. A `RuntimeWarning` appears when the estimated error of the
derivative is large, and a larger `rtol` then helps.

For FSAI and AFN `D @ B` loses digits with the square of the condition number of
the neighborhoods. With 16 points on a line and a condition number of `1e7` it is
accurate to four digits, from `1e10` on to none. `D.logdet_derivative()` keeps its
accuracy, and so does training by the log determinant.

## MPI

For a kernel matrix with a row layout everything above is collective, and each
process keeps the rows of its own points. Landmarks and neighbors are global
indices, and the same seed gives the same landmarks for any number of
processes. The small landmark matrix is stored on every process. A triangular
solve passes from process to process, so `P @ B` and `P.factor` with FSAI and
AFN do not run in parallel, while `P.solve` does.

## References

- E. Chow and Y. Saad, Preconditioned Krylov subspace methods for sampling
  multivariate Gaussian distributions, *SIAM J. Sci. Comput.* 36 (2014).
- S. Zhao, T. Xu, H. Huang, E. Chow and Y. Xi, An adaptive factorized Nyström
  preconditioner for regularized kernel matrices, *SIAM J. Sci. Comput.* 46
  (2024). [doi](https://doi.org/10.1137/23M1565139)
