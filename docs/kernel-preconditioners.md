# Preconditioners for kernel matrices

New after version 0.3.0. These preconditioners approximate a
[kernel matrix](kernels.md) `K` from a few of its blocks.

| Function | Approximation | Suits |
|---|---|---|
| `kernels.nystrom(K, rank)` | Low rank plus noise | Long length scales |
| `kernels.fsai(K, neighbors)` | Sparse inverse factor from the nearest points | Short length scales |
| `kernels.afn(K, rank, neighbors=)` | Low rank, then a sparse inverse factor for the rest | Both |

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
| `P.solve(B)` | `P⁻¹ B`, used by PCG |
| `P @ B` | `P B` |
| `P.factor(B)` | `F B` with `P = F Fᵀ`, and `F⁻ᵀ B` with `inverse_transpose=True` |
| `P.logdet()` | `log det P` |
| `P.derivative(name)` | The derivative of `P` with respect to a parameter of `K` |
| `P.factor_bytes` | Bytes in the factors on this process |

A new length scale, amplitude or noise needs new factors.

## Nyström

For `rank` landmark points with columns `C` and landmark matrix `W`,
`P = s I + C (W + jitter I)⁺ Cᵀ` where `s` is the noise, which must be positive.
`seed` selects the landmarks at random, or `landmarks` lists them. Eigenvalues
of `W` below `rtol` times the largest are dropped, and `P.effective_rank` is the
number that remains. By default `rtol` is the rank times the machine epsilon,
or more when rounding makes an eigenvalue of `W` negative.

A noise far below the signal costs no accuracy beyond the condition number
of `P`, because the inverse treats the low-rank part and its complement
separately.

## FSAI

`G` is sparse and lower triangular, and `P⁻¹ = Gᵀ G`. Row `i` uses point `i` and
its `neighbors` nearest predecessors, 16 by default. It comes from the Cholesky
factor of the small covariance matrix of these points, so `diag(G K Gᵀ) = 1`.
With all predecessors `P` equals `K`.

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
solves. `P.G_local` is a copy of `G`. A singular neighborhood raises a
`LinAlgError`, and a positive `jitter` on the diagonal avoids it.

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

## Derivatives

```python
D = P.derivative("length_scale")
D @ B                   # dP B
D.logdet_derivative()   # tr(P⁻¹ dP)
```

Landmarks, neighbors and jitter are held fixed. `-P.solve(D @ P.solve(B))` is
the derivative of `P.solve(B)`. A truncated Nyström factor has no derivative
when an eigenvalue lies exactly on the cutoff, and raises a `ValueError` there.
Landmarks that almost coincide can leave only 4 correct digits in the Nyström
derivative, and `rtol=1e-10` restores at least 6.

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
