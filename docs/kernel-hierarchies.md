# Compressed kernel matrices

New after version 0.3.0. H² and HSS matrices store a [kernel matrix](kernels.md)
in blocks of low rank. Products and storage then grow about linearly with the
number of points when the ranks stay bounded. This works best in one to three
dimensions with length scales well above the point spacing.

```python
import numpy as np
import schurilu as si
from schurilu import kernels

X = np.random.default_rng(73).random((1536, 2))
K = kernels.matrix(X, length_scale=.19, noise=.01)
H = kernels.h2(K, compression_tol=1e-6)
Y = H @ X
assert H.check_error() < 1e-5
print(H.storage_stats()["total_bytes"], K.shape[0]**2 * 8)
```

`K` is a self-covariance or one of its derivatives.

| Option | Meaning |
|---|---|
| `compression_tol` | Relative error allowed in the sampled blocks, `1e-6` by default. The precision of `K` limits it |
| `leaf_size` | Largest number of points in a leaf |
| `sample_size` | First number of points taken from each distant cluster |
| `max_rank` | Limit for the ranks. The error can then exceed the tolerance |
| `max_bytes` | Limit for the stored arrays on each process |
| `eta` | H² only. Blocks are compressed when the gap between two clusters is at least `eta` times the larger diameter |

The points are ordered along a Morton curve, in coordinates divided by the
length scales, and split into a binary tree. Each cluster keeps a few of its
points, chosen by a pivoted QR of sampled interactions, and other samples
check the choice. A cluster that fails takes more samples. The tolerance
therefore controls the sampled blocks and not the error of the whole matrix.
`check_error()` compares products with `K` for random vectors, at the cost of
exact products. Call it for a custom kernel in which a few points interact only
with each other. The samples can miss such a group.

`H.block`, `H.diag`, `H.derivative` and `H.with_params` work as for `K`. The
last two compress again.

## HSS and its factorization

H² keeps the blocks between neighboring clusters dense. `kernels.hss` compresses
all off-diagonal blocks, which needs higher ranks, above all in two and three
dimensions. In return it has a Cholesky factorization:

```python
x0 = np.linspace(0., 1., 1536)[:, None]
K = kernels.matrix(x0, length_scale=.19, noise=.2)
S = kernels.hss(K, compression_tol=1e-6)
P = S.factorize()
b = np.sin(9*x0[:, 0])
x, info = si.pcg(K, b, M=P, tol=1e-9)
assert info == 0
np.testing.assert_allclose(K @ x, b, atol=1e-6)
```

`P.solve(B)` solves with the compressed matrix, `P.logdet()` is its log
determinant, and `P.factor(B)` applies `F` with `S = F Fᵀ`, or `F⁻ᵀ` with
`inverse_transpose=True`. `factorize(shift=d)` factors `S + d I`. A front that is
not positive definite to working precision raises a `LinAlgError`. A smaller
tolerance or a shift helps. `max_bytes` and `max_front_bytes` limit the memory.

`S.solve(B)` factors once and keeps the factors. The compression error grows by up
to the condition number of `K` in a solve. The first `S.solve` checks this on up to
1024 rows of `K` and warns when the residual is far above `compression_tol`. PCG with
`P` on the original `K` removes this error. The error of `P.logdet()` grows with the
condition number too, without a warning.

## Preconditioners

Build Nyström, FSAI and AFN [preconditioners](kernel-preconditioners.md) from `K`,
which is also available as `H.source`, and use them with `H`. Without its noise
the compressed matrix can have small negative eigenvalues, and
`kernels.nystrom(H)` then asks for a `jitter`.

## MPI

With a row layout, `h2` and `hss` build a tree over all processes. Whole leaves move to
one process each, and vectors keep the rows of the original layout. All
methods are collective. `storage_stats` reports ranks per level, local and
total bytes, and the bytes sent in the last product.

## References

- X. Xing and E. Chow, Interpolative decomposition via proxy points for kernel
  matrices, *SIAM J. Matrix Anal. Appl.* 41 (2020).
  [doi](https://doi.org/10.1137/19M1258700)
- H. Huang, X. Xing and E. Chow, H2Pack: High-performance H² matrix package for
  kernel matrices using the proxy point method, *ACM Trans. Math. Softw.* 47
  (2020). [doi](https://doi.org/10.1145/3412850)
- S. Chandrasekaran, M. Gu and T. Pals, A fast ULV decomposition solver for
  hierarchically semiseparable representations, *SIAM J. Matrix Anal. Appl.* 28
  (2006), 603–622.
