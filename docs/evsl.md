# All eigenpairs in an interval

New after version 0.3.0. `eigen.evsl` returns every eigenpair of a real symmetric
or complex Hermitian matrix or pencil `A v = λ M v` with `a <= λ <= b`. It needs
only products with `A`, also for eigenvalues inside the spectrum.

```python
import numpy as np
from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(30, 30)
r = eigen.evsl(A, None, 0.4, 1.0, method="PLanR", nslices=2)
X = r.eigenvectors
print(len(r), r.residuals.max())
np.testing.assert_allclose(A @ X, X * r.eigenvalues, atol=1e-7)
for part in r.info["slice_results"]:
    print(part.interval, len(part.eigenvalues), part.filter_degree, part.converged)
```

## Steps

1. `spectrum_bounds` encloses the spectrum. You can pass `bounds` instead.
2. A density estimate divides `[a, b]` into `nslices` slices with about equal
   numbers of eigenvalues.
3. For each slice a Chebyshev polynomial `p` is built that is large on the slice and
   small elsewhere, and a Lanczos method or subspace iteration computes the
   dominant eigenvectors of `p(M⁻¹ A)`. A Rayleigh-Ritz step with `A` and `M`
   gives the eigenpairs.
4. The slice is searched again orthogonally to the vectors found. This finds further
   copies of repeated eigenvalues, and goes on until a random start vector shows
   that nothing is left.
5. The slices are merged and all residuals are checked with the original matrices.

| `method` | Eigensolver |
|---|---|
| `"PLanN"` (default) | Lanczos without restart. Fewest products, stores the whole basis |
| `"PLanR"` | Thick-restart Lanczos |
| `"PSI"` | Subspace iteration. Smallest memory, needs a good estimate of the count |

The degree of `p` grows like the width of the spectrum divided by the width of the slice.
More slices need fewer vectors at a time but polynomials of higher degree. For a narrow
interval in a wide spectrum with affordable factorizations, `scipy.sparse.linalg.eigsh`
with a shift needs far fewer operations. For a few eigenpairs at one end use
[`eigen.extreme`](extreme.md).

## Inputs

`A`, `M`, `n`, `bsolve`, `bsqrt` and `hermitian` work as for the
[spectral density](spectrum.md#inputs), except that `bsolve_tol` is 1e-12 and `bsolve_deg` 500
by default, since errors of the solves go into the residuals. Without factorizations:

```python
from scipy.sparse import identity

M = 0.5*A + identity(900)
r = eigen.evsl(lambda x: A @ x, lambda x: M @ x, 0.2, 0.4, n=900, bsolve="poly")
w = np.linalg.eigvalsh(A.toarray())
w = w / (0.5*w + 1.)
np.testing.assert_allclose(r.eigenvalues, w[(w >= 0.2) & (w <= 0.4)], atol=1e-9)
```

For a real standard problem with an explicit matrix the polynomial runs in C++ when
the compiled extension is available. `backend` selects it as for the
[other kernels](usage.md#choosing-the-kernels).

## Convergence

A pair is returned if `‖A v - λ M v‖ < info["tol"]` with `vᴴ M v = 1`. A given `tol` is
absolute. The default multiplies `‖M v‖` by a factor of the method (from 1e-6 for
`PLanN` to 1e-10 for `PSI`) and by `max(|a|, |b|)` or the width of the spectrum, whichever is
smaller. The factor is at least ten machine precisions times the condition number of `M`, and the
limit never falls below the rounding errors of the products and of the polynomial, which
grow with its degree. Keep `tol` below `‖M v‖` times the spacing of the eigenvalues. A pair can
otherwise be a mixture of neighbours, and the number of pairs can be wrong.

The ends belong to the interval up to rounding errors, about 1e-14 times the spectral radius
without `M` and up to 2e-13 times it with `M`. With an ill-conditioned `M` the eigenvalues
themselves are accurate only to about the machine precision times its condition number, after
scaling its diagonal to 1, so values that far outside are returned, too. Do not put `a` or `b`
on an eigenvalue: choose them in gaps of the spectrum. The records in `info["slice_results"]`
hold the pairs of a slightly wider interval. If these errors are not small against `b - a`,
`evsl` warns and reports the slices as not converged.

A slice has converged if all its pairs pass this test and no other eigenvalue is
left. For the second part let `φ_j` be the Lanczos polynomials of the last search. An
eigenvalue still missing would need a start vector with a component of at most
`(Σ φ_j(t)²)^(-1/2)` along its eigenvector, where `t` is the smallest value of the filter on the
slice. The search stops when this is `1e-6 / √n`, which a random vector has with
a probability below 1e-6. The solves with an ill-conditioned `M` add rounding errors. From a condition
number of about 1e13 on, after scaling its diagonal to 1, eigenvalues can be missing in a
converged slice, and a `RuntimeWarning` says so if `M` is a matrix.

Otherwise there is a `RuntimeWarning`, and the record of the slice in
`info["slice_results"]` has `converged=False`. Eigenvalues can then be missing.
If `filter_degree` has reached `max_deg`, the filter cannot separate the slice from its
neighbours: raise `max_deg`, or take a wider interval. Otherwise raise `mlan` or `max_its`,
or change `nslices`. A given `max_its` also limits the last search, which needs about as many steps
as finding the pairs. It does not limit the density estimate before the first slice, which takes
up to `dos_deg * dos_nvec` products (18000 with the defaults of `PLanR` and `PSI`).

`info["ecount"]` is the estimate used to divide the interval. Its standard error
`info["ecount_stderr"]` leaves out the smoothing of the density, which can be much
larger for short intervals.

## Distributed matrices

`evsl` also takes a [distributed matrix](distributed.md). Call it on all processes with the same
options:

```python
# mpiexec -n 4 python example.py
from schurilu import distributed as dist, eigen
from schurilu.utils import fd3d

K = fd3d(12, 12, 12)
rows = dist.RowLayout.from_global_size(K.shape[0])
A = dist.matrix(K[rows.rows], layout=rows)
r = eigen.evsl(A, None, 1.0, 1.3)
X = r.eigenvectors
assert X.shape == (rows.nloc, len(r))
assert rows.norm(A @ X - X * r.eigenvalues) < 1e-9
r = eigen.evsl(A, None, 1.0, 2.0, nslices=4, groups=2)
```

The processes form `groups` groups. Each group computes some of the slices, and its processes
share the rows of the matrix and of the vectors. By default there is one group for each slice, but
not more than processes, so the processes share the rows if `nslices` is 1. The eigenvectors come
back as the local rows of `A.layout` in either case.

Start with one slice. The number of products grows with `nslices`, because each polynomial then has
a higher degree. Slices pay off when there are several hundred eigenvalues or more, where
orthogonalization takes most of the time. Each group stores its rows of the matrix once more.

`M` is a distributed matrix with `layout=A.layout`. The solves with `M` depend on the groups:

- With one process in each group, every process factors the whole `M`.
- Otherwise there is no factorization, and `bsolve="lu"` means the same as `"poly"`. This needs a
  condition number of `M` below about 1e3, after scaling its diagonal to 1, as mass matrices
  of finite elements usually have. If it is larger, there is a `ValueError`. One solve takes
  about 130 products with the mass matrix of trilinear elements in 3-D. The factorization is
  faster up to some ten thousand rows.
- With `groups=1`, `bsolve` and `bsqrt` can be functions of local rows. They have to be linear and
  accurate to about `bsolve_tol`.

With `groups=1`, `A` and `M` can also be a `RowOperator` that calls your functions. The matrices take
NumPy vectors, so a matrix on a GPU is not accepted. In `info`, `matvecs` and `solves` count
all groups, and `times` are those of the process itself. `times["slices_here"]` is the time in the
slices of its group, without waiting for the other groups.

The methods and their defaults follow
[EVSL](https://www-users.cse.umn.edu/~saad/software/EVSL/): R. Li, Y. Xi, L. Erlandson and
Y. Saad, *The Eigenvalues Slicing Library (EVSL)*, SIAM J. Sci. Comput. 41 (2019),
[doi:10.1137/18M1170935](https://doi.org/10.1137/18M1170935), and H.-r. Fang and Y. Saad,
SIAM J. Sci. Comput. 34 (2012), [doi:10.1137/110836535](https://doi.org/10.1137/110836535).
