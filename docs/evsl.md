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
   copies of repeated eigenvalues. `complete=False` skips it.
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
[spectral density](spectrum.md#inputs). Without factorizations:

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
smaller. It never falls below the rounding errors of the products and of the polynomial, which
grow with its degree.

A slice that stops early gives a `RuntimeWarning`, and its record in
`info["slice_results"]` has `converged=False`. Then eigenvalues can be missing.
Raise `mlan` (`PLanN`), `max_its` or `max_deg`, or change `nslices`. The search uses
random vectors, so completeness is very likely but not proved. Compare
`len(r)` with `info["ecount"]` and its standard error `info["ecount_stderr"]`.

The methods and their defaults follow
[EVSL](https://www-users.cse.umn.edu/~saad/software/EVSL/): R. Li, Y. Xi, L. Erlandson and
Y. Saad, *The Eigenvalues Slicing Library (EVSL)*, SIAM J. Sci. Comput. 41 (2019),
[doi:10.1137/18M1170935](https://doi.org/10.1137/18M1170935), and H.-r. Fang and Y. Saad,
SIAM J. Sci. Comput. 34 (2012), [doi:10.1137/110836535](https://doi.org/10.1137/110836535).
