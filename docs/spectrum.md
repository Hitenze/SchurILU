# Spectral bounds, density and eigenvalue counts

New after version 0.3.0. These functions describe the spectrum of a real
symmetric or complex Hermitian matrix or pencil `A v = λ M v` before any
eigenpair is computed. [`eigen.evsl`](evsl.md) computes the eigenpairs in an interval.

| Function | Result |
|---|---|
| `spectrum_bounds` | `(lmin, lmax)` enclosing the spectrum |
| `spectral_density` | Smoothed density of states with counts and their sampling error |
| `eigenvalue_count(A, M, a, b)` | Estimated number of eigenvalues in `[a, b]` |
| `slice_spectrum(density, a, b, nslices)` | Points that divide `[a, b]` into parts with equal estimated counts |
| `exact_density` | The same smoothed curve from known eigenvalues |

```python
import numpy as np
from scipy.sparse import diags
from schurilu import eigen

A = diags(np.linspace(0., 10., 1001))
lo, hi = eigen.spectrum_bounds(A)
np.testing.assert_allclose([lo, hi], [0., 10.], atol=1e-6)

density = eigen.spectral_density(A, method="kpm", seed=1)
count = density.count(2., 5.)  # the exact number is 301
assert abs(count - 301.) < 5*density.count_stderr(2., 5.)
print(eigen.slice_spectrum(density, 2., 5., 3))  # close to [2, 3, 4, 5]
```

## Inputs

`A` and `M` can be matrices, `LinearOperator` objects or functions. For a
function also pass `n`. Products must be in float64 or complex128. Pass
`hermitian=True` for a complex pencil. Matrices are checked for symmetry entry
by entry and operators with two random vectors.

`M` must be positive definite. `bsolve` applies its inverse:

| `bsolve` | Action |
|---|---|
| `"lu"` (default) | Sparse LU of an explicit `M` |
| `"poly"` | Chebyshev polynomial in `M` with relative error at most `bsolve_tol` and degree at most `bsolve_deg`. It raises `ValueError` if the error is larger |
| function | `x -> M⁻¹ x`. Its relative error is measured by a few Lanczos steps and moves the bounds outwards. An error of 0.5 or more raises `ValueError`, and so does a count or slice if the error hides the eigenvalues |

The inverse of a lumped mass matrix is not `M⁻¹`. Pass the lumped matrix as `M`
to get the spectrum of that pencil.

## Bounds

Thick-restart Lanczos computes both ends and moves each one outwards by its
residual norm. `tol=1e-8` limits the residual relative to the eigenvalue, or to
`1e-4` times the spectral radius for an end closer to zero, and always to the
width `lmax - lmin`. The bounds also move out by the rounding errors and by the
error of `bsolve`. Use
[`eigen.extreme`](extreme.md) if you need the eigenvalue itself. A warning
reports ends that are still inaccurate after `maxit` restarts.

## Density and counts

`method="lanczos"` runs `msteps` Lanczos steps from each of `nvec` random
vectors and replaces every quadrature node by a Gaussian of width `sigma`.
Each probe stores `2 n msteps` numbers while it runs.

`method="kpm"` averages Chebyshev moments up to degree `deg` and damps them. It
stores a few vectors. The given `bounds` must enclose the spectrum. It raises
`ValueError` when the moments show that they do not. By default a short Lanczos
run finds them. A real operator with a block product receives up to
16 vectors at a time.

For a pencil the random vectors are `W g` with `W Wᴴ = M⁻¹` and Gaussian `g`.
`bsqrt` can supply `x -> W x`, for example `L⁻ᴴ x` with `M = L Lᴴ`. A wrong `W`
raises `ValueError`. The default is a polynomial for `M^(-1/2)` or the
factors of `M`.

The density integrates to one over `[lmin, lmax]`, by default the extreme Ritz
values: Gaussians are cut at these ends and rescaled, and the KPM curve is
reflected there. So `count(0., b)` holds all zero eigenvalues of a positive
semidefinite matrix. Pass tight `bounds` if you pass any. Peaks at repeated
eigenvalues can be narrower than the spacing of `density.x`, use `count` instead of
summing `density.y`. `count(a, b)` multiplies the integral by `n`. `count_stderr(a, b)` is the standard error over the random
vectors. It leaves out the smoothing, which counts eigenvalues within about
`sigma` (or `(lmax - lmin)/deg` for KPM) of `a` or `b` only in part.

With the default options the Lanczos density is about five times as wide as
that of KPM. It suits a plot of the spectrum. For counts and slices use `method="kpm"`, the
default of `eigenvalue_count`. Raise `deg` when a few eigenvalues lie far from
the rest and most of the spectrum fills a small part of `[lmin, lmax]`.

The methods follow L. Lin, Y. Saad and C. Yang, *Approximating spectral
densities of large matrices*, SIAM Review 58 (2016),
[doi:10.1137/130934283](https://doi.org/10.1137/130934283). The options and
their defaults follow [EVSL](https://www-users.cse.umn.edu/~saad/software/EVSL/).
