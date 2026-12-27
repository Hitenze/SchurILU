# Optional PTSS operators

The adapters require a separate PTSS installation. Install `ptss_cext`,
the `ptss` package and PyTorch in the same Python environment.
The adapters load PTSS on the first setup call. Importing
SchurILU and using the [blocked kernels](kernels.md) require none of these
optional packages.

For uncompressed self and cross products with physical parameter
derivatives, see [direct PTSS evaluation](kernels-ptss-direct.md).

```python
import numpy as np
from schurilu.kernels import matrix, ptss

x = np.linspace(0., 20., 256)[:, None]
b = np.random.default_rng(11).normal(size=(len(x), 3))
options = dict(kind="matern32", length_scale=.1, amplitude=1.2)

k = ptss.h2(x, noise=.05, compression_tol=1e-7, **options)
y, dl, df, ds = k.with_grad(b)

h = ptss.hss(x, leaf_size=32, compression_tol=1e-8, **options)
answer = h.solve(b)
original = matrix(x, **options)
print(np.linalg.norm(h @ answer - b) / np.linalg.norm(b))
print(np.linalg.norm(original @ answer - b) / np.linalg.norm(b))
print(h.storage_stats())
```

All factories take `X` in sample-major order `(n, d)`. The adapters own a
read-only snapshot. Pass a real vector of length `n` or a real block `(n, k)`.
The working dtype, `float32` or `float64`, applies to both input conversions and
results. Empty blocks and single columns keep their shapes. The native H²
interface accepts one block per call except with a single point. Native HSS
products and solves work on one vector at a time. The wrappers transpose and
copy at the boundary as needed. No GPU or MPI transport is involved.

`h2` and `hss` accept scalar `length_scale`, `amplitude` and `noise` with the
same meaning as [the reference kernels](kernels.md). The choices of `kind`
are `"gaussian"`, `"matern32"`, `"matern52"` and `"matern"`. The adapters require
`1 < nu < 128` for the general Matérn in the working precision. The C++
Bessel function has implementation-defined behavior at higher orders.
Use `with_params(**changes)` to rebuild,
and `capabilities` and `derivative_names` to inspect the available operations.

For `1 < nu < 1.5`, PTSS's general Matérn derivative formula can lose
accuracy near coincident points. Its C++ kernel switches to the zero-distance
limit when `sqrt(2*nu) * distance / length_scale < 1e-6`. The direct, H²,
HSS, preconditioner and GP adapters reject length or coordinate derivatives
in this regime for distinct points. Exact duplicates use the analytic limit.
For close pairs use [SciPy derivatives](kernels.md).

For more than three coordinates, PTSS evaluates Gaussian, Matérn 3/2 and
Matérn 5/2 distances with squared norms and dot products. The direct, HSS,
preconditioner and GP adapters first subtract a common center to reduce
cancellation. GP prediction uses the training center. The public point
snapshots keep the original coordinates. When a squared length scale can
round away even after centering, use the SciPy kernel evaluator. The PTSS
general Matérn uses coordinate differences directly. AFN searches for
neighbors using dot products in all dimensions, so standalone AFN and GP
training with AFN also remove large shared offsets before that search.

For extreme length scales, the direct, H², HSS and preconditioner adapters
change coordinate units by a power of two before calling PTSS. This protects
the third and fourth powers used internally by derivative kernels. Length
and coordinate partials, gradient traces, Schur products and ULV solves are
converted back to the caller's units. The original and transformed points
must both fit the native squared-distance range.

| Operation | H² | HSS |
| --- | --- | --- |
| Coordinates | 1–3 | Any positive dimension supported by PTSS |
| Derivatives | `length_scale`, `amplitude`, `noise` | `amplitude`, `noise`, `x`, `y`, `xy` |
| Shift | Applied in PTSS | Applied after the scaled product |
| Solve | Use a suitable iterative method | ULV on the compressed matrix for `noise=0` |
| Tuning | `compression_tol` and `leaf_size` | Also `impl="serial"` or `"omp_v1"` |

`k.derivative("length_scale") @ b` returns just the length-scale partial.
The H² length-scale tree compresses the derivative of the underlying kernel
independently. For HSS, `h.derivative("x", axis=i)` and
`h.derivative("xy", axis=(i, j))` build new trees for the coordinate partials.
`block(rows, cols)` extracts the represented entries via selector products in
batches of up to 32 columns. This can be expensive. Schur and mixed partial
diagonals also use selectors.

`h.solve` reuses PTSS's ULV plan on later calls. The native interface has no
shift parameter for ULV. With both signal and noise present use an iterative
method on the shifted operator. Inspect the residual against the original
kernel as well as the compressed operator. A successful factorization supplies
no positive-definiteness guarantee. HSS exposes its native transpose operation.

## Derivative Schur complement

```python
B, S = ptss.schur_hss(x, axis=0, kind="matern52", length_scale=.12,
                      compression_tol=1e-7, leaf_size=32, impl="serial")
v = S.solve(b)
```

The pair represents the unshifted covariance `B` and `S = C - E B⁻¹ Eᵀ`.
`E` is the first-argument coordinate derivative and `C` the mixed derivative
on the same axis. PTSS builds `B` with a tighter tolerance because the Schur
complement depends on its inverse. Ill-conditioned covariances and cancellation
in `S` can hurt accuracy, especially for Gaussian kernels. `impl="serial"`
builds `S` without a dense copy. Choosing `impl="omp_v1"` allows a dense
construction workspace of about `2*n*n` values. An explicit `nthreads` changes
the OpenMP setting inside PTSS. Omit it to retain the existing setting.

## Measuring time and space

`storage_stats()` reports the native setup time, snapshot bytes and adapter
layout copies for coordinates, RHS and results. Views over the same native
object share counters. HSS also reports logical payload and estimated metadata
for each representation. The estimate excludes construction and factorization
workspace. PTSS exposes no equivalent H² representation size.

Run each configuration in a fresh Unix process to measure peak resident memory.
The script samples the process high-water mark before and after setup, before
the reference products and solves.

```bash
python benchmarks/kernels_ptss.py --storage hss --tol 1e-3
python benchmarks/kernels_ptss.py --storage hss --tol 1e-8
python benchmarks/kernels_ptss.py --storage schur
python benchmarks/kernels_ptss.py --storage schur --impl omp_v1 --threads 2
```

Check the residual against the original kernel as well as the compressed
matrix. The two residuals can differ substantially at loose tolerances.
The difference of two process peaks only estimates new allocation pressure.

For research using these methods, consider citing the relevant PTSS, HiGP and
H2Pack work. Use upstream citation instructions and follow each dependency's
license when distributing external code or binaries.

## Factory and estimation

The kernel factory also accepts `matrix(X, storage="h2", engine="ptss")`
and `matrix(X, storage="hss", engine="ptss")`. These paths are local to a
single process. They do not schedule distributed trees. Importing the
factory does not load the native extension.

The [estimators](estimators.md) accept native PTSS preconditioners through
their factor, solve and three-derivative interfaces. PTSS does not export a
standalone log determinant for these factors. Supply `logdet_P` separately
when needed. The budgeted `P.dense_logdet(max_bytes=...)` is suitable for
small reference checks only. The native SchurILU Nyström, AFN and FSAI
objects have analytic log determinants in both layouts. To compare all
sampled PCG iterates and every Lanczos prefix with PTSS, run
`python benchmarks/ptss_prefixes.py --output prefixes.json` with PTSS and
Torch installed.
