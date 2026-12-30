# Eigenvalue solvers

Use `schurilu.eigen` for eigenpairs in a **closed interval** of a real symmetric
matrix, or of a pencil `A v = λ M v` with a symmetric positive definite mass
matrix. The default working precision is float64. Use `hermitian=True` for
complex Hermitian interval and shift targets. The default installation needs NumPy
and SciPy. Neither PyTorch nor MPI is required for serial problems.
For constrained or preconditioned problems use [extreme](extreme.md).
For general operators use [eigs](eigs.md).

```python
import numpy as np
import scipy.sparse as sp
import schurilu as si

A = sp.diags([2., 6., 12., 20.], format="csr")
M = sp.diags([2., 3., 4., 5.], format="csr")
r = si.eigen.solve(A, (1.5, 3.5), M=M)
w, V = r
np.testing.assert_allclose(w, [2., 3.])
np.testing.assert_allclose(V.T @ (M @ V), np.eye(2), atol=1e-10)
print(r.residuals)
```

In these calls `M` multiplies the vectors. The `M` in `si.planczos` and the
linear solvers applies an approximate **inverse**. Keep the two roles separate.

## Choose the target

| Goal | Call | Contract |
|---|---|---|
| Smallest or largest Hermitian eigenpairs | `si.eigen.extreme(A, k, which="SA", M=M)` | [TRLan or LOBPCG](extreme.md). Add `preconditioner=P` for an inverse action. Use `constraints=Y` to exclude a subspace. |
| General real or complex matrix | `si.eigen.eigs(A, k, left=True)` | [Krylov–Schur](eigs.md), preserving real Schur pairs. For a target use `sigma=`. An adjoint action is required for left vectors. |
| Search an interval, including repeated eigenvalues | `si.eigen.solve(A, (a, b), M=M)` | EVSL-style spectrum slicing. Check warnings and the individual slice records. |
| Find the low end of a spectrum with a domain decomposition | `si.eigen.solve(A, (a, b), M=M, solver="schurcheb", neig=k)` | Keep the pairs inside the interval among the `k` smallest projected values. A small `k` can omit pairs, which gives a warning. |
| Extreme eigenpairs of a real symmetric operator | `si.eigen.trlan(matvec, n, nev=k, which="SA")` | Thick-restart Lanczos. `"LA"` selects the largest algebraic values. Inspect the returned `TRLanResult.converged`. |
| Eigenvalues closest to a real target | `si.eigen.near(A, k, sigma, M=M)` | Shift-invert iteration with sparse LU or a supplied shifted solve. |
| Estimate the number in an interval | `si.eigen.eigenvalue_count(A, M, a, b)` | Stochastic spectral density estimate, subject to sampling and smoothing error. |
| Dominant Schur subspace or preconditioned Ritz values | `si.arnoldi` or `si.planczos` | Existing Krylov APIs and return types remain unchanged. |

The common interval interface is `solve(A, interval, *, M=None, solver="evsl", **options)`.
It forwards the options to the selected driver. The drivers are also directly
available as `si.eigen.evsl(A, M, a, b, ...)` and
`si.eigen.schurcheb(A, M, a, b, neig=..., ...)`. Use `interval` in the common
interface and `a`, `b` in direct calls. The existing
`si.solve(A, b, solver="pcg")` solves a linear system.

## Extreme eigenpairs

The high-level [`extreme` driver](extreme.md) chooses the method
from the problem. `eigen.mpi.extreme` uses the same options and stores local
vector rows. The lower-level real `trlan` interface remains available.

```python
a = np.r_[np.zeros(3), np.arange(1., 48.)]
r = si.eigen.trlan(lambda x: a * x, len(a), nev=3, which="SA", m=15, tol=1e-10)
assert r.converged
np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-10)
```

A single starting vector may see just one direction of a repeated eigenspace.
By default, TRLan searches for missed directions from a fresh random start
when requesting several pairs or supplying `v0`. It repeats the search if
the leading eigenvalues change. This is a probabilistic check. It costs extra
operator products. `converged` always relies on residuals from new products.
By default TRLan accepts a residual of `1e-8` times the eigenvalue, or `1e-14`
times the largest Ritz value if that is larger. A positive `tol`
is absolute in the operator's units. Setting `tol=0` selects float64 machine epsilon.
Use `check_multiplicity=False` for a residual-only stopping rule when that
tradeoff is appropriate.

The default steps per cycle are `max(2*nev, min(20, n//2))`, capped at `n`.
Setting `m >= n` or `nev == n` forms the operator explicitly. On the iterative
path all searches share the `maxiter * m` product budget. Check `r.converged`
even if `r.nconv == nev`. The search can run out of steps after finding
accurate Ritz pairs. Try a larger `m` for tightly clustered eigenvalues.
SchurCheb uses the residual-only stopping rule internally to collect
interpolation vectors across shifts and performs its own final projection.

## Eigenpairs nearest a shift

```python
import numpy as np
import scipy.sparse as sp
from schurilu import eigen

d = np.arange(1., 101.)
r = eigen.near(sp.diags(d), 3, 42.25)
assert r.info["converged"]
np.testing.assert_allclose(r.eigenvalues, [41., 42., 43.])
```

The target `sigma` can be between eigenvalues, but the shifted matrix
must be nonsingular. The iteration uses the mass inner product for
`(A − sigma M)⁻¹ M`, orders the inverse Ritz values by magnitude, and
extracts eigenpairs from the original pencil. The returned eigenvalues
are in ascending order. Require `1 <= k <= m < n`, so the driver never
materializes a matrix-free operator to compute the full spectrum.

Explicit matrices use a reusable sparse LU. Supply `solve_shift(z, rhs)`
for a matrix-free operator. See the shifted-solve protocol below. The
residual limit applies to each original eigenpair. It is relative to the
eigenvalue by default and absolute for a given `tol`.
The first solve estimates a power of two that brings the inverse products
close to the scale of the input vectors. Lanczos uses this same multiplier
throughout the search. `info["inverse_scale_exponent"]` gives its base-two
exponent and `info["inverse_tol"]` gives the tolerance for the scaled
inverse equation. Each shifted solve still has its own `shift_tol` check.
If needed, up to two inverse iterations can refine the selected block
within the `maxiter * m` solve budget. Check `info["converged"]` for
partial results and `info["shift_solver"]` for shifted solve diagnostics.

`eigen.mpi.near` accepts explicit matrices and a start vector on rank
zero. It distributes matrix rows, gathers right-hand sides to rank zero
for shifted solves and replicates the final result. With a row operator,
provide a collective `solve_shift` taking and returning local rows and,
if needed, local rows of `v0`. The resulting `RowEigResult` keeps
`local_eigenvectors` on their owners. All ranks can call
`gather_vectors(root=0)` to collect them on one rank.

For complex Hermitian pencils set `hermitian=True` on `near` or
`mpi.near`. The shift remains real. The Lanczos basis, inner products and
projected pencil use complex128 arithmetic and conjugate transposes.
Explicit lower-precision inputs are promoted. Use float64 or complex128
for MPI row operators. A supplied `solve_shift` must handle a complex
right-hand side even at a real shift. Explicit matrices are checked for
Hermitian symmetry. A probe check can reject some invalid operators, but
the caller remains responsible for Hermiticity and positive definiteness
of the mass operator.

For `near`, EVSL and the spectrum tools, rebuild float32 or complex64
operators at double precision before solving. Promoting an already
rounded product cannot recover the missing digits. For example, specify
`dtype=np.float64` when constructing a kernel operator. Stored matrices
can be promoted before the first product. An operator declaring
`is_symmetric=False` (real) or `is_hermitian=False` (complex) is rejected.

## EVSL-style spectrum slicing

```python
from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(20, 20)
r = eigen.solve(A, (0.4, 0.8), method="PLanR", nslices=2)
for part in r.info["slice_results"]:
    print(part.interval, part.converged, len(part.eigenvalues))
```

`PLanN` and `PLanR` use polynomial filters with ordinary and thick-restart
Lanczos, respectively. `PSI` uses polynomial subspace iteration. `RLanN` and
`RLanR` use rational filters with explicit matrices or a shifted solver.
Both drivers also offer `rational="ls"`. Use `dos="kpm"` or
`dos="lanczos"` for the spectral density estimate.

Polynomial methods accept a SciPy `LinearOperator` or a function `x -> A @ x`
with `n`. For an operator mass matrix pass `bsolve="poly"` or a function
implementing `M⁻¹`. An optional `bsqrt` applies a factor `W` satisfying
`W Wᵀ = M⁻¹`. It draws the probes of the density estimates, and a wrong `W`
raises `ValueError`. By
default a polynomial applies `M^(-1/2)`. If `M` is too ill-conditioned for
it, an explicit `M` uses its factors, and an operator `M` uses the best
available polynomial, with a warning if its error exceeds 5%. A kernel matrix
implemented by a blocked product can use this path without assembling the
full matrix. Choose `bounds` yourself only when they enclose the spectrum.

```python
op = lambda x: A @ x
r = eigen.evsl(op, n=A.shape[0], a=0.4, b=0.8, method="PLanN")
```

### Complex Hermitian intervals

All five EVSL methods support complex128 products and eigenvectors with
`hermitian=True`. Eigenvalues, residual norms, slice cuts and tolerances
remain real. SchurCheb supports real symmetric matrices only.

```python
import numpy as np
from schurilu import eigen

A = np.array([[2., 1j], [-1j, 2.]])
r = eigen.solve(A, (0., 2.), hermitian=True, method="PLanR")
np.testing.assert_allclose(r.eigenvalues, [1.])
np.testing.assert_allclose(r.eigenvectors.conj().T @ r.eigenvectors, [[1.]])
```

This path uses NumPy and SciPy in original coordinates and skips diagonal
scaling. A basis of width `m` on `n` rows takes `16 n m` bytes. A mass
basis, work vectors, dense projections and sparse factors require additional
space. A full-band search can grow to `m = n`. The mass matrix must be
Hermitian positive definite. Residuals use the complex original pencil,
and the orthogonality diagnostic uses `Vᴴ M V`.

For `RLanN` and `RLanR`, the two conjugate poles of a pair act on the same
complex input. Each application solves both shifted systems and checks both
residuals, with default `shift_tol=1e-8`. The direct solver reuses the upper
pole's LU factorization for the adjoint solve. A user callback must accept
shifts in both half-planes and complex right-hand sides, including for
`rational="ls"`. The solver records both calls in `info["shift_solver"]`.

### Bounds, density and counts

The serial and MPI interfaces expose `spectrum_bounds`, `spectral_density`,
`eigenvalue_count` and `slice_spectrum`. A sampled density stores quadrature
nodes or Chebyshev moments per probe. `count_stderr` estimates the standard
error from independent probes. It excludes errors in spectral bounds,
smoothing and polynomial truncation. With one probe it returns NaN.

With the default options the Lanczos density is about five times as wide as that
of KPM. Use `method="kpm"`, the default of `eigenvalue_count`, for counts and slices.

With `method="kpm"` (or `dos="kpm"` in an interval solve), real matrices
and operators with block products share a Chebyshev recurrence across
up to 16 independent probes. This reuses each kernel tile and batches MPI
exchanges. The width decreases for large problems to keep each new
float64 work array within 4 MiB or one column, whichever is larger.
The global order determines the width on every rank, including empty
ranks. A vector-only product, a user mass solve or complex probes keep
the scalar path. The seed still selects individual probes. Reported KPM
product and solve counts measure vectors even when the operator sees a
block. Floating-point summation order can change with the block width.

An inexact mass solve widens the bounds. The relative error of a `bsolve`
function is measured by a few Lanczos steps. An error of 0.5 or more raises
`ValueError`, and so does a count or slice of a part of the spectrum if the error
hides where the eigenvalues lie. The inverse of a lumped mass matrix is not `M⁻¹`.
Pass the lumped matrix as `M` instead.

By default the density spans the extreme Ritz values, so `count(0., b)` holds all
zero eigenvalues of a positive semidefinite matrix. `info["bounds"]` encloses the
spectrum. Pass tight `bounds` if you pass any.

For an EVSL solve, inspect `info["ecount"]`, `info["ecount_stderr"]`,
`info["seed"]`, `info["dos_deg"]` and `info["dos_nvec"]`. These refer to
the probe estimate over the target clipped to the spectral bounds. The
Lanczos smoothing width used by the interval driver is the spectral width
divided by twice the smaller of the matrix order and `dos_deg`. Each probe
contributes once, even across MPI slice groups. When the target is wholly
outside the bounds, no probes run and both the count and its sampling
error are zero.

```python
import numpy as np
from schurilu.distributed import RowLayout, RowOperator
from schurilu.eigen import mpi

layout = RowLayout.from_global_size(128)
d = np.arange(layout.start, layout.stop, dtype=float)
A = RowOperator(layout, lambda x: d * x)
lo, hi = mpi.spectrum_bounds(A)
dos = mpi.spectral_density(A, bounds=(lo, hi), seed=4, nvec=20)
print(dos.count(20, 80), dos.count_stderr(20, 80), dos.info["seed"])
print(mpi.slice_spectrum(dos, 20, 80, 3))
```

The MPI tools accept real float64 row operators or explicit matrices on
rank zero. The latter path scatters matrix rows once and exchanges full
input vectors for matrix products. The small density estimate is available
on every rank. For generalized problems the mass solve defaults to a
polynomial for row operators and root LU for explicit input. A `bsolve(x)`
or `bsqrt(x)` callback takes local vectors with row operators and full vectors
on rank zero with explicit matrices. Check `info["bsolve_err"]` for the
relative error sampled across the estimated mass spectrum when using a
polynomial. An insufficient `bsolve_deg` for the requested `bsolve_tol`
raises an error for the mass solve. The polynomial for density probes has
its error in `info["bsqrt_err"]`.

Pass `hermitian=True` to `spectrum_bounds` or `spectral_density` for
complex Hermitian pencils in serial or MPI. Both use complex128 vectors,
including circular Gaussian density probes. The resulting density, counts
and bounds are real. The optional `bsqrt` callback must satisfy
`W Wᴴ = M⁻¹`. When a mass polynomial is requested, the default tolerance
in Hermitian mode is 1e-12. The estimates depend on the sampled mass
spectrum and cannot certify definiteness or completeness.

### Shifted solves

A callback `solve_shift(z, B)` returns the solution of `(A − zM) X = B` in
the original coordinates. Here `M = I` for a standard problem. The
right-hand side and solution have the same shape. For real pencils, rational filters use
complex poles in the upper half-plane and combine their conjugate terms
analytically. The least-squares filter can pass complex right-hand sides
after the first solve. The mass solve `bsolve` remains a separate operation.

```python
import numpy as np
from schurilu import eigen

d = np.arange(1., 21.)
def solve_shift(z, b):
    return b / (d - z)

r = eigen.evsl(lambda x: d * x, n=d.size, a=4., b=8., method="RLanR",
               solve_shift=solve_shift, rational="ls", num_poles=2)
np.testing.assert_allclose(r.eigenvalues, [4., 5., 6., 7., 8.])
```

Each callback result is checked for shape, finiteness and residual.
`shift_tol` bounds the relative residual per nonzero right-hand side
(absolute for a zero column). Its default for callbacks is `1e-8`.
Set it explicitly to check the built-in shifted sparse LU solves as well.
Those may exceed it by the rounding error of a backward stable solve,
`128 eps (‖A‖₁ + |z| ‖M‖₁) ‖x‖`, which matters only next to an eigenvalue.
Checked solves disable diagonal scaling so the callback and residual
refer to the original coordinates. A failed check raises an exception.
Even a small inner residual can perturb a sensitive rational filter.
Inspect both the final eigenpair residuals and `info["shift_solver"]["shifts"]`.
The latter records each checked shift's solve count, number of built-in
factorizations and worst residual. Cache any factors inside your callback
by shift and matrix version.

## SchurCheb

```python
from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(20, 20)
solver = eigen.SchurCheb(A, ndom=8)
r = solver.solve(a=0.0, b=0.2, neig=10, nnode=8, check_dd=True)
print(r.info["ritz_values"], r.info["unconverged_shifts"])
```

This class reuses the partition across intervals and needs explicit matrices.
The search space also holds the eigenvectors of the interior blocks up to half an
interval length above `b`, at most `node_vectors` of them. They supply
eigenvectors that vanish on the interface, such as those on a part of the graph
that no interface unknown reaches, and values close to a pole of the Schur
complement. With `interior_solver="ilu"` connected parts with more than 600
rows and an interface neighbor are left out to avoid their fill.

`info["converged"]` requires that every returned pair satisfies
`‖A v - λ M v‖ <= residual_tol max(|a|, |b|) ‖M v‖`, by default with
`residual_tol=1e-5`, that the interval holds no more than `neig` eigenvalues
and that the inner solves succeeded. The driver warns otherwise.
`info["relative_residuals"]` gives the left side divided by the scale on the right
and `info["nconv"]` the number of pairs within the limit. For smaller
errors raise `nnode` or `node_vectors`.

The default partitioner uses the compiled k-way
partitioner when installed and the spectral partitioner otherwise. The choice
is independent of the numerical backend. Set `partition="spectral"` to use
the same partitioning algorithm on both types of installation.

Each partition caches the union of the two sparsity patterns for shifted
blocks. The first successful interior LU supplies a fill-reducing ordering.
Later shifts reuse that ordering and still pivot and factor the new values.
ILUTP works in the original interior order. `info["shift_structure"]`
reports the total ordering and factorization counts over the lifetime of
this partition, summed across MPI processes. `info["projected_bytes"]`
gives the size of the two dense projected matrices. For basis rank `r`,
they require `16 * r**2` bytes. Use `max_projected_bytes` to reject an
oversized projection after orthogonalization. Solver workspace and the
distributed basis require additional memory. MPI reduces Gram products
in panels of at most `orth_block` rows. Only rank zero stores both
projected matrices and solves the dense eigenproblem. The timing entries
`project` and `projected_solve` separate these costs.

The default interior solve uses exact sparse LU. If LU fill is expensive, try
`interior_solver="ilu"` with `interior_tol=1e-12`. This uses SchurILU's ILUTP
and FGMRES on shifted interior blocks. Set `interior_maxiter` (default 500)
to limit total FGMRES steps per right-hand side and `interior_restart`
(default 50) to limit the cycle length. These positive integers are
independent of `maxiter` for the node eigensolver. MPI ranks must agree
on them. The command line accepts `-interior_maxiter` and `-interior_restart`.
The `info["interior"]` dictionary reports these limits as `maxiter` and
`restart`, the total `iterations` across solves and the number of `failures`.
If a solve misses its tolerance the driver warns and uses the available
iterate. Check the final residuals before accepting the eigenpairs.

On the Python backend each shift can reuse two SciPy sparse triangular
solves prepared from the local ILUTP factors. Setup checks the ordering,
fill and a known solution. Extreme scales, replaced pivots or a failed
check keep the original substitutions. The cache and setup workspace
use additional space proportional to the local factor size and interior
dimension. `info["interior"]["ilu_nnz"]` counts the original ILUTP entries.
FGMRES still checks convergence against the shifted interior matrix.

A single application with `interior_tol=None` skips FGMRES and its step
limits. The Schur complement depends on
each shift. A precomputed Schur complement at zero generally cannot be reused
for all shifts. Check partition warnings and the final residuals. The Krylov
tolerance `tol`, relative to `max(|a|, |b|) ‖M‖₁`, controls the node solves, not the accuracy of the final interpolation.

### Explicit row input for MPI SchurCheb

Use `layout` when each process owns a contiguous range of explicit rows.
Local matrices have shape `(layout.nloc, layout.n)` with global column
indices. Both CSR and dense row blocks work. Supply matching rows for
`M` in a generalized problem.

```python
import numpy as np
import scipy.sparse as sp
from schurilu.distributed import RowLayout
from schurilu.eigen import mpi

layout = RowLayout.from_global_size(240)
i = np.arange(layout.nloc)
j = i + layout.start
B = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(i), layout.n))
A_local = 2 * B
for d in (-1, 1):
    inside = (0 <= j + d) & (j + d < layout.n)
    A_local -= sp.csr_matrix((np.ones(inside.sum()), (i[inside], j[inside] + d)),
                             shape=B.shape)
solver = mpi.SchurCheb(A_local, layout=layout, ndom=8)
try:
    result = solver.solve(0., .01, neig=10, nnode=6)
    local_vectors = result.local_eigenvectors
finally:
    solver.free()
```

The solver gathers only the unweighted graph for partitioning on rank
zero. Each process receives its numerical subdomain rows directly. The
default `ncol=1` distributes the pencil over all ranks. More node columns
replicate one partition per column, up to one full matrix per process at
`ncol=layout.size`. The result is a `RowEigResult` in the original layout.
`info["local_ritz_vectors"]` retains the local rows of the lowest `neig`
Ritz vectors, including those outside the interval, when vectors were
requested. `info["halo_values"]` reports the total number of remote
coefficients received for Schur products, projection products and output
row redistribution. The column grid and both sparse exchange patterns can
be reused across intervals. Call `free()` collectively after the last solve.

## Results and stopping

The drivers return `EigResult`. Eigenvalues are ascending and the corresponding
eigenvectors occupy columns in the original order. `eigvecs=False` omits the
vectors. The reported residuals use `‖A v − λ M v‖₂` in the original coordinates.
Inspect `info` for timings, the selected backend, and driver diagnostics.

The default residual limits follow the scale of the problem. `extreme`, `near`
and `eigs` accept a pair with a residual of at most `1e-8 |λ| ‖M x‖`, or
`1e-12 ‖A‖ ‖x‖` for eigenvalues close to zero. `extreme` and `eigs` without a
shift use `1e-14` in place of `1e-12`. The width of the spectrum, or the distance
to the shift, replaces `|λ|` where it is smaller, down to `1e-12 |λ|`. EVSL multiplies the default of its method
(`1e-6` to `1e-10`) by `max(|a|, |b|) ‖M x‖` and keeps a roundoff floor.
A given `tol` is absolute in all of them. `info["tol"]` reports the largest
limit in use. If a slice cannot converge the driver warns and can return a
partial or empty result. A small residual certifies an individual approximate
pair. For the total number each slice is searched again orthogonally to the pairs
found, until a random start vector shows that nothing is left (a wrong claim has a
probability of about 1e-6). A slice where this search does not finish has
`converged=False`, and eigenvalues can be missing.

### Orthogonality across slices

An individual residual tolerance does not bound the mass-orthogonality
error of vectors from different slices. For EVSL, set
`refinement="check"` to measure `‖Vᵀ M V − I‖F` after merging. The
`cross_slice` diagnostic counts both triangular parts of the error between
different spectral intervals. A value exactly on an interior cut belongs
to the upper interval for this diagnostic.

```python
from schurilu import eigen
from schurilu.utils import fd3d

r = eigen.solve(fd3d(20, 20), (0.4, 0.8), method="PSI", nslices=2,
                tol=1e-8, refinement="ritz")
print(r.info["refinement"])
```

`"ritz"` also solves the small projected pencil in the merged subspace.
It keeps all original validated pairs if the projection loses rank,
moves values outside the interval, materially worsens orthogonality, or
violates the residual tolerance. Check `status` and the `before` measurements
in `info["refinement"]`. The `products` field counts extra applications of
`A` to individual columns for refinement, separate from the solver's count.
Both modes require a dense Gram matrix of order the number of returned
pairs. The default `"none"` skips this work. These options also work with
`eigvecs=False` and the MPI EVSL driver.

## Backends and MPI

The serial and MPI drivers follow `si.use_backend`, `si.set_backend` and
`SCHURILU_BACKEND`. The compiled path accelerates real CSR products and
Chebyshev recurrence. Operator callbacks execute in Python.

Install `schurilu[distributed]` with an MPI runtime for distributed work.
Run the same script on each process, for example with `mpiexec -n 2 python example.py`.

```python
from schurilu.eigen import mpi
from schurilu.utils import fd3d

A = fd3d(20, 20)
r = mpi.solve(A, (0.4, 0.8), nslices=2, ngroups=2)
print(r.eigenvalues)
```

Use `mpi.evsl` and `mpi.schurcheb` for the driver-specific interfaces.
`comm` defaults to `MPI.COMM_WORLD`. EVSL uses `ngroups` to distribute slices,
and SchurCheb uses `ncol` for the process grid. Supply identical options on
all ranks. With full matrices, both drivers return a copy of the result to
each rank. Pass the matrices on every rank for SchurCheb. EVSL also accepts
matrices on rank zero and `None` on the remaining ranks. With explicit
matrices, EVSL rational filters gather vectors to the group leader for
each shifted solve. The shifted callback runs on that leader and must avoid
collectives that include other ranks. Explicit `hermitian=True`, `v0`, `n`
or custom mass options default to one group and keep the pencil in the
original coordinates. Pass a full start vector on rank zero. Set
`ngroups` explicitly to run concurrent slices with these options. Each
group leader receives the full CSR pencil and scatters its rows to the
group. Define callbacks on all ranks. A full-vector `bsqrt` runs on rank
zero for density probes. Full-vector `bsolve` and `solve_shift` run on the
group leaders during slice solves. Factor memory scales with the number
of groups.

The MPI EVSL driver supports `hermitian=True` for all five methods. Use
float64 or complex128 row operators, whose local products are promoted to
complex128 in this mode. Pass a local complex start vector with row input,
or a full one on rank zero with explicit input. Inner products, residual
norms, subgroup transfers and the optional global refinement preserve
complex entries. Use `group_operator` or `redistribute` for concurrent
Hermitian slice groups with row operators.

With row operators, the five EVSL methods keep the basis and output
distributed and take their communicator from `A.layout`. Use a local `v0`.
Mass callbacks and `solve_shift` are collective and work on the local rows.
Rational filters need the latter callback. Row operators bypass diagonal
scaling. The same eigensolver options apply across the ranks, including
`refinement="ritz"`. The density estimate records `ecount_stderr` when the
solver samples probes. To assemble vectors, every rank must participate.

```python
from schurilu.distributed import RowLayout, RowOperator
from schurilu.eigen import mpi
import numpy as np

layout = RowLayout.from_global_size(80)
d = np.arange(layout.start, layout.stop, dtype=float)
A = RowOperator(layout, lambda x: d * x)
result = mpi.solve(A, (12., 19.), nslices=2, refinement="ritz",
                   v0=np.ones(layout.nloc), dos_nvec=6, dos_deg=25)
V_local = result.local_eigenvectors
V_root = result.gather_vectors(root=0)
```

### Concurrent slice groups for row operators

Row inputs default to one group. To run slices concurrently, specify
`ngroups` and use operators with `redistribute(layout)`, or provide a
collective `group_operator(layout)` factory. Every parent rank calls it
once with its new group layout, which covers all rows of the pencil across
the group. The factory returns `A`, `(A, M)`, or a mapping with `A` and
optional `M`, `bsolve`, `solve_shift`. All returned operators and callbacks
must use the group communicator. For example, using the diagonal operator
above with at least two processes,

```python
def group_operator(group):
    diagonal = np.arange(group.start, group.stop, dtype=float)
    return {
        "A": RowOperator(group, lambda x: diagonal * x),
        "solve_shift": lambda z, rhs: rhs / (diagonal - z),
    }

result = mpi.solve(A, (12., 19.), method="RLanR", nslices=4, ngroups=2,
                   group_operator=group_operator, dos_nvec=6, dos_deg=25)
```

The parent pencil handles bounds, density probes and final residuals.
Provide any parent `bsqrt` or `bsolve` separately. A user mass solve
needed by polynomial filters must also be supplied for each group.
Rational filters take their shifted solve from the factory. Start vectors
and returned eigenvectors exchange overlapping row ranges directly.
Each group stores the entire pencil across its members, so using more
groups increases the number of rows handled per process.

The separate `schurilu.parallel` API uses PyTorch's CPU thread pool.

For command-line examples, run `python -m schurilu.eigen` to list the
`schurcheb`, `evsl` and `landos` drivers.
