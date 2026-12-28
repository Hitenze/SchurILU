# Nested kernel compression on local or MPI rows

```python
import numpy as np
from schurilu import kernels

X = np.random.default_rng(73).random((1536, 2))
K = kernels.matrix(X, length_scale=.19, noise=.01)
H = kernels.h2(K, leaf_size=48, compression_tol=1e-5)
print(H.storage_stats())
print(H.check_error(probes=4, seed=23))
Y = H @ X
```

Equivalently, construct `kernels.matrix(X, storage="h2", ...)` or
`kernels.matrix(X, storage="hss", ...)`. The default engine is SciPy.
Select `engine="torch"` for Torch CPU evaluation, or `engine="ptss"`
for the optional [single-process PTSS adapter](kernels-ptss.md).

Use `kernels.nystrom(H.source, rank=...)` or `kernels.afn(H.source, ...)`
to build preconditioners from the original signal. A compressed covariance
can be positive definite with observation noise while its signal-only
landmark block is indefinite. To intentionally use the compressed block
for Nyström, choose appropriate landmark jitter explicitly. Neither the
block extractor nor the preconditioner silently shifts the matrix.

`kernels.h2(K)` accepts a blocked CPU self-covariance or one of its
derivatives. It uses the existing signal evaluator, including optional
Torch. It requires no external hierarchy package. With
`K = kernels.matrix(X_local, layout=rows, ...)`, the same call builds a
distributed H² representation. The point set, vectors and answers use
the original local order at the interface.

## Tree and approximation

1. Assign ordered Morton keys, breaking ties by global sample ID. Regular
   sample sort and a balancing exchange put whole leaves on their owners.
   A complete binary tree is used. `leaf_size` is an upper bound of at least
   two points. The first 16 nonconstant coordinate axes determine ordering.
   All dimensions enter the kernel and the bounding boxes. A small input
   can have fewer leaves than ranks.
2. Share bounding boxes, node owners and ranges. The leftmost leaf owner
   owns each parent. A pair becomes a far interaction when the gap between
   its boxes is positive and at least `eta` times the larger diameter.
   Pairs that remain close at leaves keep dense blocks. A smaller `eta`
   can reduce near-field storage but increase the ranks needed for accuracy.
3. For a cluster's far partners and the partners of its ancestors, start with
   up to `sample_size` ordered points **per partner**, including endpoints.
   Apply pivoted QR to the sampled interaction to choose skeleton points.
   A leaf interpolates its points. A parent only interpolates skeletons
   from its children. Nonsymmetric kernels fit both interaction directions.
   Check the approximation at up to 32 separate gap midpoints per partner.
   For a failed validation, double the sample count at that node until
   validation succeeds, the exterior is exhausted, or a rank cap binds.
   Look at `resampled_nodes` and `largest_proxy_set` to assess this cost.
4. On products, pass compressed coefficients up the tree, exchange them
   along far edges and propagate accumulated fields down to the leaves.
   Dense near blocks exchange leaf vectors. The transpose reverses
   contributions for nonsymmetric kernels. Restore input sample order.

The interpolation test targets a relative Frobenius error of
`compression_tol / max(depth, 1)` **on sampled rows**. When there are
held-out samples, the QR tail threshold is one quarter of this target.
This gives no global
error bound. A cap via `max_rank` can cause additional error. Larger proxy
sets can help when the samples miss narrow interactions. Neither
high-dimensional data nor a tightly clustered point set is guaranteed to
compress. For accuracy checks, compare `H @ B` with `K @ B`, and check
residuals against K after any solve. `H.check_error` returns an observed
relative error over fresh sign probes. This explicitly pays for exact
kernel products.

`H.derivative(name, axis=...)` compresses the physical derivative of K
using a separate interpolation. It does not differentiate a discrete
skeleton selection. `H.block(rows, cols)` extracts the represented entries
in batches of up to 32 selector columns. It can be costly for many
columns. The diagonal is stored without compression. Observation noise is
kept separate from the signal so that `include_noise=False` preserves even
a small signal variance in the presence of large noise. `H.with_params`
rebuilds geometry and all numeric factors.

## Memory and communication

Inspect `H.storage_stats()` for local and total numerical array bytes,
ranks by level, near and far block counts, capped nodes, sampled error
and local communication counters. The representation uses FP64 for the
basis and coupling algebra, evaluating kernels at the source precision.
`max_bytes` bounds the retained tree, permutation, basis and interaction
arrays on each rank. It excludes the source, Python metadata, native
library buffers, temporary setup samples and solve workspace. A dense
source cache, if explicitly requested, remains resident separately.
`setup_sent_bytes`, `last_sent_bytes` and corresponding receives count
array payloads, excluding local transfers, object headers, integer
scheduling metadata and reduction traffic. These are not network timings.

Repartitioning, construction, products, block extraction and error checks
are collective. `H.redistribute(group_layout)` uses the source layout
exchange and constructs an independent distributed tree per slice group.
The whole input is replicated across groups, with local ownership within
each group. MPI and SciPy/Torch worker counts should fit the available
cores together.

## Weak admissibility and HSS

`S = kernels.hss(K, leaf_size=48, compression_tol=1e-6)` applies the same
basis construction to every off-diagonal sibling interaction. The only
dense near blocks are the diagonal leaves. Unlike H², touching clusters
are also approximated. This can raise the required rank, especially in
higher dimensions. Points next to a cluster can carry most of its
interaction when the length scale is a few point spacings. Validation
therefore also uses parts of each partner that shrink toward the cluster,
down to whole leaves. A cluster that fails is fitted on up to `sample_size`
points of each part before the sample count is doubled.
Compare `S.storage_stats()` and `S.check_error()`
against the strongly admissible version on the intended data. A rank cap
limits storage but may spoil positive definiteness even if K is SPD.
Use an explicitly blocked operator if compression is not helpful.

## Symmetric HSS factorization

```python
import schurilu as si

K = kernels.matrix(X, noise=.2, length_scale=.19)
S = kernels.hss(K, leaf_size=48, compression_tol=1e-6)
P = S.factorize()
b = X[:, 0]
x = P.solve(b)
print(P.logdet(), np.linalg.norm(S @ x - b), np.linalg.norm(K @ x - b))
x, status = si.pcg(K, b, x0=x, M=P, tol=1e-9)
```

Symmetric ULV eliminates the orthogonal complement of each active
interpolation basis with Cholesky. A parent receives the two reduced
Schur blocks and the triangular factors of the active bases. The owner
of the parent also owns the left sibling's coupling. It assembles
only that local front. At the root, all remaining degrees of freedom
are eliminated. Forward elimination and back substitution exchange
reduced right-hand sides along the same edges. Neither a global matrix
nor a global solution is required. On MPI rows use `distributed.pcg` on
the original distributed K for the final correction.

`P = S.factorize(shift=δ)` represents S + δ I, where δ is a nonnegative
**additional** shift. Observation noise is already included in S.
A nonpositive pivot raises a collective error. Small positive pivots can
also result from roundoff, for example with duplicate points. A pivot
at most `√(m ε)` times the largest diagonal of a front of order `m`
triggers an additional test, using FP64 machine epsilon. The solver
rejects the suspect block `T` when LAPACK estimates
`1 / ‖D T⁻¹ D‖₁ ≤ m ε`. The squared diagonal
scales in `D` are the larger of the rotated variances and the variances
obtained by rotating only the diagonal of the original front. This test
is local to each front. Always check the full residual.

Try tighter compression or explicitly choose an appropriate shift, which
changes the represented system. No shift is inserted automatically. `P.solve(B)` and
`P.logdet()` refer to that shifted representation. `P.factor(B)` and
`P.factor(B, inverse_transpose=True)` apply F and F⁻ᵀ for its implicit
square root F Fᵀ. Reuse the factorization across calls. For convenience,
`S.solve(B)` lazily caches unshifted factors. When it builds them it also
solves for random signs and compares the result with K on 64 rows. The
compression error grows by up to the condition number of K, so a small
noise term can spoil the solution of an accurate S. A warning reports
relative residuals above 100 times `compression_tol`. The array bytes of
the cached factors appear separately in `S.storage_stats()` as
`local_cached_factor_bytes` and `total_cached_factor_bytes`. A factor returned directly by `factorize`
is owned by the caller and reports its own statistics.

`P.storage_stats()` reports local factor bytes, maximum front order, root
order and eliminated row counts. `max_bytes` on `factorize` bounds
retained factor arrays in addition to the matrix. `max_front_bytes`
bounds the size of one real FP64 square front before assembly. LAPACK
scratch arrays and simultaneous intermediates require additional memory.
Large ranks can produce a dense front at the root. Set these limits
before tackling data with unknown compressibility.

## Reproducible diagnostics

For each configuration launch a fresh process. The following examples
measure setup, first and median products, per-rank storage, process peak
RSS and residuals. In MPI mode they use the maximum elapsed time of the
ranks. `--solve` also records the direct-solve residuals and PCG correction.

```bash
python benchmarks/hierarchies.py --storage h2 --n 1536 --dim 2
python benchmarks/hierarchies.py --storage hss --solve --n 1536 --dim 1
mpiexec -n 4 python benchmarks/hierarchies.py --mpi --storage hss --solve
python benchmarks/hierarchies.py --engine ptss --kind matern52 --storage hss --dim 1 --n 256 --design grid --scale .02 --noise 0 --solve --tol 1e-9 --dense-check
```

Use `--output results.json` for machine-readable data. Add
`--engine torch --threads 4` for the local Torch provider. Limit BLAS
and OpenMP threads externally for reproducible comparisons. Process peak
RSS includes imported libraries and earlier allocations. A difference in
high-water marks does not measure the exact working set of one operation.

For a small local comparison, repeat the last command with `--engine scipy`.
`--dense-check` explicitly materializes the uncompressed covariance **after**
timing. It reports the dense spectral endpoints, and a reference solve when
the minimum eigenvalue exceeds `n * eps * lambda_max`. This threshold flags
unresolved spectra in working precision. A close pair of samples with no
observation noise can leave a covariance numerically singular. To reproduce
such a case use `--design random --scale .19` with the same dimension,
kernel, sample count and seed. Always inspect `original_residual` and
`pcg_status` when present. A small product error or successful ULV
factorization alone cannot certify a solution.
