# Distributed kernel operators

Install `schurilu[distributed]` with an MPI runtime. Run the same Python script on
each process, for example with `mpiexec -n 2 python example.py`.

```python
from schurilu import kernels
from schurilu.distributed import RowLayout

rows = RowLayout.from_global_size(1025)
X = rows.random(seed=17, columns=2)
B = rows.random(seed=18, columns=3)
K = kernels.matrix(X, layout=rows, length_scale=.23, noise=.2)
Y = K @ B
D = K.derivative("length_scale") @ B
assert Y.shape == D.shape == (rows.nloc, 3)
```

`X`, right-hand sides and products hold local rows. `K.shape` and the
indices to `K.block(i, j)` are global. Every operation above including
construction, derivatives, blocks, diagonal and transposes is collective.
Block indices may differ by rank. A distributed block fetch exchanges just
the requested coordinates, so request bounded sets. Empty partitions are valid.

`V, D = K.block_with_derivative(i, j, name="length_scale")` shares the
coordinate exchange between the two blocks. A self-covariance fetches the
union of both index sets once. A cross-covariance fetches distinct indices
once per point set. The indices may differ by rank. Use the same derivative
name, axis and `include_noise` setting on all ranks.

For cross-covariances pass `kernels.matrix(X, Y, layout=(rows, cols))`.
Use the same communicator for both layouts. The product accepts `cols.nloc`
rows. Its transpose accepts `rows.nloc`. Observation noise is added only
for identical global sample indices in a self-covariance. The diagonal
contains this process's entries up to the smaller global dimension.

## Memory and communication

In `exchange="ring"` mode each process owns the target points and rotates
a source packet holding coordinates and matching input rows. A process
performs `p - 1` exchanges for `p` ranks. Working memory is bounded by
local input/output, source buffers sized for the largest partition and
the local evaluator's tile storage. The optional `exchange="allgather"`
replicates the source packet on every process. Use it only for smaller
problems.

Both modes reuse the local operator for the block owned by this process.
Symmetric operators evaluate only one triangle of the local tile grid.
Remote blocks are evaluated in full. The observation noise derivative is
the identity on a self-covariance and zero on a cross-covariance. Its
products, cache, diagonal and blocks still use collective validation but
exchange no point or right-hand-side values.

`K.cached(max_bytes=limit)` stores the local rows of the full matrix.
The limit applies to the persistent cache on each rank. A rectangular
cached transpose uses reductions to the column owners. A derivative or
`with_params` creates a fresh blocked operator unless a new cache is
requested. Cache setup and use require consistent choices across ranks.

`K.redistribute(group_layout)` builds a self-covariance on each slice group.
All processes on the original communicator participate. Each subgroup must
own the full global index range across its members. This duplicates one
set of points per group, without gathering the full set on each member.

## Parameter and neighborhood support

The same ARD scales, general Matérn parameter and coordinate derivatives
are supported as on one process, subject to the selected engine. For example
`K.derivative("xy", axis=(1, 0))` differentiates the target in axis 1 and
the source in axis 0. An ARD length scale partial needs `axis=i`.
`K.local_blocks(ids, include_noise=True)` accepts a rank-local integer
array of global neighbor indices shaped `(batch, width)` and returns
`(batch, width, width)`. If every rank requests only its own samples,
each reuses the local evaluator. Otherwise all ranks participate in the
exchange, including those with empty batches. It deduplicates requested
coordinates and sends only remote data. The returned array remains dense
within each neighborhood.

For `CustomKernel` use the same implementation and metadata on every rank.
Only capabilities, scalar options and names are compared. Callback code and
captured values are local, so give distinct kernels distinct names. Use a
local pure callback without MPI operations. The number of tiles evaluated
on each rank can differ.

## Comparing local and mixed neighborhoods

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 python benchmarks/kernels_mpi.py --n 1025 --dim 2 --repeats 21
mpiexec -n 2 python benchmarks/kernels_mpi.py --n 513 --dim 24 --ard --repeats 21
```

[The benchmark](../benchmarks/kernels_mpi.py) reports median milliseconds
over repetitions, taking the slowest rank each time. It measures a product
with four right-hand sides, the corresponding noise derivative, then
neighborhood batches drawn from the local and global sample ranges.
Add `--engine torch` or `--exchange allgather` to change the evaluation or
communication backend. Use small inputs since the untimed accuracy check
replicates point sets and right-hand sides for a serial SciPy reference.
