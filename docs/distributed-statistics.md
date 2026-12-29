# Lanczos and PCG samples on distributed rows

Run the examples collectively. Only the initial vector and the PCG iterates
have local rows. The tridiagonal, quadrature, selected depths, probabilities,
step counters and solver statuses are identical on every rank.

```python
import numpy as np
from schurilu import distributed as dist

rows = dist.RowLayout.from_global_size(65)
d = np.linspace(1., 5., rows.n)[rows.rows]
A = dist.RowOperator(rows, lambda x: d*x)
b = rows.random(1234)
T = dist.lanczos_tridiagonal(A, b, m=24, reorth=8)
q = T.quadrature(np.log, min(T.steps, 12))
samples = dist.pcg_snapshots(A, b, base=3, maxiter=20, nsamples=8, seed=1)
x_local = samples.estimate()
```

See [Lanczos](lanczos.md) and [PCG snapshots](pcg-snapshots.md) for the
mathematical conventions. Give all ranks the same options, including the
seed or explicit depths. `M.solve` accepts local vectors, and may also
handle local blocks for PCG when `M.accepts_blocks` is true. Collective
callbacks must call the same communications in the same order on all ranks,
including ranks that own zero rows. The MPI recurrence uses local NumPy
vectors with global inner products accumulated in FP64 or complex128. MPI
reduction order can affect late iterates, particularly after a loss of
orthogonality. The default full Lanczos reorthogonalization uses two
families of local basis vectors. With `reorth=w` it retains at most `w` pairs.
