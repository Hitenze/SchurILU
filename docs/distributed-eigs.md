# General eigenproblems over MPI

`schurilu.eigen.mpi.eigs` is [`eigen.eigs`](eigs.md) for a
[row-distributed operator](distributed.md), with the same options and checks.
A shift requires `solve_shift`. Each rank holds its rows of the basis and
`O(m²)` small dense workspace.

All ranks use the same options, including `seed`. Only local rows of
`v0`, the matrix action and both sides of a shifted solve are needed.

```python
import numpy as np
from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

rows = RowLayout.from_global_size(50)
d = np.arange(rows.start, rows.stop) + 0.2j
A = RowOperator(rows, lambda x: d*x, rmatvec=lambda x: d.conj()*x, dtype=complex)
r = eigen.mpi.eigs(A, 2, sigma=4.3+0.1j, left=True,
                   solve_shift=lambda z, b: b/(d-z),
                   solve_adjoint_shift=lambda z, b: b/(d.conj()-z))
assert r.converged
assert r.local_eigenvectors.shape == (rows.nloc, 2)
np.testing.assert_allclose(r.eigenvalues, [4.+0.2j, 5.+0.2j])
X_on_root = r.gather_vectors(root=0)
```

`local_schur_vectors` and `local_left_eigenvectors` follow the same row
layout. When needed, call `gather_schur_vectors` or `gather_left_vectors`
collectively.
