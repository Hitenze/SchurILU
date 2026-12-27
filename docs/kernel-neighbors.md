# Neighborhoods for triangular inverse factors

```python
import numpy as np
from schurilu import kernels

X = np.random.default_rng(7).random((90, 2))
K = kernels.matrix(X, noise=.1, length_scale=[.2, .7])
pattern = kernels.neighbor_pattern(K, neighbors=6, landmarks=[4, 8])
pattern.check(K.with_params(noise=.2))
i = 14
ids = pattern.indices[i, -pattern.counts[i]:]
block = K.block(ids, ids)
```

`neighbors` counts previous non-landmark samples, excluding the diagonal.
Earlier means smaller global sample index. For each local row the pattern
keeps the nearest eligible points sorted by global ID followed by the row
itself. Padding on the left uses −1. Landmark rows have zero length and must
be skipped. Do not pass padding to block evaluation, since −1 is a valid
negative index. Repeated points are distinct samples. Equal distances are
resolved in favor of smaller global IDs.

Euclidean neighborhoods are independent of all kernel parameters. The
optional `metric="scaled"` uses coordinates divided by the ARD scales.
Narrow coordinate ranges are centered at a shared endpoint before
division to retain small differences at large common offsets.
Rebuild the pattern if the ARD scales change. An isotropic scale leaves the ordering
unchanged. `pattern.check(K)` checks coordinates, ordering, row layout and
metric. `workers` controls SciPy KD-tree queries, independent of BLAS and
Torch. Avoid oversubscribing the host when combining workers with MPI.

Within each partition the search recursively queries earlier halves with
a KD-tree. Small leaves use bounded dense distance tiles. In MPI mode source
partitions rotate through the ring and each rank merges its best candidates
from all preceding ranks. This gives global rather than block-local
neighborhoods while retaining only the local output and a source packet.
All ranks share one power-of-two rescaling for the distance search. When
the coordinate range is too wide for squared distances, the search uses
bounded tiles and accumulates distances with `hypot`. This fallback, large
tie sets and high dimension can lead to quadratic work.
