# Selected PCG iterates

Use `si.pcg_snapshots` to retain the starting approximation and sampled
increments of independent PCG runs from zero. The ordinary `pcg` callback
and result stay unchanged. Snapshot collection is opt-in.

```python
import numpy as np
import schurilu as si

A = np.diag(np.linspace(1., 10., 40))
B = np.random.default_rng(42).normal(size=(40, 3))
s = si.pcg_snapshots(A, B, base=3, maxiter=7, depths=[4, 5, 6, 7])
reference, _ = si.pcg(A, B, method="pseudo", maxiter=7, tol=0.)
np.testing.assert_allclose(s.estimate(), reference, atol=1e-12)
```

Specify `depths` for reproducible checks, or `nsamples` and `seed` to draw
depths independently with replacement. `probabilities` supplies one positive
weight per depth in `base+1, …, maxiter`, normalized before drawing. The
default is uniform. `maxiter` bounds the sampling support. The actual run
ends at the largest requested sample or earlier convergence.

- `x_base` has the shape of the input. `x_prev` and `x_diff` add a leading
  sample dimension for the preceding iterate and the last increment.
- `samples` and `prob` give the selected depths and their probabilities.
  `steps` and `info` describe each column. A positive status records the
  truncation depth. A column converges at a relative residual of `tol`, by
  default 32 machine epsilons, and stays fixed at later requested depths.
  Rounding can keep an ill-conditioned column above it.
  Nonpositive curvature raises a breakdown error.
- Each column uses the scalar recurrence. The native backend can batch
  products while preserving independent states. Overlapping depths are
  captured once. No run is restarted to obtain a prefix.

For a draw at depth `j` the estimate is `x_base + (x_j - x_{j-1}) / p_j`.
Taking its expectation telescopes to the finite terminal iterate. This
identity assumes the draw follows the stated distribution. A deterministic
subset of depths generally has a different average. A finite terminal
iterate can itself have error relative to an exact solve.
