# Lanczos projections and quadrature

`schurilu.planczos` keeps its original array return type. Use
`lanczos_tridiagonal` when a quadrature or estimator needs the recurrence.

```python
import numpy as np
import schurilu as si

A = np.diag([1., 2., 4., 8.])
b = np.ones(4)
t = si.lanczos_tridiagonal(A, b, m=4)
np.testing.assert_allclose(t.quadrature(np.log), np.log(64.))
np.testing.assert_allclose(t.quadrature(np.reciprocal), b @ np.linalg.solve(A, b))
w, p = t.nodes_weights(k=2)
np.testing.assert_allclose(p.sum(), 1.)
```

`d` and `e` store the diagonal and subdiagonal in the original units.
`weight` is the initial quadratic form. For a fixed positive definite
preconditioner `P = F F*`, `M` applies the inverse of `P`. The starting
vector in the transformed space is `z = F⁻¹ b` and the projected
operator is `H = F⁻¹ A F⁻*`. The default approximation to `z* f(H) z`
includes the weight `z* z`. Specify `normalized=True` for unit weight.
A vectorized function must be finite at the selected nodes.

The default uses full reorthogonalization. For large runs, `reorth=k`
uses the last `k` directions. Setting it to zero keeps just the three-term
recurrence and may lose orthogonality. Storage for the basis is bounded
by a constant times `n (k + 1)`. Check `steps` and `reason` before
evaluating prefixes. The run can reach the requested step count, exhaust
the dimension, or stop early on an invariant subspace. Both Python and
compiled backends compute these data in a single run.

Both Lanczos interfaces require Hermitian products and a positive definite
inverse action. They reject a declared incompatible operator and detect a
significant imaginary part of a projected diagonal or inverse quadratic
form. These checks use the product of the two vector norms to allow for
roundoff. They cannot certify an arbitrary callback on unvisited vectors.
