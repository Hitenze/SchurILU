# Lanczos projections and quadrature

`schurilu.planczos` returns the Ritz values. Use `lanczos_tridiagonal`
when a quadrature or estimator needs the recurrence.

```python
import numpy as np
import schurilu as si

A = np.diag([1., 2., 4., 8.])
b = np.random.default_rng(0).normal(size=4)
t = si.lanczos_tridiagonal(A, b, m=4)
np.testing.assert_allclose(t.quadrature(np.log), b**2 @ np.log(np.diag(A)))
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
inverse action. They raise `ValueError` if an operator declares
`is_hermitian = False` (or `is_symmetric = False` for real data), or if an
explicit complex matrix has ‖A − A*‖ above 5 percent of ‖A‖ in the
Frobenius norm. For other complex operators they look at the imaginary part
of the quadratic forms. It may reach half of the real part for `M` and half
of ‖x‖‖Ax‖ for `A`, because a solve with a nearly singular matrix has
rounding errors of this kind. Smaller deviations go unnoticed.
