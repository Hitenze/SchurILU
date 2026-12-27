# Eigenpairs and spectral intervals

Use `schurilu.eigen` to obtain eigenpairs and check residuals. For a few
Ritz values from a fixed number of steps, see
[Lanczos and Arnoldi estimates](/solvers/eigenvalues/).

| Goal | Driver | Selection |
| --- | --- | --- |
| Smallest or largest Hermitian eigenvalues | `eigen.extreme(A, k)` | `which="SA"` or `"LA"` |
| Nearest Hermitian eigenvalues to a real target | `eigen.near(A, k, sigma)` | Shift-invert with a nonsingular shifted system |
| Pairs in a closed interval | `eigen.solve(A, (a, b))` | EVSL polynomial or rational filtering |
| Low end of a real symmetric pencil | `eigen.solve(A, (a, b), solver="schurcheb", neig=k)` | Domain decomposition and a reduced projection |
| Real or complex general eigenproblem | `eigen.eigs(A, k)` | Ordered Krylov–Schur, with optional shift and left vectors |

## Extreme eigenpairs

A real standard problem uses thick-restart Lanczos by default. A mass
matrix, constraints, block start, preconditioner or complex Hermitian
problem selects LOBPCG. This example excludes a known null vector.

```python
import numpy as np
from scipy.sparse import diags
from schurilu import eigen

A = diags(np.arange(20.))
Y = np.eye(20, 1)
r = eigen.extreme(A, 2, constraints=Y, which="SA", tol=1e-9)
w, V = r
assert r.converged
np.testing.assert_allclose(w, [1., 2.], atol=1e-8)
np.testing.assert_allclose(Y.T @ V, 0., atol=1e-10)
np.testing.assert_allclose(A @ V, V * w, atol=1e-8)
```

`M` in $A v=\lambda M v$ is a positive definite **mass matrix**. The
`preconditioner` keyword accepts the approximate inverse used in LOBPCG.
In [PCG](/solvers/pcg/) the inverse action is passed as `M`.

## Intervals and shifts

The diagonal pencil below has eigenvalues 1, 2, 3 and 4. Check both the
equation and orthogonality in the mass inner product. For complex
Hermitian interval and shift problems pass `hermitian=True`.

```python
import numpy as np
from scipy.sparse import diags
from schurilu import eigen

A = diags([2., 6., 12., 20.], format="csr")
M = diags([2., 3., 4., 5.], format="csr")
r = eigen.solve(A, (1.5, 3.5), M=M)
w, V = r
np.testing.assert_allclose(w, [2., 3.])
np.testing.assert_allclose(A @ V, (M @ V) * w, atol=1e-10)
np.testing.assert_allclose(V.conj().T @ (M @ V), np.eye(2), atol=1e-10)
```

Use `spectrum_bounds`, `spectral_density`, `eigenvalue_count` and
`slice_spectrum` under `eigen` to plan an interval calculation. PLanN,
PLanR and PSI use polynomial filters. RLanN and RLanR need shifted
solves. Check slice diagnostics, repeated eigenvalues and cross-slice
orthogonality. A small residual certifies a returned pair but cannot
show that a slice contains every requested vector. SchurCheb keeps
matches among the `neig` lowest projected values, so its cutoff matters.

```python
import numpy as np
from scipy.sparse import diags
from schurilu import eigen

A = diags(np.arange(1., 101.))
r = eigen.near(A, 3, 42.25)
assert r.info["converged"]
np.testing.assert_allclose(r.eigenvalues, [41., 42., 43.])
```

With explicit matrices `near` reuses a sparse LU. For a matrix-free
operator supply a `solve_shift(z, rhs)` that returns the solution of
$(A-zM)X=\mathrm{rhs}$. A rational filter can require complex shifts
even with real input. Check the original eigenproblem after any
shift-and-invert transformation.

## General matrices

A real Schur block can span two columns. Asking for one eigenvalue may
return both members of a conjugate pair. Requesting left vectors requires
an adjoint product. This interface solves the standard square problem.
It has no mass-matrix argument.

```python
import numpy as np
import scipy.sparse as sp
from schurilu import eigen

A = sp.block_diag((np.array([[3., -8.], [6., 3.]]), sp.diags(np.linspace(-1., 2., 36))),
                  format="csr")
r = eigen.eigs(A, k=1, left=True, tol=1e-10)
w, V = r
assert r.converged and len(w) == 2
U = r.left_eigenvectors
np.testing.assert_allclose(A @ V, V*w, atol=1e-8)
np.testing.assert_allclose(A.T @ U, U*w.conj(), atol=1e-8)
```

For nearly defective matrices inspect the invariant subspace as well as
the individual vectors. Compare `A @ r.schur_vectors` with
`r.schur_vectors @ r.info["schur_form"]` for a standard problem.

## MPI ownership

Create a `distributed.RowOperator` or a
[row-distributed covariance](/guide/kernel-matrices/#distribute-rows)
and call the corresponding `eigen.mpi` driver on every rank. Vectors from
the row interface contain local rows. Eigenvalues and small projected
matrices are shared. Form residuals with the collective operator and
reduce the squared norms across ranks.

For explicit input the original interval interface returns full vectors
by default. A root-owned sparse LU also concentrates shifted solves on
one rank. Supply a collective shifted solve to distribute that work.
SchurCheb accepts explicit real symmetric matrices and can distribute
subdomains and shifts. Its structural graph and projected problem still
consume memory on the root.
