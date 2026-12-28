# FGMRES

Flexible GMRES solves a general square system $Ax = b$ with right
preconditioning. Like GMRES, it minimizes the residual norm over a growing
subspace and restarts after `restart` steps to bound memory. Unlike GMRES,
it stores the preconditioned vectors, so the preconditioner may change
from one step to the next: an inner iterative solve or any other
nonlinear operation can serve as `M`. `fgmrez` is the same method in
complex arithmetic.

[API reference](/reference/api/#fgmres)

| Property | Value |
| --- | --- |
| Systems | Square and nonsingular, real or complex |
| Preconditioning | Right, may vary from step to step |
| Memory | `2 * restart + 1` vectors of length $n$ |
| Right-hand sides | One, or [several at once](/solvers/block/) |
| Stopping | `max(atol, tol * norm(b))` on the true residual (see [conventions](/solvers/#stopping-test)) |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

FGMRES is the default solver for nonsymmetric and indefinite systems, and
the natural partner of every preconditioner in SchurILU. With a fixed
preconditioner it produces the same iterates as right-preconditioned
GMRES, at the cost of `restart` extra stored vectors. For Hermitian positive
definite systems, [PCG](/solvers/pcg/) needs less memory and work per
step.

## How it works

Start from $x_0$ with residual $r_0 = b - Ax_0$, $\beta = \lVert r_0 \rVert$
and $v_1 = r_0 / \beta$. Step $j$ preconditions the current basis vector,
$z_j = M_j^{-1} v_j$, multiplies by $A$ and orthogonalizes the result
against $v_1, \dots, v_j$ (Arnoldi's method). After $m$ steps,

$$
A Z_m = V_{m+1} \bar H_m,
\qquad Z_m = [z_1, \dots, z_m],
$$

where $V_{m+1}$ has orthonormal columns and $\bar H_m$ is
$(m+1) \times m$ upper Hessenberg. For $x = x_0 + Z_m y$ the residual is
$V_{m+1}(\beta e_1 - \bar H_m y)$, so the best $x$ in this affine space
solves a small least-squares problem:

$$
x_m = x_0 + Z_m y_m,
\qquad
y_m = \arg\min_y \lVert \beta e_1 - \bar H_m y \rVert_2 .
$$

Givens rotations reduce $\bar H_m$ to triangular form one column at a time.
After step $j$ the last rotated entry $g_{j+1}$ of the right-hand side
gives the residual norm $|g_{j+1}|$ without forming $x_j$.

```text
r ← b − A x;  β ← ‖r‖
while β > max(atol, tol·‖b‖) and fewer than maxiter iterations
    v(1) ← r / β;  g ← β e(1)
    for j = 1, …, restart
        z(j) ← M⁻¹ v(j)                  # may differ from step to step
        w ← A z(j)
        for i = 1, …, j:  h(i,j) ← (v(i), w);  w ← w − h(i,j) v(i)
        h(j+1,j) ← ‖w‖;  v(j+1) ← w / h(j+1,j)
        rotate column j of H and g;  stop the cycle if |g(j+1)| is small
    y ← solve the triangular system;  x ← x + Z y
    r ← b − A x;  β ← ‖r‖                # true residual, then restart
```

SchurILU's details:

- **Orthogonalization.** One pass of modified Gram–Schmidt.
- **Breakdown.** If $h_{j+1,j} \le \varepsilon \lVert A z_j \rVert$, the
  cycle ends. When the triangular factor is then numerically singular, the
  minimum-norm least-squares solution is used instead of back substitution.
- **Convergence.** A cycle ends early when the estimate $|g_{j+1}|$ meets
  the tolerance. The solution is then updated and the true residual
  recomputed; if it does not meet the tolerance, the method restarts from
  it. `maxiter` counts iterations across all cycles.
- **Scaling.** The right-hand side, residual and step are scaled by powers
  of two, so very large or very small data do not overflow.

### fgmrez

`fgmrez` runs the same algorithm in at least `complex128`.
`fgmres` already switches to complex arithmetic when `b`, `x0`, `A` or
`M` has a complex dtype, so a complex matrix or a complex factor object
works with either solver. Use `fgmrez` when the complex values are hidden
from the dtypes: a Python callable has none, and `fgmres` raises
`TypeError` when such a callable returns complex values in a real solve.
The example below preconditions a real indefinite matrix with the ILU of
a complex-shifted copy:

```python
import numpy as np
import scipy.sparse as sp
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
n = A.shape[0]
b = np.random.default_rng(0).standard_normal(n)
Mz = si.ilut(A - 0.1j * sp.eye(n), droptol=1e-2, lfil=10)
try:
    si.fgmres(A, b, M=lambda v: Mz.solve(v))
except TypeError as exc:
    print("fgmres:", exc)
for solver, P in ((si.fgmres, Mz), (si.fgmrez, lambda v: Mz.solve(v))):
    x, info = solver(A, b, M=P, tol=1e-8, restart=30, maxiter=2000)
    residual = np.linalg.norm(b - A @ x.real) / np.linalg.norm(b)
    print(solver.__name__, x.dtype, info, f"{residual:.1e}")
```

<!-- output -->
```text
fgmres: preconditioner returned complex values in a real solve; use fgmrez
fgmres complex128 0 7.8e-09
fgmrez complex128 0 7.8e-09
```

Passing the factor object itself lets `fgmres` see its complex dtype.
The solution of a real system computed in complex arithmetic is complex;
take its real part.

## From the literature

GMRES is due to Saad and Schultz
([1986](/reference/bibliography/#saad-schultz-1986)) and its flexible
variant to Saad ([1993](/reference/bibliography/#saad-1993)). Saad's book
states what changes in the flexible version:

> As can be seen, the main difference with the right preconditioned
> version, Algorithm 9.5, is that the preconditioned vectors
> $z_j = M_j^{-1} v_j$ must be saved and the solution updated using these
> vectors.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.4.1, p. 288

and that the minimization property survives:

> The approximate solution $x_m$ obtained at step $m$ of FGMRES minimizes
> the residual norm $\lVert b - Ax_m \rVert_2$ over $x_0 + \mathrm{Span}\{Z_m\}$.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.4.1, p. 289

The price of restarting is that this minimization only covers the current
cycle:

> A well known difficulty with the restarted GMRES algorithm is that it can
> stagnate when the matrix is not positive definite.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §6.5.5, p. 179

## Usage

The restart length matters most on indefinite problems. Here the shifted
Laplacian has 11 negative eigenvalues:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-2, lfil=10)
for restart in (15, 20, 30, 50):
    history = []
    x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=restart, maxiter=2000,
                        callback=history.append)
    print(f"restart={restart:2d}  info={info}  iterations={len(history)}")
```

<!-- output -->
```text
restart=15  info=0  iterations=311
restart=20  info=0  iterations=293
restart=30  info=0  iterations=164
restart=50  info=0  iterations=82
```

Each iteration of a cycle orthogonalizes against all earlier basis
vectors, so long cycles cost more per iteration and need
`2 * restart + 1` stored vectors; but each restart throws away the
subspace built so far.

### A varying preconditioner

Any function of the vector can serve as `M`. Here each application runs
a few PCG iterations with ILU(0) to a loose relative tolerance, so the
preconditioner is a different (nonlinear) operator at every step:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilu0(A)
calls = []

def inner(v):
    y, _ = si.pcg(A, v, M=M, tol=1e-1, maxiter=10, callback=calls.append)
    return y

history = []
x, info = si.fgmres(A, b, M=inner, tol=1e-8, restart=20, callback=history.append)
print(f"info={info}  outer={len(history)}  inner={len(calls)}")
print(f"{np.linalg.norm(b - A @ x) / np.linalg.norm(b):.1e}")
```

<!-- output -->
```text
info=0  outer=8  inner=41
8.6e-10
```

Eight outer iterations use 41 inner PCG iterations in total. Standard
GMRES would need a fixed operator here; FGMRES does not, because it
updates the solution with the stored $z_j$.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Sparse or dense matrix, `LinearOperator` or callable. |
| `b` | required | Right-hand side, shape `(n,)` or `(n, 1)`; `(n, k)` for [several](/solvers/block/). |
| `x0` | `None` | Initial guess; zero when omitted. Third positional argument. |
| `M` | `None` | Inverse action of the preconditioner (see [operators](/solvers/#operators-and-preconditioners)). |
| `tol` | `1e-6` | Relative tolerance, against the norm of `b`. |
| `maxiter` | `1000` | Maximum number of iterations across all restarts. |
| `restart` | `20` | Steps per cycle (capped by $n$). |
| `atol` | `None` | Absolute tolerance; `None` means zero. |
| `callback` | `None` | Called with the absolute residual norm (or its estimate) after every iteration. |
| `method`, `block_size`, `deflation` | `"auto"`, `None`, `None` | For several right-hand sides only; see [there](/solvers/block/#parameters). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |

Both functions return `(x, info)`: `info=0` on convergence, otherwise the
number of iterations taken. `fgmrez` takes the same arguments.

<References :entries='["saad-schultz-1986", "saad-1993", "saad-2003"]' />
