# Conjugate gradients

The preconditioned conjugate gradient method (PCG) solves $Ax = b$ when
$A$ is Hermitian positive definite, with a preconditioner $M$ that is
Hermitian positive definite too. It needs only a few vectors of storage
and minimizes the $A$-norm of the error at every step. `pcg` detects
breakdowns, which signal that $A$ or $M$ is not positive definite, and
reports them through a negative `info`.

[API reference](/reference/api/#pcg)

| Property | Value |
| --- | --- |
| Systems | Hermitian (real symmetric) positive definite |
| Preconditioner | Fixed and Hermitian positive definite |
| Memory | Four vectors of length $n$ |
| Right-hand sides | One, or [several at once](/solvers/block/) |
| Return codes | `0` converged, `maxiter` not converged, `-k` breakdown at iteration `k` |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use PCG for Hermitian positive definite problems such as discretized
diffusion. Each step costs one product with $A$, one application of
$M^{-1}$ and two inner products, with no growth in memory and no
restarts. For nonsymmetric or indefinite matrices, or for a
preconditioner that is not symmetric (ILUT, ILUTP, ARMS, GeMSLR in
general), use [FGMRES](/solvers/fgmres/).

Suitable preconditioners in SchurILU are [FSAI(0)](/methods/fsai0/),
which is symmetric positive definite by construction, and
[ILU(0)](/methods/ilu0/) or [ILU(k)](/methods/iluk/) of a symmetric
matrix. These factorizations do not pivot and drop by pattern only, so
$U = D L^T$ and $LU$ is symmetric; it is positive definite when all
pivots are positive, as for M-matrices such as the Laplacian below.
Threshold dropping as in ILUT treats rows of $L$ and $U$ differently and
breaks the symmetry.

## How it works

For Hermitian positive definite $M$, the operator $M^{-1}A$ is self-adjoint
in the inner product $(x, y)_M = (Mx, y)$. Conjugate gradients in that
inner product give the recurrences below, written with the residual
$r_k = b - Ax_k$ and the preconditioned residual $z_k = M^{-1} r_k$:

$$
\alpha_k = \frac{(r_k, z_k)}{(A p_k, p_k)}, \quad
x_{k+1} = x_k + \alpha_k p_k, \quad
r_{k+1} = r_k - \alpha_k A p_k,
$$

$$
\beta_k = \frac{(r_{k+1}, z_{k+1})}{(r_k, z_k)}, \quad
p_{k+1} = z_{k+1} + \beta_k p_k .
$$

The iterate $x_k$ minimizes $\lVert x_* - x \rVert_A$, where
$x_* = A^{-1}b$, over $x_0 + \mathcal{K}_k(M^{-1}A, z_0)$. With $\kappa$
the condition number of $M^{-1}A$, the error satisfies the classical bound
([Saad 2003](/reference/bibliography/#saad-2003), §6.11.3, eq. 6.128,
applied to the preconditioned system)

$$
\lVert x_* - x_k \rVert_A \le
2 \left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)^{k}
\lVert x_* - x_0 \rVert_A ,
$$

so the iteration count grows like $\sqrt{\kappa}$. You can estimate
$\kappa$ with [`planczos`](/solvers/eigenvalues/#planczos).

```text
r ← b − A x
for k = 1, …, maxiter
    z ← M⁻¹ r;  ρ ← (r, z)
    p ← z at the first step or after a restart, else z + (ρ / ρ_old) p
    q ← A p;  δ ← (p, q)
    if ρ ≤ 0 or δ ≤ 0 or either is not finite: return (x, −k)
    α ← ρ / δ
    x ← x + α p;  r ← r − α q;  ρ_old ← ρ
    if ‖r‖ is small or k = maxiter: r ← b − A x and restart
    if ‖r‖ ≤ max(atol, tol·‖b‖): return (x, 0)
return (x, maxiter)
```

SchurILU's details:

- **Breakdown.** In exact arithmetic $\rho = (r, M^{-1} r)$ and
  $(p, Ap)$ are positive for positive definite $M$ and $A$. If either
  (its real part, for complex data) is not positive, or is not finite,
  `pcg` stops and returns `-k`. The returned `x` is the last iterate
  before iteration `k`.
- **True residual.** When the updated residual meets the tolerance, or at
  the last iteration, `pcg` recomputes $b - Ax$ and tests that instead. If the
  test fails, it continues with fresh search directions from the true
  residual.
- **Precision.** The working type combines the types of `b`, `A`, `M` and
  `x0`, with at least `float32`.

## From the literature

Conjugate gradients were introduced by Hestenes and Stiefel, who
emphasized finite termination:

> The cg-method is an iterative method which terminates in at most n steps
> if no rounding-off errors are encountered.
>
> — [Hestenes and Stiefel (1952)](/reference/bibliography/#hestenes-stiefel-1952), p. 410

They also warned that the residual is not a reliable measure of progress;
the `callback` of `pcg` reports residual norms, which need not decrease
at every iteration:

> …it is possible to construct cases in which the squared residual
> $|r_i|^2$ increases at each step (except for the last) while the length
> of the error vector $|h - x_i|$ decreases monotonically.
>
> — [Hestenes and Stiefel (1952)](/reference/bibliography/#hestenes-stiefel-1952), p. 410

Saad's book explains why a preconditioner need not be split into
triangular factors to keep the method symmetric:

> Therefore, an alternative is to replace the usual Euclidean inner
> product in the Conjugate Gradient algorithm by the M-inner product.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.2.1, p. 277

## Usage

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for name, M in (("none", None), ("ilu0", si.ilu0(A)), ("iluk", si.iluk(A, lfil=1)),
                ("fsai0", si.fsai0(A))):
    history = []
    x, info = si.pcg(A, b, M=M, tol=1e-8, callback=history.append)
    print(f"{name:5s}  info={info}  iterations={len(history)}")
```

<!-- output -->
```text
none   info=0  iterations=78
ilu0   info=0  iterations=28
iluk   info=0  iterations=19
fsai0  info=0  iterations=44
```

FSAI(0) applies only sparse matrix-vector products, which suits parallel
hardware; the ILU factorizations need triangular solves but cut the
iterations further.

### Breakdown and failure

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

b = np.random.default_rng(0).standard_normal(8000)
x, info = si.pcg(fd3d(20, 20, 20, shift=1.0), b, tol=1e-8)
print("indefinite:", info)
x, info = si.pcg(fd3d(20, 20, 20), b, tol=1e-8, maxiter=20)
print("maxiter=20:", info)
```

<!-- output -->
```text
indefinite: -5
maxiter=20: 20
```

The Laplacian shifted by 1.0 has many negative eigenvalues. Here the
fifth search direction gives $(p, Ap) < 0$, so PCG stops at iteration 5.
A negative `info` means: do not use PCG for
this system or this preconditioner. A positive `info` only means that
`maxiter` was too small or the preconditioner too weak.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Hermitian positive definite matrix, `LinearOperator` or callable. |
| `b` | required | Right-hand side, shape `(n,)` or `(n, 1)`; `(n, k)` for [several](/solvers/block/). |
| `x0` | `None` | Initial guess; zero when omitted. Third positional argument. |
| `M` | `None` | Inverse action of a Hermitian positive definite preconditioner (see [operators](/solvers/#operators-and-preconditioners)). |
| `tol` | `1e-6` | Relative tolerance, against the norm of `b`. |
| `maxiter` | `1000` | Maximum number of iterations. |
| `atol` | `None` | Absolute tolerance; `None` means zero. |
| `callback` | `None` | Called with the absolute residual norm after every iteration. |
| `method`, `block_size` | `"auto"`, `None` | For several right-hand sides only; see [there](/solvers/block/#parameters). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |

<References :entries='["hestenes-stiefel-1952", "saad-2003"]' />
