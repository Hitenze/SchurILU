# Preconditioning

The [previous chapter](/primer/) showed that Krylov methods converge
slowly when the spectrum of $A$ is spread out. A *preconditioner* $M$ is a
matrix close to $A$ whose systems $Mz = v$ are cheap to solve. Iterating
with $M^{-1}A$ (or $AM^{-1}$) instead of $A$ replaces a bad spectrum with a
clustered one. This chapter explains the ways to apply $M$, what makes a
good $M$, and what changes when $M$ varies from one step to the next.
(In SchurILU's API, the argument `M` is instead the operator that applies
$M^{-1}$, an approximation of $A^{-1}$; see the
[guide](/guide/#how-the-pieces-fit).)

## Three ways to apply M

Given a nonsingular $M$, three systems have the same solution as $Ax = b$:

$$
\begin{aligned}
\text{left:}\quad & M^{-1}A\,x = M^{-1}b, \\
\text{right:}\quad & AM^{-1}u = b, \qquad x = M^{-1}u, \\
\text{split:}\quad & L^{-1}AU^{-1}u = L^{-1}b, \qquad x = U^{-1}u,
\quad M = LU .
\end{aligned}
$$

The three operators $M^{-1}A$, $AM^{-1}$ and $L^{-1}AU^{-1}$ are similar
matrices, so they share their eigenvalues. What differs is the quantity the
Krylov method minimizes or monitors. Saad makes the point directly:

> When comparing the left, right, and split preconditioning options, a
> first observation to make is that the spectra of the three associated
> operators $M^{-1}A$, $AM^{-1}$, and $L^{-1}AU^{-1}$ are identical.
> Therefore, in principle one should expect convergence to be similar,
> although, as is known, eigenvalues do not always govern convergence.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.3.4, p. 285

- **Left.** GMRES minimizes the preconditioned residual
  $\lVert M^{-1}(b - Ax_m) \rVert_2$. A small value does not guarantee a
  small true residual when $M$ is ill-conditioned.
- **Right.** GMRES minimizes the true residual $\lVert b - Ax_m \rVert_2$
  over $x_0 + M^{-1}\mathcal{K}_m(AM^{-1}, r_0)$. The stopping test then
  measures what you care about. SchurILU's [`fgmres`](/solvers/fgmres/)
  uses right preconditioning.
- **Split.** Used when $A$ and $M$ are symmetric positive definite (SPD;
  Hermitian positive definite for complex matrices) and $M = LL^T$: the
  operator $L^{-1}AL^{-T}$ is SPD again, so CG applies. In practice
  [`pcg`](/solvers/pcg/) never forms $L$; it runs CG on
  $M^{-1}A$ in the inner product $\langle x, y \rangle_M = x^T M y$, in
  which $M^{-1}A$ is self-adjoint
  ([Saad, 2003](/reference/bibliography/#saad-2003), §9.2.1).

Preconditioned CG adds one solve with $M$ per step to the loop of the
previous chapter:

```text
r ← b − A x;  z ← M⁻¹ r;  p ← z
for k = 1, 2, …
    α ← (rᵀ z) / (pᵀ A p)
    x ← x + α p
    r_new ← r − α A p
    if ‖r_new‖ ≤ tol · ‖b‖: stop
    z_new ← M⁻¹ r_new
    β ← (r_newᵀ z_new) / (rᵀ z)
    p ← z_new + β p;  r ← r_new;  z ← z_new
```

PCG requires $M$ to be Hermitian positive definite as well (SPD for real
matrices). For a symmetric $A$, a pattern-based
ILU such as ILU(0) or ILU($k$) keeps a symmetric pattern and gives
$LU = LDL^T$, an incomplete Cholesky factorization, which is SPD when all
pivots in $D$ are positive. ILUT drops entries row by row, so its $LU$ is
not symmetric in general.

## What makes a good preconditioner

Two extremes bound the design space. $M = I$ costs nothing and changes
nothing. $M = A$ solves the problem in one step, but applying $M^{-1}$ is
the original problem. A useful $M$ sits in between and balances four
costs:

1. **Construction.** Building $M$ should be cheap relative to the solve,
   or be amortized over many right-hand sides.
2. **Application.** Each Krylov step applies $M^{-1}$ once. Triangular
   solves with sparse $L$ and $U$ cost about as much as a product with a
   matrix of the same number of nonzeros.
3. **Quality.** $M^{-1}A$ should be close to $I$, or at least have its
   eigenvalues clustered away from zero.
4. **Robustness.** The construction should not break down (zero pivots)
   or produce an unstable $M^{-1}$ (see
   [chapter 3](/primer/incomplete-factorizations/)).

Saad's book puts the priority clearly:

> In general, the reliability of iterative techniques, when dealing with
> various applications, depends much more on the quality of the
> preconditioner than on the particular Krylov subspace accelerators used.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.1, p. 275

## Iteration counts

The following run solves the 3-D Laplacian of order 8000 with no
preconditioner, with diagonal (Jacobi) scaling, with ILU(0) and with ILUT.
Every preconditioner is passed to [`fgmres`](/reference/api/#fgmres) as
`M`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
d = A.diagonal()
preconditioners = {
    "none": None,
    "Jacobi": lambda v: v / d,
    "ILU(0)": si.ilu0(A),
    "ILUT(1e-3, 20)": si.ilut(A, droptol=1e-3, lfil=20),
}
for name, M in preconditioners.items():
    history = []
    x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:15s} info={info}  iterations={len(history):3d}")
```

<!-- output -->
```text
none            info=0  iterations=103
Jacobi          info=0  iterations=103
ILU(0)          info=0  iterations= 27
ILUT(1e-3, 20)  info=0  iterations= 12
```

Jacobi changes nothing here: the diagonal of this matrix is constant, so
$D^{-1}A$ is a multiple of $A$ and Krylov methods are invariant under
scaling. ILU(0) cuts the count by almost a factor of four at the cost of
one extra copy of $A$. ILUT keeps more fill and does better again.

## Clustering the spectrum

To see *why* the counts drop, look at the eigenvalues of $M^{-1}A$. For a
small 2-D problem ($n = 256$) you can form the matrix densely by applying
`M.solve` to each column of $A$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16)
dense = A.toarray()
for name, M in [("none", None), ("ILU(0)", si.ilu0(A)),
                ("ILUT(1e-2)", si.ilut(A, droptol=1e-2)),
                ("ILUT(1e-3)", si.ilut(A, droptol=1e-3))]:
    MA = dense if M is None else np.column_stack([M.solve(c) for c in dense.T])
    lam = np.linalg.eigvals(MA)
    near = np.mean(np.abs(lam - 1) < 0.1)
    print(f"{name:11s} Re(lam) in [{lam.real.min():.3f}, {lam.real.max():.3f}]  "
          f"max|Im|={np.abs(lam.imag).max():.2f}  within 0.1 of 1: {100 * near:3.0f}%")
```

<!-- output -->
```text
none        Re(lam) in [0.068, 7.932]  max|Im|=0.00  within 0.1 of 1:   2%
ILU(0)      Re(lam) in [0.108, 1.199]  max|Im|=0.00  within 0.1 of 1:  55%
ILUT(1e-2)  Re(lam) in [0.467, 1.086]  max|Im|=0.00  within 0.1 of 1:  98%
ILUT(1e-3)  Re(lam) in [0.855, 1.041]  max|Im|=0.00  within 0.1 of 1: 100%
```

As the factorization gets more accurate, the eigenvalues gather around 1.
ILUT's factors are not symmetric, so a few eigenvalues are complex, here
with imaginary parts below $10^{-3}$. GMRES handles them without trouble.

For a large SPD problem you cannot form $M^{-1}A$, but
[`planczos`](/reference/api/#planczos) estimates its extreme eigenvalues
by the Lanczos process in the $M$-inner product. It needs $A$ Hermitian
and $M$ fixed and Hermitian positive definite, so the example uses
ILU(0). The start vector `b` is random. On this symmetric grid a constant
vector is orthogonal to every eigenvector with an even wave number in some
direction, including the one of the largest eigenvalue, so Lanczos started
from it would never see that eigenvalue.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for name, M in [("none", None), ("ILU(0)", si.ilu0(A))]:
    ritz = si.planczos(A, b, M=M, m=80)
    history = []
    si.pcg(A, b, M=M, tol=1e-8, callback=history.append)
    print(f"{name:7s} Ritz range [{ritz.min():.3f}, {ritz.max():.3f}]  "
          f"ratio={ritz.max() / ritz.min():6.1f}  PCG iterations={len(history)}")
c = np.cos(np.pi / 21)
print(f"exact for A    [{6 - 6 * c:.3f}, {6 + 6 * c:.3f}]")
```

<!-- output -->
```text
none    Ritz range [0.067, 11.933]  ratio= 178.1  PCG iterations=78
ILU(0)  Ritz range [0.059, 1.110]  ratio=  18.9  PCG iterations=28
exact for A    [0.067, 11.933]
```

The Ritz values match the exact extremes of $A$. ILU(0) barely moves the
smallest eigenvalue but pulls the largest one from 12 down to about 1.1,
cutting the eigenvalue ratio by a factor of nine and the PCG iteration
count by almost two thirds.

## Flexible preconditioning

So far $M$ has been a fixed matrix. Sometimes the natural preconditioner
is itself an iterative process: a few steps of an inner solver, or a
multilevel method whose coarse solve is approximate. Then $M^{-1}$ is a
different (even nonlinear) map at every step, and standard GMRES breaks:
right-preconditioned GMRES recovers $x_m = x_0 + M^{-1}V_m y_m$ by applying
the same $M^{-1}$ once more at the end, which is only valid if $M$ never
changed.

Flexible GMRES ([Saad, 1993](/reference/bibliography/#saad-1993)) fixes
this by storing the preconditioned vectors $z_j = M_j^{-1}v_j$ and forming
$x_m = x_0 + Z_m y_m$. The Arnoldi relation becomes
$AZ_m = V_{m+1}\bar H_m$, and the residual is still minimized over the
space spanned by $Z_m$.

> Suppose now that the preconditioner could change at every step, i.e.,
> that $z_j$ is given by $z_j = M_j^{-1} v_j$. Then it would be natural to
> compute the approximate solution as $x_m = x_0 + Z_m y_m$ in which
> $Z_m = [z_1, \ldots, z_m]$ …
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.4.1, p. 287

```text
r0 ← b − A x0;  β ← ‖r0‖;  v(1) ← r0 / β
for j = 1, …, m
    z(j) ← M_j⁻¹ v(j)            # may differ at every step
    w ← A z(j)
    orthogonalize w against v(1 … j) → h(1 … j+1, j), v(j+1)
y ← argmin ‖β e1 − H̄ y‖
x ← x0 + Z y                     # Z = [z(1), …, z(m)], stored
```

The price is storing $Z_m$ next to $V_m$: twice the memory of GMRES. In
the example the preconditioner is an inner PCG solve with ILU(0), stopped
at a loose relative tolerance of $10^{-1}$. The number of inner
iterations changes from call to call, so the outer method must be
flexible:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
ilu = si.ilu0(A)
inner_steps = []

def inner_solve(v):
    """Approximate A^{-1} v by a few ILU(0)-preconditioned CG steps."""
    steps = []
    z, _ = si.pcg(A, v, M=ilu, tol=1e-1, callback=steps.append)
    inner_steps.append(len(steps))
    return z

outer = []
x, info = si.fgmres(A, b, M=inner_solve, tol=1e-8, callback=outer.append)
print(f"info={info}  outer iterations={len(outer)}  inner CG steps={inner_steps}")
```

<!-- output -->
```text
info=0  outer iterations=8  inner CG steps=[2, 5, 6, 5, 7, 5, 6, 5]
```

Eight outer iterations reach $10^{-8}$. The total work (41 inner
iterations) is not smaller than plain PCG with ILU(0) here; inner-outer
schemes pay off when the outer iteration is expensive or the inner solver
is very strong.
The same mechanism lets SchurILU's [two-level preconditioners](/methods/partial-ilu/)
use an iterative solver on the Schur complement
([chapter 5](/primer/schur-complements/)).

## The preconditioner as an operator

Krylov methods never need $M$ itself, only the action $v \mapsto M^{-1}v$.
SchurILU's solvers accept any of these as `M`:

| You pass | SchurILU applies |
| --- | --- |
| A factor object (`ILUResult`, `ARMSResult`, `GeMSLR`, …) | its `solve(v)` method |
| A Python callable | `M(v)` |
| A SciPy `LinearOperator` | `M.matvec(v)` |
| A matrix (dense or sparse) | `M @ v`, so pass an approximate inverse |

The last row matters: a matrix passed as `M` is treated as the inverse
action. With the C++ kernels, some combinations of $A$ and `M` keep the
whole solve in C++; see
[keeping the iteration in C++](/guide/backends/#keeping-the-iteration-in-c).
For SciPy's own solvers, convert with `M.to_linear_operator()`.

## Where to go next

- [Incomplete factorizations](/primer/incomplete-factorizations/): how
  ILU builds an $M$ with $LU \approx A$.
- [FGMRES](/solvers/fgmres/) and [conjugate gradients](/solvers/pcg/):
  parameters and stopping tests.
- [Eigenvalue estimates](/solvers/eigenvalues/): `planczos` and `arnoldi`.
- [Choosing a preconditioner](/guide/choosing-a-preconditioner/): a
  practical decision guide.

<References :entries='["saad-2003", "saad-1993"]' />
