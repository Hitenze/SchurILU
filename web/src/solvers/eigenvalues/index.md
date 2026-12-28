# Eigenvalue estimates

Two Krylov eigenvalue tools help you understand a preconditioner.
`planczos` runs the Lanczos method on a preconditioned Hermitian operator
and returns Ritz values, which estimate its extreme eigenvalues and so its
condition number. `arnoldi` runs a restarted Arnoldi method on any linear
operator and returns a partial Schur form for its eigenvalues of largest
modulus; [GeMSLR](/methods/gemslr/) uses it to build its low-rank
corrections.

[API reference: planczos](/reference/api/#planczos) ·
[arnoldi](/reference/api/#arnoldi)

| Property | `planczos` | `arnoldi` |
| --- | --- | --- |
| Operator | Hermitian `A`, fixed Hermitian positive definite `M` | Any square operator, real or complex |
| Computes | Ritz values of the pencil (A, M), ascending | Schur vectors `V` and Schur form `H` for the largest-modulus eigenvalues |
| Method | Lanczos in the M-inner product, full reorthogonalization | Thick-restart (Krylov–Schur) Arnoldi |
| Kernels | Python and C++ iterations; SciPy for the small eigenproblem | Python and C++ iterations; SciPy for the small Schur forms |
| License | MIT | MIT |

## When to use them

Use `planczos` to compare preconditioners for [PCG](/solvers/pcg/)
before solving many systems: PCG's iteration count grows with the square
root of the condition number of $M^{-1}A$, and `planczos` estimates its
extreme eigenvalues after a few dozen steps. It raises an error when it
meets evidence that `M` is not positive definite.

Use `arnoldi` for nonsymmetric operators, for example the error operator
$I - A M^{-1}$ of an ILU preconditioner. Its eigenvalues of largest
modulus show which directions the preconditioner handles worst;
[GeMSLR](/methods/gemslr/) applies the same idea to an error operator of
the Schur complement at each level.

## planczos

Let $A$ be Hermitian and $M$ Hermitian positive definite. The matrix
$M^{-1}A$ is not Hermitian, but it is self-adjoint in the inner product
$(x, y)_M = (Mx, y)$, so the Lanczos method applies with that inner
product. It builds $M$-orthonormal vectors $z_1, \dots, z_m$ with

$$
T_m = Z_m^H A Z_m =
\begin{pmatrix}
\alpha_1 & \beta_1 & & \\
\beta_1 & \alpha_2 & \ddots & \\
 & \ddots & \ddots & \beta_{m-1} \\
 & & \beta_{m-1} & \alpha_m
\end{pmatrix},
\qquad Z_m^H M Z_m = I .
$$

The eigenvalues of $T_m$ (Ritz values) lie in the interval spanned by the
eigenvalues of $M^{-1}A$, and the extreme ones converge first. For
positive definite $A$, $\theta_{\max} / \theta_{\min}$ therefore estimates
the condition number from below.

SchurILU never applies $M$, only $M^{-1}$ (the `M` argument). It keeps
$q_j = M z_j$ and $z_j = M^{-1} q_j$ side by side:

```text
q(1) ← v0;  z(1) ← M⁻¹ q(1);  scale q(1), z(1) by 1 / √(q(1), z(1));  β(0) ← 0
for j = 1, …, m
    w ← A z(j) − β(j−1) q(j−1)
    α(j) ← (z(j), w)
    w ← w − α(j) q(j)
    for i = 1, …, j:  w ← w − (z(i), w) q(i)     # full reorthogonalization
    z ← M⁻¹ w;  β(j) ← √(w, z)
    stop if β(j) is negligible relative to α(j) and β(j−1)
    q(j+1) ← w / β(j);  z(j+1) ← z / β(j)
return the eigenvalues of T, in ascending order
```

The full reorthogonalization keeps all $q_j$ and $z_j$ in memory ($2m$
vectors) but avoids the spurious copies of converged Ritz values that
plain Lanczos produces in floating point. If $(q, M^{-1}q) \le 0$ for some
vector, `planczos` raises `ValueError`: `M` is then not positive definite.
It also raises `ValueError` if a complex `A` or `M` gives a quadratic form
with a clear imaginary part, or if the operator declares
`is_hermitian = False`.
The result has at most `m` values (fewer if an invariant subspace is
found).

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
v0 = np.random.default_rng(0).random(A.shape[0])
for name, M in (("none", None), ("ilu0", si.ilu0(A)), ("fsai0", si.fsai0(A))):
    ritz = si.planczos(A, v0, M=M, m=40)
    history = []
    si.pcg(A, b, M=M, tol=1e-8, callback=history.append)
    print(f"{name:5s}  [{ritz[0]:.4f}, {ritz[-1]:.4f}]  kappa~{ritz[-1] / ritz[0]:6.1f}"
          f"  pcg iterations={len(history)}")
```

<!-- output -->
```text
none   [0.0670, 11.9310]  kappa~ 178.0  pcg iterations=78
ilu0   [0.0586, 1.1098]  kappa~  18.9  pcg iterations=28
fsai0  [0.0272, 1.3694]  kappa~  50.3  pcg iterations=44
```

The estimated condition numbers rank the preconditioners in the same
order as the PCG iteration counts. Without a preconditioner the extreme
eigenvalues of this Laplacian are 0.0670 and 11.9330; after 40 steps the
smallest Ritz value has converged and the largest is close.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `A` | required | Hermitian matrix, `LinearOperator` or callable. |
| `v0` | required | Nonzero start vector. |
| `M` | `None` | Inverse action of a fixed Hermitian positive definite preconditioner. |
| `m` | `50` | Number of Lanczos steps (capped by $n$). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`. |

## arnoldi

Arnoldi's method builds an orthonormal basis $V_j$ of the Krylov
subspace $\mathrm{span}\{v_1, Kv_1, \dots, K^{j-1}v_1\}$ of an operator
$K$ and the upper Hessenberg matrix $H_j = V_j^H K V_j$. The eigenvalues
of $H_j$ approximate those of $K$, the outermost ones first. To keep
memory bounded, SchurILU restarts in Krylov–Schur form: it computes the
Schur form $H_j = Q T Q^H$, sorts it so that the eigenvalues of largest
modulus come first, and keeps only the leading Schur vectors $V_j Q$
(Krylov–Schur restarting).

```text
m ← min(neig + 10, n, maxiter);  v(1) ← v0 / ‖v0‖;  k ← 0
repeat
    for j = k + 1, …, m
        w ← K v(j); orthogonalize w against v(1), …, v(j)
            (repeat while the norm drops by more than a factor √2)
        h(j+1, j) ← ‖w‖;  v(j+1) ← w / ‖w‖
        return if ‖w‖ ≤ orthtol or maxiter products are used
        every 10 steps once j ≥ neig, and at j = m:
            Schur form H = Q T Qᴴ, largest |λ| first
            return if the residual of the first neig Schur vectors ≤ tol
    stop after maxits cycles, or if m = n
    keep k = min((m + neig) / 2, m − 2) Schur vectors: V ← V Q(:, 1:k), H ← T(1:k, 1:k)
return V Q(:, 1:neig_keep),  T(1:neig_keep, 1:neig_keep)
```

`V, H, m, iters = arnoldi(matvec, n, neig=5)` returns:

| Output | Meaning |
| --- | --- |
| `V` | $n \times m$ matrix with orthonormal columns, the Schur vectors. |
| `H` | $m \times m$ Schur form: upper triangular for complex data, quasi-triangular (2 × 2 blocks for complex pairs) for real data, so that $KV \approx VH$. |
| `m` | Number of retained vectors: `neig_keep`, one more when a real 2 × 2 block would be split, or fewer if the run stopped early. |
| `iters` | Number of products with the operator. |

The eigenvalues of `H` are the eigenvalue estimates. **`arnoldi` has no
convergence flag:** when `maxiter` products or `maxits` cycles are used
up, it returns its current Schur form without a warning. Check the
residual $\lVert KV - VH \rVert$ yourself when accuracy matters. (It warns
only when the operator returns NaN or Inf, and returns the basis built
up to that point.)

The first example computes the dominant eigenvalues of the error
operator $I - AM^{-1}$ of an ILUT preconditioner:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
n = A.shape[0]
M = si.ilut(A, droptol=1e-2, lfil=10)

def error(v):
    return v - A @ M.solve(v)

V, H, m, matvecs = si.arnoldi(error, n, neig=5)
print(V.shape, H.shape, m, matvecs)
ritz = np.real_if_close(np.linalg.eigvals(H))
print(" ".join(f"{value:.4f}" for value in ritz))
KV = np.column_stack([error(v) for v in V.T])
print(np.linalg.norm(KV - V @ H) < 1e-10)
```

<!-- output -->
```text
(8000, 5) (5, 5) 5 75
0.8553 0.7434 0.7353 0.7337 0.6460
True
```

Arnoldi converged after 75 products. All five eigenvalues of
$I - AM^{-1}$ are real and positive. The largest is 0.86, so $AM^{-1}$
has an eigenvalue near 0.14, far from 1: a direction that this ILU
handles poorly.

The second example asks for the largest eigenvalues of the Laplacian
itself. They lie close together (the second largest is triple), and a
budget of 200 products is not enough:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
V, H, m, matvecs = si.arnoldi(A, A.shape[0], neig=5, maxiter=200)
residual = np.linalg.norm(A @ V - V @ H)
print(m, matvecs, residual > 1e-12)
```

<!-- output -->
```text
5 200 True
```

`arnoldi` returns no convergence flag. When `matvecs` equals `maxiter`
the run stopped at the budget, and the residual
$\lVert A V - V H \rVert$ shows how far it is from the requested `tol`.
Check both before trusting the estimates: on clustered spectra such as
this one, an unconverged run can return Ritz values that are not yet
close to any eigenvalue.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `matvec` | required | Matrix, `LinearOperator` or callable. |
| `n` | required | Operator size. |
| `neig` | `5` | Number of eigenvalues to converge. |
| `neig_keep` | `neig` | Number of Schur vectors to return (at most `neig`). |
| `tol` | `1e-12` | Residual tolerance for the Schur vectors (absolute). |
| `maxiter` | `600` | Maximum number of products with the operator. |
| `orthtol` | `1e-16` | Breakdown threshold (raised to machine epsilon). |
| `maxits` | `None` | Maximum number of restart cycles; `None` for no limit. |
| `dtype` | `float64` | Basis type. Use a complex type for complex operators. |
| `v0` | `None` | Start vector; a seeded random vector when omitted. |
| `seed` | `0` | Seed for the random start vector. |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`. |

Pass a complex `dtype` for a complex operator: a real basis raises
`TypeError` when the operator returns complex values.

## From the literature

Lanczos ([1950](/reference/bibliography/#lanczos-1950)) and Arnoldi
([1951](/reference/bibliography/#arnoldi-1951)) introduced the two
methods; the Krylov–Schur restart is due to Stewart
([2002](/reference/bibliography/#stewart-2002)). Saad's eigenvalue book
describes Arnoldi's method as

> an orthogonal projection method onto $K_m$ for general non-Hermitian
> matrices.
>
> — [Saad (2011)](/reference/bibliography/#saad-2011), §6.2, p. 128

and explains why plain Lanczos needs reorthogonalization in practice:

> An important and rather surprising property is that the above simple
> algorithm guarantees, at least in exact arithmetic, that the vectors
> $v_i$, $i = 1, 2, \dots$, are orthogonal. In reality, exact
> orthogonality of these vectors is only observed at the beginning of the
> process.
>
> — [Saad (2011)](/reference/bibliography/#saad-2011), §6.3.1, pp. 137–138

`planczos` follows the approach the book gives for a Hermitian pencil
$(A, B)$ with $B$ positive definite, with $B$ the preconditioner $M$:

> An interesting alternative would be to simply employ the standard
> Lanczos algorithm for the matrix $C = B^{-1}A$ replacing the usual
> Euclidean inner product by the B inner product at each time that an
> inner product is invoked.
>
> — [Saad (2011)](/reference/bibliography/#saad-2011), §9.2.6, p. 229

<References :entries='["lanczos-1950", "arnoldi-1951", "stewart-2002", "saad-2011"]' />
