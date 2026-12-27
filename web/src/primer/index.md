# Sparse systems and Krylov methods

This primer teaches the ideas behind SchurILU to a reader who knows LU
factorization, norms and eigenvalues but has not met iterative methods. It
has six short chapters. This first one explains where large sparse systems
come from, why Gaussian elimination struggles with them, and how Krylov
methods such as GMRES and conjugate gradients solve them using only
matrix-vector products. The textbook behind most of the material is
[Saad (2003)](/reference/bibliography/#saad-2003).

| Chapter | Topic |
| --- | --- |
| 1 | Sparse systems and Krylov methods (this page) |
| 2 | [Preconditioning](/primer/preconditioning/) |
| 3 | [Incomplete factorizations](/primer/incomplete-factorizations/) |
| 4 | [Orderings and fill](/primer/orderings/) |
| 5 | [Schur complements](/primer/schur-complements/) |
| 6 | [Multilevel methods](/primer/multilevel-methods/) |

## Where sparse systems come from

Most large linear systems come from discretized partial differential
equations. Take the Poisson equation $-\Delta u = f$ on the unit square
with $u = 0$ on the boundary. Place an $N \times N$ grid of interior points
with spacing $h = 1/(N+1)$ and replace each second derivative by a
centered difference:

$$
-\frac{\partial^2 u}{\partial x^2}(x_i, y_j) \approx
\frac{-u_{i-1,j} + 2u_{i,j} - u_{i+1,j}}{h^2}.
$$

Each equation couples one unknown to its four neighbours: the five-point
stencil. Numbering the unknowns row by row gives a matrix $A$ of order
$n = N^2$ with at most five nonzeros per row. In 3-D the seven-point
stencil gives at most seven. The matrix is the Kronecker sum of 1-D
second-difference matrices $T = \mathrm{tridiag}(-1, 2, -1)$:

$$
A = I \otimes T + T \otimes I .
$$

For a $2 \times 2$ grid ($n = 4$):

$$
A = \begin{bmatrix}
 4 & -1 & -1 &  0 \\
-1 &  4 &  0 & -1 \\
-1 &  0 &  4 & -1 \\
 0 & -1 & -1 &  4
\end{bmatrix}.
$$

[`fd3d(nx, ny, nz)`](/reference/api/#fd3d) builds exactly this matrix
(without the $1/h^2$ factor) on a grid of `nx × ny × nz` points. It is the
test matrix used throughout these pages. The number of unknowns grows
quickly while the number of nonzeros per row stays fixed:

```python
from schurilu.utils import fd3d

for dims in [(100,), (100, 100), (20, 20, 20), (100, 100, 100)]:
    A = fd3d(*dims)
    n = A.shape[0]
    print(f"grid={str(dims):16s} n={n:8d}  nnz={A.nnz:8d}  "
          f"nnz/row={A.nnz / n:.2f}  density={A.nnz / n**2:.1e}")
```

<!-- output -->
```text
grid=(100,)           n=     100  nnz=     298  nnz/row=2.98  density=3.0e-02
grid=(100, 100)       n=   10000  nnz=   49600  nnz/row=4.96  density=5.0e-04
grid=(20, 20, 20)     n=    8000  nnz=   53600  nnz/row=6.70  density=8.4e-04
grid=(100, 100, 100)  n= 1000000  nnz= 6940000  nnz/row=6.94  density=6.9e-06
```

A million unknowns with seven million nonzeros fits in about 100 MB. The
dense matrix would need 8 TB. Saad's definition of sparsity is practical
rather than numerical:

> A sparse matrix is defined, somewhat vaguely, as a matrix which has very
> few nonzero elements. But, in fact, a matrix can be termed sparse
> whenever special techniques can be utilized to take advantage of the
> large number of zero elements and their locations.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), ch. 3, p. 75

## Storing a sparse matrix

SchurILU works with matrices in compressed sparse row (CSR) format, the
SciPy `csr_matrix`. CSR stores three arrays:

- `data`: the nonzero values, row by row;
- `indices`: the column index of each value;
- `indptr`: where each row starts in the other two arrays. Row $i$ occupies
  positions `indptr[i]` to `indptr[i+1] - 1`, so `indptr` has $n + 1$
  entries.

```python
from schurilu.utils import fd3d

A = fd3d(2, 2)
print(A.toarray())
print("indptr: ", A.indptr)
print("indices:", A.indices)
print("data:   ", A.data)
```

<!-- output -->
```text
[[ 4. -1. -1.  0.]
 [-1.  4.  0. -1.]
 [-1.  0.  4. -1.]
 [ 0. -1. -1.  4.]]
indptr:  [ 0  3  6  9 12]
indices: [0 1 2 0 1 3 0 2 3 1 2 3]
data:    [ 4. -1. -1. -1.  4. -1. -1.  4. -1. -1. -1.  4.]
```

A matrix-vector product $y = Ax$ visits each stored entry once:
$y_i = \sum_{k} \texttt{data}[k]\, x_{\texttt{indices}[k]}$ over the
positions $k$ of row $i$. Its cost is proportional to the number of
nonzeros, not to $n^2$. Iterative methods are built on this operation.

## Why direct methods fill in

Gaussian elimination subtracts multiples of a pivot row from the rows
below it. If row $k$ has a nonzero in column $j$ and row $i$ has a nonzero
in column $k$, then entry $(i, j)$ becomes nonzero even when $a_{ij} = 0$.
These new entries are called *fill-in*. In the $4 \times 4$ example,
eliminating unknown 1 couples unknowns 2 and 3, which were not neighbours,
so $u_{23}$ and $l_{32}$ are fill.

For the five-point matrix in the natural ordering, every row of $L$ and
$U$ fills in to the full band of width $N$ around the diagonal. Here
[`ilut`](/reference/api/#ilut) with no dropping (`droptol=0`) and no fill
limit (`lfil=n`) computes the exact LU factors, and
[`factor_nnz`](/reference/api/#factor_nnz) counts their entries:

```python
import schurilu as si
from schurilu.utils import fd3d

for N in [10, 20, 40, 80]:
    A = fd3d(N, N)
    n = A.shape[0]
    lu = si.ilut(A, droptol=0, lfil=n)  # complete LU, natural order
    print(f"N={N:3d}  n={n:5d}  nnz(A)={A.nnz:6d}  "
          f"nnz(L+U)={si.factor_nnz(lu):8d}  fill={si.factor_nnz(lu) / A.nnz:5.1f}")
```

<!-- output -->
```text
N= 10  n=  100  nnz(A)=   460  nnz(L+U)=    1918  fill=  4.2
N= 20  n=  400  nnz(A)=  1920  nnz(L+U)=   15638  fill=  8.1
N= 40  n= 1600  nnz(A)=  7840  nnz(L+U)=  126478  fill= 16.1
N= 80  n= 6400  nnz(A)= 31680  nnz(L+U)= 1017758  fill= 32.1
```

The fill ratio doubles each time $N$ doubles: the factors hold about
$2N^3 = 2n^{3/2}$ entries while $A$ holds about $5n$. In 3-D the growth is
worse. A good ordering reduces fill a lot (chapter 4), but for large 3-D
problems the factors still dominate memory. Hestenes and Stiefel already
listed this as a weakness of elimination when they introduced conjugate
gradients:

> Special properties of the given linear system—such as having many
> vanishing coefficients—should be preserved. (For example, in the Gauss
> elimination special properties of this type may be destroyed.)
>
> — [Hestenes and Stiefel (1952)](/reference/bibliography/#hestenes-stiefel-1952), p. 409

## Krylov subspaces

An iterative method only needs to multiply by $A$. Starting from a guess
$x_0$ with residual $r_0 = b - Ax_0$, the vectors you can build with $m$
products span the *Krylov subspace*

$$
\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, Ar_0, A^2 r_0, \ldots, A^{m-1} r_0\}.
$$

A Krylov method picks $x_m \in x_0 + \mathcal{K}_m$. Every such vector has
the form $x_m = x_0 + q(A)\, r_0$ for a polynomial $q$ of degree at most
$m-1$, so the residual is

$$
r_m = b - Ax_m = p(A)\, r_0, \qquad p(t) = 1 - t\,q(t), \quad p(0) = 1 .
$$

Methods differ in which $x_m$ they pick. GMRES and CG are the two
methods in SchurILU; both choose the best $x_m$ in some norm.

## The Arnoldi relation

The raw vectors $A^j r_0$ quickly become nearly parallel, so methods use an
orthonormal basis instead. Arnoldi's procedure
([Arnoldi, 1951](/reference/bibliography/#arnoldi-1951)) builds it by
Gram–Schmidt, one vector per product:

```text
v(1) ← r0 / ‖r0‖
for j = 1, …, m
    w ← A v(j)
    for i = 1, …, j
        h(i, j) ← v(i)ᵀ w
        w ← w − h(i, j) v(i)
    h(j+1, j) ← ‖w‖
    v(j+1) ← w / h(j+1, j)
```

Collect $V_m = [v_1, \ldots, v_m]$ and the $(m+1) \times m$ upper
Hessenberg matrix $\bar H_m$ of the coefficients $h_{ij}$. The loop says
exactly that

$$
A V_m = V_{m+1} \bar H_m .
$$

This *Arnoldi relation* turns questions about the $n \times n$ matrix $A$
on $\mathcal{K}_m$ into questions about the small matrix $\bar H_m$. When
$A$ is symmetric, $\bar H_m$ is tridiagonal and the inner loop shortens to
a three-term recurrence: the Lanczos process. SchurILU's
[`arnoldi`](/reference/api/#arnoldi) and [`planczos`](/reference/api/#planczos)
are built on these two processes.

## GMRES: minimal residual

GMRES ([Saad and Schultz, 1986](/reference/bibliography/#saad-schultz-1986))
picks the $x_m$ with the smallest residual norm. Write
$x = x_0 + V_m y$ and $\beta = \lVert r_0 \rVert_2$. Since $v_1 = r_0/\beta$
and $V_{m+1}$ has orthonormal columns, the Arnoldi relation gives

$$
\lVert b - A x \rVert_2 = \lVert \beta e_1 - \bar H_m y \rVert_2 ,
$$

a least-squares problem of size $(m+1) \times m$. GMRES solves it with
Givens rotations, which also give the residual norm at every step for
free. The cost per step grows with $m$ because each new vector is
orthogonalized against all previous ones, so practical GMRES restarts
after `restart` steps from the current iterate. Restarting discards
information and can slow convergence a lot, as the demo below shows.

```text
r0 ← b − A x0;  β ← ‖r0‖;  v(1) ← r0 / β
for j = 1, …, m
    one Arnoldi step: w ← A v(j), orthogonalize, get column j of H̄
    update the QR factorization of H̄ by a Givens rotation
    if the residual estimate ≤ tol · ‖b‖: m ← j; stop
y ← argmin ‖β e1 − H̄ y‖
x ← x0 + V y          # restart from x if not converged
```

SchurILU's solver is flexible GMRES, [`fgmres`](/solvers/fgmres/), which
allows the preconditioner to change between steps (chapter 2). Without a
preconditioner it is ordinary GMRES.

## CG: minimal A-norm error

When $A$ is Hermitian positive definite (symmetric positive definite, or
SPD, for real matrices), $\lVert x \rVert_A = (x^H A x)^{1/2}$ is a norm.
The conjugate gradient
method ([Hestenes and Stiefel, 1952](/reference/bibliography/#hestenes-stiefel-1952))
picks the $x_m \in x_0 + \mathcal{K}_m$ that minimizes the error
$\lVert x_* - x_m \rVert_A$, where $x_* = A^{-1}b$. It needs no stored
basis: the symmetric Lanczos recurrence collapses to short updates of
three vectors.

```text
r ← b − A x;  p ← r
for k = 1, 2, …
    α ← (rᵀ r) / (pᵀ A p)
    x ← x + α p
    r_new ← r − α A p
    if ‖r_new‖ ≤ tol · ‖b‖: stop
    β ← (r_newᵀ r_new) / (rᵀ r)
    p ← r_new + β p;  r ← r_new
```

Saad summarizes the method in one sentence:

> Described in one sentence, the method is a realization of an orthogonal
> projection technique onto the Krylov subspace $\mathcal{K}_m(r_0, A)$
> where $r_0$ is the initial residual.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §6.7, p. 196

SchurILU's version is [`pcg`](/solvers/pcg/).

## Convergence depends on the spectrum

The residual polynomial view explains convergence. For CG, the optimality
property and the eigen-decomposition of $A$ give
([Saad, 2003](/reference/bibliography/#saad-2003), §6.11.3, Theorem 6.29)

$$
\lVert x_* - x_m \rVert_A \le 2 \left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)^m
\lVert x_* - x_0 \rVert_A ,
\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}} .
$$

The number of iterations needed for a fixed reduction grows like
$\sqrt{\kappa}$. For the 2-D Laplacian $\kappa \approx 4(N+1)^2/\pi^2$,
so halving the grid spacing doubles the CG iteration count. The eigenvalues
are known in closed form, $\lambda = 4 - 2\cos(j\pi/(N+1)) - 2\cos(k\pi/(N+1))$,
so the demo computes $\kappa$ exactly:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

for N in [16, 32, 64, 128]:
    A = fd3d(N, N)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    c = np.cos(np.pi / (N + 1))
    kappa = (1 + c) / (1 - c)  # lambda_max / lambda_min of the 2-D Laplacian
    cg, gm = [], []
    si.pcg(A, b, tol=1e-8, callback=cg.append)
    si.fgmres(A, b, tol=1e-8, restart=50, maxiter=5000, callback=gm.append)
    print(f"N={N:3d}  n={N * N:5d}  kappa={kappa:7.0f}  "
          f"sqrt(kappa)={np.sqrt(kappa):5.1f}  CG={len(cg):4d}  GMRES(50)={len(gm):4d}")
```

<!-- output -->
```text
N= 16  n=  256  kappa=    116  sqrt(kappa)= 10.8  CG=  52  GMRES(50)=  52
N= 32  n= 1024  kappa=    441  sqrt(kappa)= 21.0  CG= 102  GMRES(50)= 158
N= 64  n= 4096  kappa=   1712  sqrt(kappa)= 41.4  CG= 199  GMRES(50)= 321
N=128  n=16384  kappa=   6744  sqrt(kappa)= 82.1  CG= 384  GMRES(50)=1068
```

The callback runs once per iteration, so the list lengths are iteration
counts. CG tracks $\sqrt{\kappa}$. GMRES(50) stays close to CG while it
needs at most about 50 iterations. When it must restart several times, it
loses the information that made it fast and falls far behind.

The bound uses only the extreme eigenvalues. The real picture is richer:
CG and GMRES converge fast when the eigenvalues are *clustered*, because a
low-degree polynomial with $p(0) = 1$ can be small on a few tight clusters
even if they are spread out. For nonsymmetric matrices the eigenvalues
alone do not tell the whole story, but clustering away from the origin
still helps. A large $\kappa$ and slow convergence are the norm for PDE
matrices. The cure is to change the spectrum: that is preconditioning, the
subject of the next chapter.

## Where to go next

- [Preconditioning](/primer/preconditioning/): how to transform the system
  so Krylov methods converge in a few iterations.
- [FGMRES](/solvers/fgmres/) and [conjugate gradients](/solvers/pcg/): the
  solvers, their stopping test and their parameters.
- [Eigenvalue estimates](/solvers/eigenvalues/): Lanczos and Arnoldi in
  SchurILU.
- [Getting started](/guide/getting-started/): installation and a first
  solve.

<References :entries='["saad-2003", "hestenes-stiefel-1952", "arnoldi-1951", "saad-schultz-1986"]' />
