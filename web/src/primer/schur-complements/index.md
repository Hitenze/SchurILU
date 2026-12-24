# Schur complements

Split the unknowns into two groups and eliminate the first group exactly
or approximately: what remains is a smaller system for the second group,
governed by the *Schur complement*. This idea connects block Gaussian
elimination, domain decomposition and the two-level preconditioners in
SchurILU, and it is the starting point of the multilevel methods in
[chapter 6](/primer/multilevel-methods/).

## Block elimination

Order the unknowns as $(u, v)$, with $u$ of size $n_B$, and partition the
system conformally:

$$
\begin{bmatrix} B & F \\ E & C \end{bmatrix}
\begin{bmatrix} u \\ v \end{bmatrix} =
\begin{bmatrix} f \\ g \end{bmatrix}.
$$

If $B$ is nonsingular, the first block row gives $u = B^{-1}(f - Fv)$.
Substituting into the second row leaves a system for $v$ alone:

$$
S v = g - E B^{-1} f, \qquad S = C - E B^{-1} F .
$$

$S$ is the Schur complement of $B$ in $A$. (SchurILU and these pages put
$E$ below and $F$ above the diagonal; chapter 14 of
[Saad (2003)](/reference/bibliography/#saad-2003) uses the opposite
labels and writes $S = C - FB^{-1}E$.) In matrix form, elimination is the
block LU factorization

$$
\begin{bmatrix} B & F \\ E & C \end{bmatrix} =
\begin{bmatrix} I & 0 \\ E B^{-1} & I \end{bmatrix}
\begin{bmatrix} B & F \\ 0 & S \end{bmatrix}.
$$

> The Schur complement can therefore be regarded as the (2,2) block in the
> U part of the block-LU factorization of A.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §14.2.2, p. 475

Two consequences follow from this factorization. If $A$ is nonsingular, so
is $S$; and $S^{-1}$ is the $(2,2)$ block of $A^{-1}$. If $A$ is SPD, so
is $S$.

## The four-step solve

Saad lists the direct method based on this elimination as four steps:

> 1. Obtain the right-hand side of the reduced system (14.4).
> 2. Form the Schur complement matrix (14.5).
> 3. Solve the reduced system (14.4).
> 4. Back-substitute using (14.3) to obtain the other unknowns.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §14.2.1, p. 474

Here (14.4) is the system $Sv = g - EB^{-1}f$ and (14.3) is
$u = B^{-1}(f - Fv)$. Forming $S$ happens once, in the setup. Each solve
then costs two solves with $B$ and one with $S$. If $B = L_B U_B$ and you
store the transformed couplings $E' = E U_B^{-1}$ and $F' = L_B^{-1} F$,
the factorization reads

$$
A = \begin{bmatrix} L_B & 0 \\ E' & I \end{bmatrix}
\begin{bmatrix} U_B & F' \\ 0 & S \end{bmatrix},
\qquad S = C - E' F',
$$

and one solve needs only one pass through each triangular factor:

```text
z ← L_B⁻¹ f                 # forward solve, interior
r ← g − E′ z                # reduced right-hand side
v ← S⁻¹ r                   # interface solve
u ← U_B⁻¹ (z − F′ v)        # backward solve, interior
```

This is the solve SchurILU's two-level preconditioner performs.

## A worked example

Take the five-point Laplacian of [chapter 1](/primer/) on a
$3 \times 3$ grid and let the middle column of grid points be the second
group. The left and right columns are
not coupled to each other, so $B$ is block diagonal with two copies of
$T = \mathrm{tridiag}(-1, 4, -1)$, and each block of $E$ and $F$ is
$-I$. Hence

$$
S = T - 2\,T^{-1}
= \frac{1}{28}\begin{bmatrix} 97 & -32 & -1 \\ -32 & 96 & -32 \\ -1 & -32 & 97 \end{bmatrix}.
$$

$C = T$ has a zero in position $(1, 3)$, but $S$ does not: eliminating
the interior couples every pair of interface points that the interior
connects. Schur complements are denser than the blocks they come from,
though their entries decay with distance (here $-1/28$).

A *partial* factorization with `nB` eliminates only the first `nB` rows and
columns and leaves the Schur complement in `M.S`. With no dropping it is
exact. Combined with an exact interface solve by
[`with_schur_solver`](/methods/partial-ilu/), it reproduces $A^{-1}$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(3, 3)  # unknown i + 3j sits at grid point (i, j)
p = [0, 3, 6, 2, 5, 8, 1, 4, 7]  # left column, right column, then middle column
K = si.permute(A, p).toarray()
nB = 6
B, F, E, C = K[:nB, :nB], K[:nB, nB:], K[nB:, :nB], K[nB:, nB:]
S = C - E @ np.linalg.solve(B, F)
print("28 * S =\n", np.round(28 * S, 10))

M = si.ilut(si.permute(A, p), nB=nB, droptol=0, lfil=9)  # exact partial LU
print("M.S equals S:", np.allclose(M.S.toarray(), S))
T = M.with_schur_solver(np.linalg.inv(S), p=p)  # exact interface solve
b = np.arange(1.0, 10.0)
x = np.linalg.solve(A.toarray(), b)
print("T.solve(b) equals A^-1 b:", np.allclose(T.solve(b), x))
```

<!-- output -->
```text
28 * S =
 [[ 97. -32.  -1.]
 [-32.  96. -32.]
 [ -1. -32.  97.]]
M.S equals S: True
T.solve(b) equals A^-1 b: True
```

`p` is a new-to-old permutation (see [chapter 4](/primer/orderings/)).
`with_schur_solver(..., p=p)` returns a [`TwoLevel`](/reference/api/#twolevel)
operator that permutes, solves and permutes back, so it acts on the
original system.

## The domain decomposition view

Partition the domain of a PDE into subdomains separated by an interface.
Unknowns inside different subdomains are not neighbours, so after
numbering all interior unknowns first, $B$ is block diagonal, one block
per subdomain:

$$
B = \begin{bmatrix} B_1 & & \\ & \ddots & \\ & & B_s \end{bmatrix},
\qquad
S = C - \sum_{i=1}^{s} E_i B_i^{-1} F_i .
$$

Solves with $B$ split into $s$ independent subdomain solves, which can run
in parallel. Only the interface system couples the subdomains. It is much
smaller than $A$ but denser, and it is where the difficulty of the global
problem concentrates. A nested dissection ordering
([chapter 4](/primer/orderings/)) produces exactly this structure, with
the top-level separator as the interface.

## Approximate Schur complements

Forming $S$ exactly costs as much as a sparse direct solver. An incomplete
factorization gives an approximation almost for free. In the IKJ loop of
[chapter 3](/primer/incomplete-factorizations/), restrict the pivots to
the first $n_B$ rows: rows $i > n_B$ are still updated by the pivot rows
$k \le n_B$, but the trailing block is never eliminated. What it holds at
the end is an approximation $\tilde S \approx C - E B^{-1} F$, and the
other blocks hold $L_B$, $U_B$, $E'$ and $F'$:

> In this approach, the ILU factorization of $A_i$ skips the elimination
> steps within the (2, 2) block corresponding to the Schur complement.
>
> — [Xu, Li and Osei-Kuffuor (2025)](/reference/bibliography/#xu-li-osei-kuffuor-2025), arXiv v1, p. 7

SchurILU's `ilu0`, `iluk` and `ilut` accept `nB`. For `ilut`, `droptol`
and `lfil` may be triples for the blocks $(B, E/F, S)$, so you can keep
the interior factors accurate and $\tilde S$ sparse. The result exposes
`M.E`, `M.F` (the transformed couplings $E'$ and $F'$) and `M.S`. Its own
`solve` applies only the interior triangular solves; see
[partial ILU](/methods/partial-ilu/) for the details.

## Two-level preconditioning

Replace each exact operation in the four-step solve by an approximate one:
$L_B U_B \approx B$ from the partial ILU and any approximate solver for
$\tilde S$. The result is a two-level preconditioner
$M^{-1} \approx A^{-1}$. The interface solver is a separate choice from
the interior factorization, and you may want to change it because:

- the interface system is small, so a more accurate (even direct) solve
  is affordable;
- the interface is where the global coupling lives, so a weak solve there
  costs many outer iterations;
- it can be solved by a different method altogether: an inner Krylov
  solve, a recursion on $\tilde S$ ([ARMS](/methods/arms/)), or a low-rank
  correction ([GeMSLR](/methods/gemslr/)).

`M.with_schur_solver(solver, p=p)` shares the interior elimination and
swaps only the interface solver. The solver may be a factor object, a
callable, an inverse matrix or a `LinearOperator`. The demo cuts a
$63 \times 63$ grid into eight vertical strips separated by grid columns,
factors it once, and tries four interface solvers:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

N = 63
A = fd3d(N, N)
n = A.shape[0]
column = np.arange(n) % N
interface = column % 8 == 7  # every eighth grid column separates two strips
p = np.concatenate([np.flatnonzero(~interface), np.flatnonzero(interface)])
nB = int(np.sum(~interface))
M = si.ilut(si.permute(A, p), nB=nB, droptol=(1e-4, 1e-4, 1e-3), lfil=60)
print(f"interior={nB}  interface={n - nB}  nnz(S)={M.S.nnz}")

S, S_ilu = M.S, si.ilu0(M.S)

def inner_gmres(r):
    y, _ = si.fgmres(S, r, M=S_ilu, tol=1e-6)
    return y

solvers = {
    "identity": lambda r: r,
    "ILU(0) of S": S_ilu,
    "exact LU of S": si.superlu(S, droptol=0),
    "GMRES on S": inner_gmres,
}
b = np.random.default_rng(0).standard_normal(n)
for name, solver in solvers.items():
    T = M.with_schur_solver(solver, p=p)  # acts in the original ordering
    history = []
    x, info = si.fgmres(A, b, M=T, tol=1e-8, callback=history.append)
    has_count = hasattr(solver, "solve")
    fill = f"{si.factor_nnz(T) / A.nnz:5.2f}" if has_count else "  -  "
    print(f"{name:14s} fill={fill}  info={info}  iterations={len(history)}")
```

<!-- output -->
```text
interior=3528  interface=441  nnz(S)=11105
identity       fill=  -    info=0  iterations=120
ILU(0) of S    fill= 8.51  info=0  iterations=16
exact LU of S  fill=10.10  info=0  iterations=14
GMRES on S     fill=  -    info=0  iterations=14
```

Skipping the interface solve (`identity`) leaves the subdomains almost
decoupled and costs 120 iterations. ILU(0) of $\tilde S$ brings that to 16.
An exact solve of $\tilde S$ by sparse LU, or an accurate one by an inner
GMRES, gives 14;
the rest of the error comes from dropping in $L_B$, $U_B$ and $\tilde S$,
not from the interface solver. Because the inner GMRES is a different
operator at every call, the outer solver must be flexible
([chapter 2](/primer/preconditioning/#flexible-preconditioning)), which
FGMRES is. The fill of a callable cannot be measured, hence the dashes.

Choosing the interior block by geometry needs a mesh. For a general matrix,
[ddPQ](/orderings/ddpq/) picks a leading block $B$ with a dominant
diagonal, so its ILU tends to avoid small pivots, and leaves the rest for
$S$. Applying the same idea again to $\tilde S$ gives the multilevel
methods of the next chapter.

## Where to go next

- [Multilevel methods](/primer/multilevel-methods/): recursion on the
  Schur complement and low-rank corrections.
- [Partial ILU and two-level solves](/methods/partial-ilu/): parameters,
  attributes and the exact solve formulas.
- [ddPQ](/orderings/ddpq/) and [graph partitioning](/orderings/partitioning/):
  algebraic ways to choose the blocks.

<References :entries='["saad-2003", "xu-li-osei-kuffuor-2025"]' />
