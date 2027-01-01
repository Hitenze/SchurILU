# Multilevel methods

[Chapter 5](/primer/schur-complements/) eliminated one block of unknowns
and left a smaller Schur complement system to solve. A multilevel method
does the same thing again on the Schur complement, and again, until the
remaining system is small enough to factor directly. This chapter covers
the two multilevel preconditioners in SchurILU: ARMS, a recursive ILU that
chooses its blocks for diagonal dominance, and GeMSLR, which corrects an
approximate inverse of the Schur complement with a low-rank term. It ends
with the link to algebraic multigrid.

## Recursion on the Schur complement

Start with $A_0 = A$. At level $l$, permute $A_l$ into a $2 \times 2$
block form, factor the leading block incompletely, and form an
approximate Schur complement with dropping:

$$
P_l A_l Q_l^T = \begin{bmatrix} B_l & F_l \\ E_l & C_l \end{bmatrix}
\approx
\begin{bmatrix} L_l & 0 \\ E_l U_l^{-1} & I \end{bmatrix}
\begin{bmatrix} I & 0 \\ 0 & A_{l+1} \end{bmatrix}
\begin{bmatrix} U_l & L_l^{-1} F_l \\ 0 & I \end{bmatrix},
\qquad
A_{l+1} \approx C_l - (E_l U_l^{-1})(L_l^{-1} F_l).
$$

This is the partial ILU of chapter 5 applied recursively. The last
$A_{l}$ is factored by an ordinary ILU. Applying the preconditioner runs
the four-step solve of chapter 5 at every level, with the interface solve
replaced by a recursive call:

```text
solve(l, r):                         # r: right-hand side at level l
    if l is the last level: return (L U)⁻¹ r
    split r into (f, g) as B_l and C_l
    z ← L_l⁻¹ f
    y ← solve(l + 1, g − E_l U_l⁻¹ z)  # coarser level
    u ← U_l⁻¹ (z − L_l⁻¹ F_l y)
    return (u, y)
```

Each level must decide which unknowns go into $B_l$. Two requirements
compete: $B_l$ should be large, so the next level is small, and it should
be easy to factor stably, so the ILU of $B_l$ is accurate.

## Choosing the block: independent sets and ddPQ

The classic answer is an *independent set*: unknowns with no couplings
between them. Then $B_l$ is diagonal and its "factorization" is exact. This
is multi-elimination ILU (ILUM,
[Saad, 2003](/reference/bibliography/#saad-2003), §12.5). ARMS
([Saad and Suchomel, 2002](/reference/bibliography/#saad-suchomel-2002))
relaxes it to groups:

> A group-independent set is a collection of subsets of unknowns such that
> there is no coupling between unknowns of any two different groups.
> Unknowns within the same group may be coupled.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 462

$B_l$ is then block diagonal, one small block per group, and the groups
can be factored in parallel.

Independent sets look only at the graph. The *ddPQ* ordering
([Saad, 2005](/reference/bibliography/#saad-2005)) looks at the values
instead. For each row it measures how much the largest entry dominates the
row:

$$
w_i = \frac{\max_j |a_{ij}|}{\sum_j |a_{ij}|} .
$$

Rows with $w_i$ above a fraction `tol` of the largest $w_i$ become
candidates. ddPQ visits them in decreasing order of $w_i$ divided by the
row length and greedily moves each row's largest entry onto the diagonal
of $B_l$, through a row permutation $P_l$ and a column permutation $Q_l$,
as long as that entry still dominates the row's entries in the columns
already chosen. Rows that
fail go to $C_l$, to be dealt with on a coarser level. The resulting $B_l$
has a dominant diagonal, so its ILU tends to avoid small pivots: the
remedy for the failures of [chapter 3](/primer/incomplete-factorizations/#stability).
Both of SchurILU's ARMS variants choose $B_l$ by
[ddPQ](/orderings/ddpq/), not by the group-independent sets of the
original ARMS paper.

## ARMS: a multilevel ILU

[`arms`](/reference/api/#arms) builds the hierarchy above. The default
ITSOL variant rescales rows and columns, reorders by ddPQ, runs a partial
ILUT with separate thresholds for the blocks, and stops after `nlev`
levels or when the reduced system is small. The last level is factored by
ILUTP. The `levels` list of the result records the sizes:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(30, 24, 18)
M = si.arms(A)  # ITSOL variant: ddPQ ordering on every level
for level, lv in enumerate(M.levels):
    print(f"level {level}: order {lv.n:5d}  eliminated (B) {lv.nB:5d}  "
          f"passed on (S) {lv.n - lv.nB:4d}")
print(f"last level: order {M.last.n}, solved by {M.last_solver}")

b = np.random.default_rng(0).standard_normal(A.shape[0])
for name, P in [("ILUT", si.ilut(A, droptol=1e-2, lfil=10)), ("ARMS", M)]:
    history = []
    si.fgmres(A, b, M=P, tol=1e-8, callback=history.append)
    print(f"{name}: fill={si.factor_nnz(P) / A.nnz:.2f}  iterations={len(history)}")
```

<!-- output -->
```text
level 0: order 12960  eliminated (B) 12050  passed on (S)  910
level 1: order   910  eliminated (B)   430  passed on (S)  480
level 2: order   480  eliminated (B)   321  passed on (S)  159
level 3: order   159  eliminated (B)   148  passed on (S)   11
last level: order 11, solved by ilutp
ILUT: fill=2.90  iterations=19
ARMS: fill=5.89  iterations=13
```

On this diagonally dominant 3-D Laplacian, 93% of the unknowns go into
$B_0$ at the first level, and four levels reduce 12960 unknowns to 11. The
[ARMS page](/methods/arms/) lists both variants and their parameters.

## Low-rank corrections: the GeMSLR idea

ARMS approximates $S$ by a sparse matrix. GeMSLR
([Xu et al., 2022](/reference/bibliography/#xu-et-al-2022)) approximates
$S^{-1}$ instead, starting from an exact identity. Write

$$
S = C - E B^{-1} F = (I - G)\,C, \qquad G = E B^{-1} F C^{-1},
$$

and take a Schur decomposition $G = W R W^H$ ($W$ unitary, $R$ upper
triangular with the eigenvalues $\gamma_i$ of $G$ on its diagonal). Then

$$
S^{-1} = C^{-1}(I - G)^{-1} = C^{-1} + C^{-1} W \left[ (I - R)^{-1} - I \right] W^H .
$$

The matrix $W[(I - R)^{-1} - I]W^H = C(S^{-1} - C^{-1})$ inside the
correction term has the eigenvalues $\gamma_i / (1 - \gamma_i)$. Only
the $\gamma_i$ near 1 give large values, and usually there are few of
them:

> Therefore, as long as the eigenvalues of the latter matrix are not
> located close to one, the matrix $C(S^{-1} - C^{-1}) = W[(I - R)^{-1} - I]W^H$
> can be approximated by a low-rank matrix, i.e., $S^{-1}$ is
> approximately equal to $C^{-1}$ plus some low-rank correction.
>
> — [Xu et al. (2022)](/reference/bibliography/#xu-et-al-2022), arXiv v1, p. 4

Keeping the $k$ leading Schur vectors $W_k$ and the leading block $R_k$
gives the preconditioner for the interface:

$$
M_S^{-1} = C^{-1} + C^{-1} W_k \left[ (I - R_k)^{-1} - I \right] W_k^H \approx S^{-1}.
$$

The demo computes the eigenvalues of $G$ exactly on a small 2-D problem
split by a spectral partition, and shows how fast the correction
eigenvalues decay:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(40, 30)
p, lev_ptr, nlev = si.multilevel_partition(A, nlev=2, k=4)  # one split
nB = lev_ptr[1]
K = si.permute(A, p).toarray()
B, F, E, C = K[:nB, :nB], K[:nB, nB:], K[nB:, :nB], K[nB:, nB:]
S = C - E @ np.linalg.solve(B, F)
G = np.eye(len(C)) - S @ np.linalg.inv(C)  # G = E B^-1 F C^-1
gamma = np.linalg.eigvals(G)
w = np.sort(np.abs(gamma / (1 - gamma)))[::-1]
print(f"n={A.shape[0]}  interior={nB}  interface={len(C)}")
print("largest |gamma/(1-gamma)|:", np.round(w[:8], 2))
for k in [5, 10, 20]:
    print(f"rank {k:2d}: largest omitted value {w[k]:.3f}")
```

<!-- output -->
```text
n=1200  interior=1064  interface=136
largest |gamma/(1-gamma)|: [13.61  5.11  3.69  3.62  2.41  2.11  1.59  1.4 ]
rank  5: largest omitted value 2.106
rank 10: largest omitted value 0.861
rank 20: largest omitted value 0.362
```

A rank-20 correction captures every eigenvalue above 0.36 out of an
interface of 136 unknowns. In GeMSLR itself:

- The domain is split into `k` parts by a vertex separator, recursively
  over `nlev` levels ([graph partitioning](/orderings/partitioning/)).
  $B$ is block diagonal (one block per part) and is factored by ILUT or
  ILU(k); $C^{-1}$ is applied by the next level, so the method recurses on
  the interface like ARMS.
- $G$ is never formed. Arnoldi's method
  ([chapter 1](/primer/#the-arnoldi-relation)) applied to
  $x \mapsto x - S\tilde C^{-1}x$, with the incomplete factors and the
  coarser levels in place of exact solves, gives the leading Schur
  vectors.
- `rank_k` sets $k$. SchurILU adds an option the formula above does not
  have: with `theta` $\ne 0$ the omitted directions are scaled by
  $1/(1 - \theta)$ instead of 1. The default `theta=0` gives the formula
  above.

## Comparing on an indefinite problem

Multilevel methods earn their cost on problems where plain ILU struggles.
The 2-D Laplacian minus $0.1I$ is indefinite, the kind of matrix that made
ILUT unstable in [chapter 3](/primer/incomplete-factorizations/#stability):

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(64, 48, shift=0.1)  # indefinite 2-D problem
b = np.random.default_rng(0).standard_normal(A.shape[0])
preconditioners = {
    "ILUT(1e-2)": si.ilut(A, droptol=1e-2, lfil=10),
    "ILUT(1e-3)": si.ilut(A, droptol=1e-3, lfil=20),
    "ARMS": si.arms(A),
}
for rank in [0, 10, 30]:
    preconditioners[f"GeMSLR rank {rank}"] = si.GeMSLR(
        A, nlev=3, k=4, partition="spectral", rank_k=rank)
for name, M in preconditioners.items():
    history = []
    _, info = si.fgmres(A, b, M=M, tol=1e-8, restart=50, maxiter=600,
                        callback=history.append)
    print(f"{name:15s} fill={si.factor_nnz(M) / A.nnz:4.2f}  "
          f"converged={str(info == 0):5s}  iterations={len(history)}")
```

<!-- output -->
```text
ILUT(1e-2)      fill=3.24  converged=True   iterations=190
ILUT(1e-3)      fill=7.55  converged=False  iterations=600
ARMS            fill=5.45  converged=True   iterations=21
GeMSLR rank 0   fill=2.93  converged=True   iterations=539
GeMSLR rank 10  fill=3.15  converged=True   iterations=141
GeMSLR rank 30  fill=3.58  converged=True   iterations=82
```

More fill makes ILUT worse here, not better. ARMS converges in 21
iterations with less than twice the fill of the cheaper ILUT. For GeMSLR the
low-rank term is what makes it work: without it (rank 0) the method needs
539 iterations, and each increase of the rank cuts the iteration count for a small
increase in storage (`M.nnz_lowrank`). `partition="spectral"` selects
the same partitioner on every installation (the default `"auto"` uses
k-way partitioning when the compiled extension is present); see the
[GeMSLR page](/methods/gemslr/) for the other parameters.

## Connection to algebraic multigrid

Multigrid accelerates a smoother with a correction from a coarse grid.
Algebraic multigrid (AMG) builds the coarse level from the matrix alone
([Saad, 2003](/reference/bibliography/#saad-2003), §13.6). The block
factorization above has the same shape. Define the *ideal* interpolation
and restriction

$$
P = \begin{bmatrix} -B^{-1}F \\ I \end{bmatrix}, \qquad
R = \begin{bmatrix} -E B^{-1} & I \end{bmatrix}.
$$

Multiplying out gives $RAP = C - EB^{-1}F = S$: the Schur complement is
the Galerkin coarse-grid operator for these transfer operators
([Xu, Li and Osei-Kuffuor, 2025](/reference/bibliography/#xu-li-osei-kuffuor-2025),
§2.2.3). The fine unknowns are those in $B$, the coarse ones those in $C$.
Saad draws the parallel from his Algorithm 13.6, which is the
[four-step solve](/primer/schur-complements/#the-four-step-solve) of
chapter 5 with the backward solve split into two lines:

> The above solution steps are reminiscent of the two-grid cycle algorithm
> (Algorithm 13.2). The interpolation and restriction operations are
> replaced by those in lines 2 and 4, respectively.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 463

Line 2 of Algorithm 13.6 forms the reduced right-hand side, $g - E'z$ in
the notation of chapter 5. It moves information from the fine unknowns to
the coarse ones, so it acts as the restriction. Line 4 forms $z - F'v$
from the interface solution $v$ (called $y$ by Saad and in the recursive
solve above), which moves the coarse correction back to the fine
unknowns, so it acts as the interpolation. Read literally, the quote's
"respectively" pairs the two the other way round. Multilevel ILU uses
incomplete factors of $B$ where AMG uses a smoother, and drops entries of
$S$ where AMG uses sparse interpolation. The difference is in what is
approximated, not in the structure.

## Where to go next

- Method pages: [ARMS](/methods/arms/), [GeMSLR](/methods/gemslr/),
  [partial ILU and two-level solves](/methods/partial-ilu/).
- Orderings used here: [ddPQ](/orderings/ddpq/) and
  [graph partitioning](/orderings/partitioning/).
- [Eigenvalue estimates](/solvers/eigenvalues/): the Arnoldi routine
  behind the low-rank correction.
- [Choosing a preconditioner](/guide/choosing-a-preconditioner/).

<References :entries='["saad-2003", "saad-suchomel-2002", "saad-2005", "xu-et-al-2022", "xu-li-osei-kuffuor-2025"]' />
