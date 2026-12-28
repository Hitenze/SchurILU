# Incomplete factorizations

An incomplete LU (ILU) factorization runs Gaussian elimination but throws
away some of the fill-in. The result is a pair of sparse triangular factors
with $LU \approx A$, cheap to store and cheap to solve with: exactly what
[chapter 2](/primer/preconditioning/) asked of a preconditioner. This
chapter derives the main variants from one algorithm, shows how they trade
memory for iterations, and explains when they fail.

## Gaussian elimination, one row at a time

The textbook form of LU eliminates column by column (the KIJ order).
Sparse ILU codes use the IKJ order instead, which produces one row of $L$
and $U$ at a time and therefore fits the CSR format
([Saad, 2003](/reference/bibliography/#saad-2003), §10.3.1). Row $i$ is
combined with the rows $k < i$ of $U$ that are already final:

```text
for i = 2, …, n
    for k = 1, …, i−1 with a(i,k) ≠ 0
        a(i,k) ← a(i,k) / a(k,k)               # multiplier l(i,k)
        for j = k+1, …, n with a(k,j) ≠ 0
            a(i,j) ← a(i,j) − a(i,k) · a(k,j)  # may create fill
```

On exit the strict lower part of row $i$ holds row $i$ of $L$ (unit
diagonal implied) and the rest holds row $i$ of $U$. When $a_{ij}$ was zero
before the update, the new nonzero is fill. As
[chapter 1](/primer/) showed, fill makes exact LU of a large 3-D problem too
expensive.

## Dropping by pattern: A = LU − R

Choose a set $\mathcal{P}$ of positions $(i, j)$ that the factors may
occupy, always including the diagonal. Run the loop above, but skip every
update whose target $(i, j)$ is not in $\mathcal{P}$. (Saad's book
describes the same thing through the complementary *zero pattern*.) The
factors then satisfy

$$
A = LU - R, \qquad r_{ij} = 0 \ \text{ for } (i, j) \in \mathcal{P},
$$

so $LU$ reproduces $A$ exactly on the pattern and the error matrix $R$
lives on the dropped positions. For an M-matrix (nonpositive off-diagonal
entries and a nonnegative inverse, which includes discretized Laplacians)
this never breaks down for any pattern, and $A = LU - R$ is a regular
splitting ([Meijerink and van der Vorst, 1977](/reference/bibliography/#meijerink-van-der-vorst-1977);
[Saad, 2003](/reference/bibliography/#saad-2003), Theorem 10.2). For
general matrices there is no such guarantee; see
[Stability](#stability).

## ILU(0)

The simplest choice is the pattern of $A$ itself: no fill at all. Saad
defines ILU(0) by the property it enforces:

> Any pair of matrices L (unit lower triangular) and U (upper triangular)
> so that the elements of $A - LU$ are zero in the locations of $NZ(A)$.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.2, p. 307

Take the $4 \times 4$ Laplacian from chapter 1. Exact elimination creates
fill at $(2, 3)$ and $(3, 2)$. ILU(0) drops it:

$$
L = \begin{bmatrix}
1 & & & \\
-\tfrac14 & 1 & & \\
-\tfrac14 & 0 & 1 & \\
0 & -\tfrac{4}{15} & -\tfrac{4}{15} & 1
\end{bmatrix}, \quad
U = \begin{bmatrix}
4 & -1 & -1 & 0 \\
 & \tfrac{15}{4} & 0 & -1 \\
 & & \tfrac{15}{4} & -1 \\
 & & & \tfrac{52}{15}
\end{bmatrix}, \quad
R = LU - A = \begin{bmatrix}
0 & 0 & 0 & 0 \\
0 & 0 & \tfrac14 & 0 \\
0 & \tfrac14 & 0 & 0 \\
0 & 0 & 0 & 0
\end{bmatrix}.
$$

[`ilu0`](/reference/api/#ilu0) returns these factors in an
[`ILUResult`](/reference/api/#iluresult):
`si.ilu0(fd3d(2, 2)).to_complete()` gives $L$ and $U$ with their
diagonals, and `L @ U - A` is the matrix $R$ above.

ILU(0) costs one copy of $A$ and is often enough for mildly difficult
problems. For harder ones, allow some fill. Details are on the
[ILU(0) page](/methods/ilu0/).

## Levels of fill: ILU(k)

A *level* measures how indirectly a fill entry arises. Original nonzeros
have level 0 and zeros level $\infty$. When the update
$a_{ij} \leftarrow a_{ij} - l_{ik} u_{kj}$ runs, the level becomes

$$
\mathrm{lev}_{ij} \leftarrow \min\{\mathrm{lev}_{ij},\ \mathrm{lev}_{ik} + \mathrm{lev}_{kj} + 1\}.
$$

ILU($k$) keeps the entries of level at most $k$. Fill caused by two
original entries has level 1, fill from a level-1 and a level-0 entry has
level 2, and so on. The heuristic behind it:

> The rationale is that the level of fill should be indicative of the
> size: the higher the level, the smaller the elements.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.3.3, p. 311

For diagonally dominant matrices this holds well. For others it can fail
badly, because the pattern ignores the values; see the
[ILU(k) page](/methods/iluk/).

## Threshold dropping: ILUT

ILUT drops by value instead: an entry is discarded when it is small
relative to its row, and each row of $L$ and $U$ keeps at most `lfil`
entries. The pattern $\mathcal{P}$ is then decided during the
factorization. Two parameters (`droptol`, `lfil`) give finer control than
the level $k$. [ILUC](/methods/iluc/) applies the same idea to a Crout
(column-and-row) form of elimination. The [ILUT page](/methods/ilut/)
gives the exact drop rules SchurILU uses.

## Modified ILU

Dropping loses mass: for a PDE matrix, $Ae$ with $e = (1, \ldots, 1)^T$ is
the discretization of a constant function, and $LUe \ne Ae$ after
dropping. Modified ILU ([Gustafsson, 1978](/reference/bibliography/#gustafsson-1978))
adds the dropped entries of each row to its diagonal, so that

$$
LU e = A e ,
$$

the row sums of $LU$ and $A$ agree. In SchurILU, `modified=True` on
`ilu0`, `iluk` and `ilut` selects it.

## Comparing the variants

The run below factors the 3-D Laplacian with each variant and reports the
fill ratio, the relative size of the error matrix $R = LU - A$, the largest
row sum of $R$, and the FGMRES iteration count:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import norm
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
factors = {
    "ILU(0)": si.ilu0(A),
    "MILU(0)": si.ilu0(A, modified=True),
    "ILU(1)": si.iluk(A, lfil=1),
    "ILU(2)": si.iluk(A, lfil=2),
    "ILU(3)": si.iluk(A, lfil=3),
    "ILUT(1e-2, 10)": si.ilut(A, droptol=1e-2, lfil=10),
    "ILUT(1e-3, 20)": si.ilut(A, droptol=1e-3, lfil=20),
}
for name, M in factors.items():
    L, U = M.to_complete()
    R = L @ U - A
    rowsum = np.abs(R @ np.ones(A.shape[0])).max()
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:15s} fill={si.factor_nnz(M) / A.nnz:4.2f}  "
          f"|R|/|A|={norm(R) / norm(A):.3f}  max|Re|={rowsum:.2f}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
ILU(0)          fill=1.00  |R|/|A|=0.066  max|Re|=1.10  iterations=27
MILU(0)         fill=1.00  |R|/|A|=0.268  max|Re|=0.00  iterations=24
ILU(1)          fill=1.81  |R|/|A|=0.023  max|Re|=0.50  iterations=19
ILU(2)          fill=3.09  |R|/|A|=0.010  max|Re|=0.32  iterations=15
ILU(3)          fill=5.56  |R|/|A|=0.005  max|Re|=0.19  iterations=12
ILUT(1e-2, 10)  fill=2.34  |R|/|A|=0.018  max|Re|=0.42  iterations=18
ILUT(1e-3, 20)  fill=5.59  |R|/|A|=0.005  max|Re|=0.19  iterations=12
```

Three things to notice:

- More fill gives a smaller $R$ and fewer iterations, with diminishing
  returns: going from ILU(2) to ILU(3) nearly doubles the storage to save
  three iterations.
- At similar fill, ILUT and ILU($k$) are close on this matrix, whose
  entries decay regularly with the level. ILUT's value-based choice is
  meant for matrices with irregular values, where levels are a poor guide
  to size.
- MILU(0) zeroes the row sums but has a larger $R$ (the diagonal
  compensation is itself an error term). Here it saves three iterations.

## Stability

Two things go wrong with ILU on general matrices.

**Small or zero pivots.** If $u_{kk}$ is zero or tiny, the multipliers
$a_{ik}/u_{kk}$ explode or are undefined. Exact LU would pivot; ILU codes
usually replace the pivot by a small nonzero value, which keeps the
factorization going but can make it useless. SchurILU's `ilu0`, `iluk` and
`ilut` replace pivots below `max(tiny, eps * row_max)` (`row_max` is the
largest magnitude in the original row of $A$), warn, and report the count
in `M.n_pivot_replaced` (see
[pivot handling](/methods/ilut/#pivot-handling)).

**Unstable triangular solves.** Even with healthy pivots, the triangular
factors can be badly conditioned, so
$\lVert (LU)^{-1} \rVert = \lVert U^{-1}L^{-1} \rVert$ can be huge. Then
$M^{-1}A$ is far from the identity although $R$ looks small: since
$M^{-1}A = I - (LU)^{-1}R$, a large $(LU)^{-1}$ amplifies $R$.

> An unstable ILU factorization is one for which $M^{-1} = U^{-1}L^{-1}$
> has a very large norm leading to poor convergence or divergence of the
> outer iteration.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.4.4, p. 328

A cheap check is $\lVert (LU)^{-1} e \rVert_\infty$, one preconditioner
application to the all-ones vector. It is a lower bound for
$\lVert (LU)^{-1} \rVert_\infty$, so a large value proves instability.
SchurILU makes this solve after each ILU factorization and warns if it
overflows; see [skipping the checks](/guide/backends/#skipping-the-checks).

The first demo shuffles the rows of a 2-D Laplacian. The system has the
same solution and condition number as before, but almost every diagonal
entry is now zero:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

rows = np.random.default_rng(0).permutation(900)
A = fd3d(30, 30)[rows]  # shuffle the rows
b = np.random.default_rng(0).standard_normal(A.shape[0])[rows]
print("zero diagonal entries:", np.sum(A.diagonal() == 0), "of", A.shape[0])

def solve(name, A, b, M):
    history = []
    try:
        _, info = si.fgmres(A, b, M=M, tol=1e-8, maxiter=300, callback=history.append)
        print(f"{name:12s} info={info:3d}  iterations={len(history)}")
    except ValueError as error:
        print(f"{name:12s} {error}")

solve("ILU(0)", A, b, si.ilu0(A))
solve("ILUT", A, b, si.ilut(A, droptol=1e-3, lfil=20))
solve("ILUTP", A, b, si.ilutp(A, droptol=1e-3, lfil=20))
p, q, nB = si.ddpq(A)
B = A[p][:, q]
solve("ddPQ + ILUT", B, b[p], si.ilut(B, droptol=1e-3, lfil=20))
```

<!-- output -->
```text
zero diagonal entries: 897 of 900
ILU(0)       info=300  iterations=300
ILUT         preconditioner returned NaN or Inf
ILUTP        info=  0  iterations=9
ddPQ + ILUT  info=  0  iterations=9
```

ILU(0) runs on replaced pivots and does not converge; ILUT overflows.
Two remedies work: [ILUTP](/methods/ilutp/) swaps columns during the
factorization to pick a large pivot, and [ddPQ](/orderings/ddpq/) permutes
rows and columns beforehand to put large entries on the diagonal.

The second demo is an indefinite problem, the 2-D Laplacian minus $0.4I$.
No pivot is replaced, and in a separate check the smallest pivot magnitude
of the two unstable factorizations below was about 0.15. Yet moderate-fill
ILUT is unstable. The growth is printed as a power of ten:

```python
import numpy as np
import schurilu as si
from scipy.sparse import identity
from schurilu.utils import fd3d

A = fd3d(40, 40, shift=0.4)  # Laplacian minus 0.4 I: indefinite
n = A.shape[0]
b = np.random.default_rng(0).standard_normal(n)
factors = {
    "ILU(0)": si.ilu0(A),
    "ILUT(1e-2, 10)": si.ilut(A, droptol=1e-2, lfil=10),
    "ILUT(1e-3, 20)": si.ilut(A, droptol=1e-3, lfil=20),
    "ILUT(1e-4, 40)": si.ilut(A, droptol=1e-4, lfil=40),
    "shifted ILUT": si.ilut(A + 0.8 * identity(n), droptol=1e-3, lfil=20),
}
for name, M in factors.items():
    growth = np.abs(M.solve(np.ones(n))).max()  # lower bound on ||(LU)^-1||
    power = int(np.floor(np.log10(growth)))
    history = []
    _, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, maxiter=300,
                        callback=history.append)
    print(f"{name:15s} fill={si.factor_nnz(M) / A.nnz:5.2f}  "
          f"|(LU)^-1 e|~1e{power:<+3d} converged={str(info == 0):5s}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
ILU(0)          fill= 1.00  |(LU)^-1 e|~1e+0  converged=False  iterations=300
ILUT(1e-2, 10)  fill= 3.99  |(LU)^-1 e|~1e+11 converged=False  iterations=300
ILUT(1e-3, 20)  fill= 7.93  |(LU)^-1 e|~1e+7  converged=False  iterations=300
ILUT(1e-4, 40)  fill=15.42  |(LU)^-1 e|~1e+0  converged=True   iterations=4
shifted ILUT    fill= 3.56  |(LU)^-1 e|~1e+0  converged=False  iterations=300
```

ILU(0) is stable but too crude for an indefinite matrix. The two middle
factorizations have $\lVert (LU)^{-1} e \rVert_\infty$ of $10^7$ or more
and fail. Near-complete ILUT is stable again and converges in
four steps. The *diagonal shift* remedy, factoring $A + \alpha I$ instead of
$A$ (here $\alpha = 0.8$), cures the instability but gives a preconditioner
that is too far from $A$ for this problem. Remedies for instability, in
short:

| Remedy | What it does | In SchurILU |
| --- | --- | --- |
| Pivoting | choose a large pivot in the current row | [`ilutp`](/methods/ilutp/) |
| Reordering | permute large entries to the diagonal, or reduce fill | [`ddpq`](/orderings/ddpq/), [orderings](/orderings/) |
| Diagonal shift | factor A + αI, apply it to A | build the shifted matrix yourself |
| More accuracy | smaller `droptol`, larger `lfil` | [`ilut`](/methods/ilut/), [`iluc`](/methods/iluc/) |
| Multilevel | factor a well-behaved block, defer the rest | [`arms`](/methods/arms/), [`GeMSLR`](/methods/gemslr/) |

The last row is the subject of chapters
[5](/primer/schur-complements/) and [6](/primer/multilevel-methods/).

## Where to go next

- [Orderings and fill](/primer/orderings/): how the numbering of the
  unknowns changes fill and ILU quality.
- Method pages: [ILU(0)](/methods/ilu0/), [ILU(k)](/methods/iluk/),
  [ILUT](/methods/ilut/), [ILUC](/methods/iluc/), [ILUTP](/methods/ilutp/).
- [Choosing a preconditioner](/guide/choosing-a-preconditioner/).

<References :entries='["saad-2003", "meijerink-van-der-vorst-1977", "gustafsson-1978"]' />
