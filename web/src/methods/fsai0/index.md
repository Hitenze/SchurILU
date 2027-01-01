# FSAI(0)

FSAI(0) is a factorized sparse approximate inverse for Hermitian positive
definite matrices. It builds a sparse lower triangular matrix $G$ with the
pattern of the lower triangle of $A$ such that $G^H G \approx A^{-1}$.
Applying the preconditioner takes two sparse matrix-vector products and no
triangular solves, and it stays Hermitian positive definite, so it can be
used with preconditioned CG.

[API reference](/reference/api/#fsai0) ·
[`FSAI0Result`](/reference/api/#fsai0result)

| Property | Value |
| --- | --- |
| Matrices | Hermitian positive definite (real symmetric or complex Hermitian) |
| Fill control | None: $G$ has the pattern of the lower triangle of $A$ |
| Application | $z = G^H (G r)$: two sparse products |
| Checks | Hermitian and positive definiteness checks; `repair=True` corrects the matrix |
| Partial factorization | No |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use FSAI(0) with [PCG](/solvers/pcg/) on symmetric or Hermitian positive
definite problems when you want a preconditioner whose application is
made only of sparse products. Every row of $G$ is computed from its own
small dense problem, and applying $G$ and $G^H$ needs no recurrences, so
the method suits parallel and vector hardware. SchurILU's kernels run on
one thread; `sip.fsai0` from [`schurilu.parallel`](/guide/parallel/) runs
both the setup and the products on several CPU threads.

FSAI(0) stores fewer entries than [ILU(0)](/methods/ilu0/) but usually
needs more iterations; see the comparison [below](#usage). It is not
defined for nonsymmetric or indefinite matrices; use an ILU for those.

## How it works

Let $A = L L^H$ be the exact Cholesky factorization, which is never
formed. FSAI looks for $G$ lower triangular with a prescribed pattern that
minimizes

$$
\lVert I - G L \rVert_F .
$$

Each row is an independent least-squares problem. Let $P_i$ be the
stored columns $j \le i$ of row $i$ of $A$ (the diagonal must be stored),
$m = \lvert P_i \rvert$, and let $g_i$ be the vector of the entries
$\bar G_{ij}$, $j \in P_i$: row $i$ of $G$, conjugated if $A$ is complex.
The normal equations for row $i$ are

$$
A(P_i, P_i)\, g_i = l_{ii}\, e_m ,
$$

where $e_m$ is the last unit vector of length $m$, the position of $i$ in
$P_i$. The right-hand side has a single nonzero because $L$ has no
entries above the diagonal, and it is known up to the scale $l_{ii}$. So
one solves with $e_m$ and fixes the scale so that $G A G^H$ has unit
diagonal:

$$
\hat g_i = A(P_i, P_i)^{-1} e_m, \qquad
g_i = \hat g_i \,/\, \sqrt{(\hat g_i)_m} .
$$

Then $G A G^H \approx I$, and $M^{-1} = G^H G \approx A^{-1}$. The method
and its theory are due to
[Kolotilina and Yeremin (1993)](/reference/bibliography/#kolotilina-yeremin-1993).

SchurILU computes the scaled row directly from a dense Cholesky
factorization of the small block, using that $C^{-H} e_m$ already has the
right scale:

```text
for i = 1, …, n
    P ← { j ≤ i : a(i, j) stored },  m ← |P|     # i is the last element of P
    K ← A(P, P);   K = C Cᴴ                       # dense Cholesky
    y ← C⁻ᴴ e_m                                   # y = K⁻¹ e_m / √((K⁻¹)_mm)
    G(i, P) ← conj(y)
```

The result stores $G$ as `M.L` (a CSR matrix; the name refers to its lower
triangular shape), and `M.solve(r)` computes $G^H (G r)$.

### Checks and repair

Each local Cholesky factorization needs a positive definite block, which
is guaranteed when $A$ is Hermitian positive definite. `fsai0` checks this
before it starts:

1. **Hermitian.** Every stored pair must satisfy
   $\lvert a_{ij} - \bar a_{ji} \rvert \le 64\,\varepsilon \sqrt{\lvert a_{ii} a_{jj} \rvert}$,
   where $\varepsilon$ is the machine epsilon of the matrix type.
2. **Positive definite.** All diagonal entries must be positive. Diagonal
   dominance is tested first, with exact row sums where rounding could
   matter. A row with $k$ off-diagonal entries counts as strictly dominant if
   its diagonal entry exceeds the sum of their magnitudes by more than
   $(k - 1)\,\varepsilon\,a_{ii}$, since the diagonal is often a rounded row
   sum. $A$ is accepted if every row is strictly dominant. It is also
   accepted if no row misses dominance by more than that rounding, each
   connected component of the graph has a strictly dominant row, and
   elimination along a spanning tree from these rows shows that they make
   up for what the other rows miss. Otherwise the matrix is scaled to
   unit diagonal and its smallest eigenvalue must exceed
   $64\,\varepsilon$ (double precision). For $n \le 64$ it is computed
   densely; larger matrices with bandwidth at most 16 or $n \le 256$ are
   tested with a banded or dense Cholesky factorization. In single precision,
   a matrix with more than 256 rows and a wider band is accepted earlier, if it
   is weakly dominant with rounded row sums and has a strictly dominant row in
   each connected component, because the tests that follow are slow there. A singular matrix can
   pass this way. The rest are tested with CG from a random
   vector, where a direction of nonpositive curvature proves that the matrix
   is not positive definite and convergence accepts it (the chance that the
   start hides a negative eigenvalue is about $10^{-6}$). If CG does not
   settle it, the signs of the pivots of a sparse factorization do. If the
   factor would have more than $10^8$ entries, CG runs once more on
   $G A G^H$, which has eigenvalues of the same signs. If that does not settle
   it either, the check fails.

A failed check, or a failed local factorization, raises
`scipy.linalg.LinAlgError`. With `repair=True`, `fsai0` instead:

- replaces a non-Hermitian $A$ with its Hermitian part $(A + A^H)/2$, and
- if positive definiteness still fails, shifts the diagonal by
  $\max_i (r_i - a_{ii})$ plus a small margin, where $r_i$ is the sum of
  the off-diagonal magnitudes of row $i$. The shifted matrix is strictly
  diagonally dominant, hence positive definite.

Each correction emits a `RuntimeWarning`. The corrections change only the
preconditioner, not the system you solve, and a large shift can make the
preconditioner weak.

## From the literature

Saad's book gives the motivation for approximate inverses in general:

> One possible remedy is to try to find a preconditioner that does not
> require solving a linear system. For example, the original system can be
> preconditioned by a matrix M which is a direct approximation to the
> inverse of A.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.5, p. 336

and describes the two-sided factored form. FSAI has the same form,
$G A G^H \approx I$ with $G$ lower triangular, but computes $G$ by the
Frobenius-norm minimization above rather than by the bordering
construction of that section:

> In the factored approach, two matrices L and U which are unit lower and
> upper triangular matrices are sought such that LAU ≈ D where D is some
> unknown diagonal matrix.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.5.6, p. 346

## Usage

Compare FSAI(0) with ILU(0) and with no preconditioner on a 3-D Laplacian,
using PCG:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for name, M in [("none", None), ("fsai0", si.fsai0(A)), ("ilu0", si.ilu0(A))]:
    history = []
    x, info = si.pcg(A, b, M=M, tol=1e-8, callback=history.append)
    fill = 0 if M is None else si.factor_nnz(M) / A.nnz
    print(f"{name:5}  fill={fill:.2f}  iterations={len(history)}  info={info}")
```

<!-- output -->
```text
none   fill=0.00  iterations=78  info=0
fsai0  fill=0.57  iterations=44  info=0
ilu0   fill=1.00  iterations=28  info=0
```

$G$ stores only the lower triangle of $A$, a fill ratio of 0.57 here.
FSAI(0) cuts the iteration count by about 45%, ILU(0) by almost two
thirds, at higher storage and with two triangular solves per application.

The next example checks the structure of the result:

```python
import numpy as np
import schurilu as si
from scipy.sparse import tril
from schurilu.utils import fd3d

A = fd3d(10, 10)
M = si.fsai0(A)
G = M.L
b = np.random.default_rng(0).standard_normal(A.shape[0])
print(((G != 0) != (tril(A) != 0)).nnz == 0,
      np.allclose((G @ A @ G.T).diagonal(), 1),
      np.allclose(M(b), G.T @ (G @ b)))
```

<!-- output -->
```text
True True True
```

$G$ has the pattern of the lower triangle of $A$, $G A G^T$ has unit
diagonal, and `M(b)` equals $G^T (G b)$. For a symmetric indefinite
matrix, `fsai0` refuses unless you ask for a repair:

```python
import warnings
import schurilu as si
from scipy.linalg import LinAlgError
from schurilu.utils import fd3d

A = fd3d(10, 10, shift=1.0)  # symmetric, indefinite
try:
    si.fsai0(A)
except LinAlgError as error:
    print("LinAlgError:", error)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    M = si.fsai0(A, repair=True)
print(caught[0].message)
```

<!-- output -->
```text
LinAlgError: fsai0 needs a symmetric positive definite matrix
fsai0: positive definiteness unverified, shifting the diagonal by 1
```

The result is an [`FSAI0Result`](/reference/api/#fsai0result) with
`solve`, `__call__`, `to_linear_operator`, `L`, `n`, `dtype` and `nnz`
(the entries of $G$, which is also what `factor_nnz` counts).

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `repair` | `False` | Use the Hermitian part and shift the diagonal when the checks fail, instead of raising (keyword only). |
| `backend` | current default | `"auto"`, `"python"` or `"cpp"`; see [kernels](/guide/backends/). |
| `check_finite` | `True` | Check `A` for NaN and Inf; see [skipping the checks](/guide/backends/#skipping-the-checks). |

FSAI(0) works in the type of `A`; integer input is converted to `float64`.

<References :entries='["kolotilina-yeremin-1993", "saad-2003"]' />
