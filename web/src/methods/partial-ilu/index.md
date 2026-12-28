# Partial ILU and two-level solves

A partial ILU eliminates only the leading `nB` unknowns of a matrix. It
returns incomplete factors of the leading block, the two coupling blocks
transformed by those factors, and an approximation of the Schur complement
on the remaining unknowns. Pair it with any solver for the Schur complement
to obtain a two-level preconditioner, and swap that solver without
repeating the elimination.

[API reference](/reference/api/#iluresult) ·
[`TwoLevel`](/reference/api/#twolevel)

| Property | Value |
| --- | --- |
| Factorizations | [`ilu0`](/methods/ilu0/), [`iluk`](/methods/iluk/) and [`ilut`](/methods/ilut/) with `nB` |
| Fill control | Per block `(B, E/F, S)`: levels for `iluk`, `droptol` and `lfil` for `ilut` |
| Output | [`ILUResult`](/reference/api/#iluresult) with `L`, `U`, `D`, `E`, `F`, `S` and `to_complete()` |
| Two-level solve | `M.with_schur_solver(solver, p=p, q=q)` returns a [`TwoLevel`](/reference/api/#twolevel) |
| Schur solvers | A factor with `solve`, a callable, a matrix approximating $\hat S^{-1}$, applied by multiplication, or a `LinearOperator` |
| Kernels | Python and C++ |
| License | MIT |

## When to use it

Use a partial factorization when your unknowns split naturally into a
large set that is cheap to eliminate and a smaller set that couples
everything: subdomain interiors and their interfaces, an independent set
and its complement, or the rows that a [ddPQ](/orderings/ddpq/) ordering
finds diagonally dominant and the rest. Then:

- spend the effort on the small Schur complement, with a direct solver,
  another ILU, or an inner iteration;
- compare several Schur solvers on the same elimination; and
- build multilevel methods, which apply the same step recursively to the
  Schur complement ([ARMS](/methods/arms/), [GeMSLR](/methods/gemslr/)).

The [Schur complement primer](/primer/schur-complements/) explains the
idea, and [partitioning](/orderings/partitioning/) and
[nested dissection](/orderings/nested-dissection/) produce interface
orderings.

## How it works

Order the unknowns so that the ones to eliminate come first, and split
the matrix into blocks, with $B$ of order $n_B$:

$$
A = \begin{pmatrix} B & F \\ E & C \end{pmatrix}.
$$

If $B$ is nonsingular with $B = L_B U_B$, block Gaussian elimination gives

$$
A = \begin{pmatrix} L_B & 0 \\ E U_B^{-1} & I \end{pmatrix}
    \begin{pmatrix} U_B & L_B^{-1} F \\ 0 & S \end{pmatrix},
\qquad S = C - E B^{-1} F.
$$

$S$ is the Schur complement. Solving $Ax = b$ reduces to one solve with
$S$ plus triangular solves with $L_B$ and $U_B$.

A partial ILU computes all of these pieces incompletely in one row-wise
sweep. Rows $1, \dots, n_B$ are factored as in a full (non-partial) ILU.
Each later row is eliminated only against the first $n_B$ pivots; what is
left in its first $n_B$ columns is a row of $\hat E \approx E U_B^{-1}$,
and what is left in the remaining columns is a row of
$\hat S \approx C - \hat E \hat F$.
Dropping follows the rules of the chosen method, with a separate level, tolerance
or fill limit for each block:

```text
for i = 1, …, n
    w ← a(i, :)
    for k < min(i, n_B + 1) with w(k) ≠ 0, in increasing order
        w(k) ← w(k) / u(k, k)
        w ← w − w(k) · u(k, :)               # with dropping
    if i ≤ n_B:  l(i, 1 : i−1) ← w(1 : i−1);  u(i, i : n) ← w(i : n)
    else:        ê(i, 1 : n_B) ← w(1 : n_B);  ŝ(i, n_B+1 : n) ← w(n_B+1 : n)
```

The rows of $U$ for $i \le n_B$ extend into the trailing columns; that part
is $\hat F \approx L_B^{-1} F$. With no dropping at all, the three
approximations are exact.

### The result object

| Attribute | Content |
| --- | --- |
| `M.L` | $n \times n$: the strict lower part of $L_B$ in the first `nB` rows, $\hat E$ in the rest |
| `M.U` | $n \times n$: the strict upper part of $U_B$ and $\hat F$ in the first `nB` rows |
| `M.D` | Length $n$; `M.D[:nB]` holds the reciprocal pivots of $U_B$ |
| `M.E`, `M.F` | $\hat E$ ($(n - n_B) \times n_B$) and $\hat F$ ($n_B \times (n - n_B)$) |
| `M.S` | $\hat S$, of order $n - n_B$ |
| `M.nB`, `M.n` | Sizes of the leading block and of the matrix |
| `M.to_complete()` | $L_B$ and $U_B$ with their diagonals |

`E`, `F` and `S` are `None` for a full (non-partial) ILU. On its own,
`M.solve(b)` applies $(L_B U_B)^{-1}$ to the first `nB` components of `b`
and passes the others through unchanged: a block-diagonal preconditioner
that ignores the coupling. To use the coupling, add a Schur solver.

### Two-level solve

`M.with_schur_solver(solver, p=p, q=q)` returns a
[`TwoLevel`](/reference/api/#twolevel) operator. Suppose `M` factors the
permuted matrix `A[p][:, q]`, where `p` and `q` map each new position to the
original row and column. For a right-hand side $b$ in the original
ordering, split `b[p]` into $b_B$ (first `nB` entries) and $b_C$, and
compute

$$
z = L_B^{-1} b_B, \qquad
y = \tilde S^{-1} (b_C - \hat E z), \qquad
x_B = U_B^{-1} (z - \hat F y),
$$

where $\tilde S^{-1}$ is the solver you supply. The result
$(x_B, y)$ is scattered back into `x[q]`. With exact factors and an exact
Schur solve this is $A^{-1} b$. The two-level preconditioner is as good
as its parts: how well $L_B U_B$, $\hat E$, $\hat F$ and $\hat S$
approximate the exact blocks, and how well $\tilde S^{-1}$ approximates
$\hat S^{-1}$.

- **Permutations.** With a symmetric permutation, pass only `p`. Omit both
  when `M` factors `A` in its original ordering.
- **Solvers.** `solver` acts on vectors of length $n - n_B$. It may be an
  object with a `solve` method (any SchurILU factor, or SciPy's `splu`),
  a callable, a sparse or dense matrix that is applied by multiplication as
  an approximate inverse, or a `LinearOperator`.
- **Sharing.** Each call to `with_schur_solver` reuses the arrays of `M`,
  so trying several solvers costs nothing extra in setup.
- **Complex solvers.** For a complex Schur solver on a real system, pass
  complex factors, or wrap the callback in a `LinearOperator` with a
  complex `dtype`.

`TwoLevel` has `solve`, `__call__` and `to_linear_operator`, like the other
preconditioners. With the C++ backend, the whole two-level solve stays in C++ when the
Schur solver is a sparse or dense matrix or a SchurILU factor built with
the C++ backend (any except [`superlu`](/methods/superlu/), which calls
SciPy). Other solvers are called back in Python once per application.

## From the literature

The block factorization is classical. Saad's book describes the Schur
complement as part of block LU:

> The Schur complement can therefore be regarded as the (2,2) block in the
> U part of the block-LU factorization of A.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §14.2.2, p. 475

Chapter 14 of the book labels the coupling blocks the other way round
from SchurILU, with $S = C - F B^{-1} E$. Its §13.6.4 uses SchurILU's
labels, $\begin{pmatrix} B & F \\ E & C \end{pmatrix}$, factors
$B \approx LU$, and leaves the Schur solve open:

> The Schur complement system can now be solved in some unspecified
> manner. Once this is done, we need to back-solve with the U matrix.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §13.6.4, p. 462

The two-level ILU of
[Xu, Li and Osei-Kuffuor (2025)](/reference/bibliography/#xu-li-osei-kuffuor-2025),
which uses the same labels, builds a preconditioner from exactly these
pieces:

> To construct a preconditioner using this framework, B is approximated by
> its ILU factorization, B ≈ LU, and the Schur system Sy = ĝ is only solved
> approximately.
>
> — [Xu, Li and Osei-Kuffuor (2025)](/reference/bibliography/#xu-li-osei-kuffuor-2025), arXiv v1, p. 4

The same paper (§2.3) shows that for elliptic problems, a standard
modified ILU of $B$ makes the implied interpolation reproduce constant
vectors. Pass `modified=True` to `ilu0`, `iluk` or `ilut` to try this.

## Usage

### Compare two Schur complement solvers

Use one column of a 32 × 32 grid as the interface and order its unknowns
last. Partial ILU(0) eliminates the first `nB` unknowns and returns the
approximate Schur complement in `f.S`:

```python
import numpy as np
import schurilu as si
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from schurilu.utils import fd3d

A = fd3d(32, 32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
interface = np.arange(A.shape[0]) % 32 == 16
p = np.argsort(interface, kind="stable")
f = si.ilu0(si.permute(A, p), nB=np.count_nonzero(~interface))

diagonal = f.with_schur_solver(diags(1 / f.S.diagonal()), p=p)
direct = f.with_schur_solver(splu(f.S.tocsc()), p=p)

for name, M in [("Diagonal", diagonal), ("Sparse LU", direct)]:
    history = []
    x, info = si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
    print(f"{name}  iterations={len(history)}  info={info}")
```

<!-- output -->
```text
Diagonal  iterations=37  info=0
Sparse LU  iterations=29  info=0
```

The diagonal matrix is passed as an approximate inverse and applied by
multiplication; the SciPy `splu` object is used through its `solve`
method. FGMRES(30) needs 37 iterations with diagonal scaling of $\hat S$
and 29 with sparse LU.

### Inspect the blocks and count storage

```python
import numpy as np
import schurilu as si
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from schurilu.utils import fd3d

A = fd3d(32, 32)
interface = np.arange(A.shape[0]) % 32 == 16
p = np.argsort(interface, kind="stable")
f = si.ilu0(si.permute(A, p), nB=np.count_nonzero(~interface))
print(f.nB, f.E.shape, f.F.shape, f.S.shape)

diagonal = f.with_schur_solver(diags(1 / f.S.diagonal()), p=p)
direct = f.with_schur_solver(splu(f.S.tocsc()), p=p)
print(A.nnz, si.factor_nnz(f), si.factor_nnz(diagonal), si.factor_nnz(direct))
```

<!-- output -->
```text
992 (32, 992) (992, 32) (32, 32)
4992 4992 4930 4994
```

[`factor_nnz`](/reference/api/#factor_nnz) counts numerical entries:

- for a partial ILU, the strict parts of `L` and `U`, the entries of `S`,
  and one pivot per eliminated row. ILU(0) keeps the pattern of $A$, so the
  count equals `A.nnz`;
- for a `TwoLevel`, the same minus `S`, plus the storage of the Schur
  solver: 32 entries for the diagonal, and for `splu` the entries of the
  SciPy LU factors, with each pivot counted once.

An opaque callable has no measurable storage, and `factor_nnz` raises
`TypeError` for it.

### Check the exact case

With nothing dropped, the blocks match their exact definitions and the
two-level solve with an exact Schur solver is $A^{-1}$:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import splu, spsolve
from schurilu.utils import fd3d

A = fd3d(12, 12)
n = A.shape[0]
interface = np.arange(n) % 12 == 6
p = np.argsort(interface, kind="stable")
nB = np.count_nonzero(~interface)
Ap = si.permute(A, p)
f = si.ilut(Ap, droptol=0, lfil=n, nB=nB)  # nothing is dropped

B, F = Ap[:nB, :nB], Ap[:nB, nB:]
E, C = Ap[nB:, :nB], Ap[nB:, nB:]
S = C - E @ spsolve(B.tocsc(), F.tocsc())
L_B, U_B = f.to_complete()
print(np.allclose((f.S - S).toarray(), 0),
      np.allclose((f.E @ U_B - E).toarray(), 0),
      np.allclose((L_B @ f.F - F).toarray(), 0))

M = f.with_schur_solver(splu(f.S.tocsc()), p=p)
b = np.random.default_rng(0).standard_normal(n)
print(np.allclose(A @ M(b), b))
```

<!-- output -->
```text
True True True
True
```

### Nonsymmetric permutations

A [ddPQ](/orderings/ddpq/) ordering permutes rows and columns differently
to bring large entries to the diagonal of $B$. Pass both permutations, and
`TwoLevel` works in the original ordering. Here the columns of a Laplacian
are shuffled, so most diagonal entries are zero, and
[ILUTP](/methods/ilutp/) handles the Schur complement:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(16, 16)
n = A.shape[0]
A = A[:, np.random.default_rng(1).permutation(n)].tocsr()
b = np.random.default_rng(0).standard_normal(n)
p, q, nB = si.ddpq(A, tol=0.8)  # factor A[p][:, q]
f = si.ilut(A[p][:, q], nB=nB, droptol=(1e-3, 1e-3, 1e-4))
M = f.with_schur_solver(si.ilutp(f.S, droptol=1e-4), p=p, q=q)
history = []
x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
print(f"nB={nB}  p equals q: {np.array_equal(p, q)}  iterations={len(history)}")
```

<!-- output -->
```text
nB=60  p equals q: False  iterations=3
```

`droptol=(1e-3, 1e-3, 1e-4)` sets the ILUT tolerance for $B$, for the
couplings and for $S$; `lfil` accepts three values in the same way.

### Parameters

`with_schur_solver(solver, *, p=None, q=None)`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `solver` | required | Approximate inverse action on vectors of length $n - n_B$. |
| `p` | `None` | Row permutation (new to old) of the factored matrix. |
| `q` | `None` | Column permutation; defaults to `p`. |

Partial factorizations take these arguments:

| Factorization | Arguments |
| --- | --- |
| `ilu0(A, nB=...)` | No fill parameters: $\hat E$, $\hat F$ and $\hat S$ keep the patterns of $E$, $F$ and $C$. |
| `iluk(A, lfil=(B, E/F, S), nB=...)` | Level of fill per block. |
| `ilut(A, droptol=(B, E/F, S), lfil=(B, E/F, S), nB=...)` | Tolerance and fill limit per block. |

Two values `(x, y)` expand to `(x, y, x)`. `nB=None` factors the whole
matrix, and `nB` must lie between 0 and $n$.

<References :entries='["saad-2003", "xu-li-osei-kuffuor-2025"]' />
