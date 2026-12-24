# Several right-hand sides

`pcg`, `fgmres` and `fgmrez` solve $AX = B$ for $k$ right-hand sides in
one call when `b` has shape `(n, k)`. By default they use a block Krylov
method: all columns search one shared subspace, so each column profits
from the directions found by the others and the iteration count drops.
The alternative, `method="pseudo"`, keeps one recurrence per column and
only shares the work of applying $A$ and $M^{-1}$.

[API reference: pcg](/reference/api/#pcg) ·
[fgmres](/reference/api/#fgmres)

| Property | `method="block"` | `method="pseudo"` |
| --- | --- | --- |
| Search space | One Krylov space per group of at most `block_size` columns | One Krylov space per column |
| Iterations | Fewer; `maxiter` and `restart` count block iterations | As many as separate solves |
| Results | Agree with separate solves to the tolerance | Equal to separate solves bit for bit (one exception [below](#pseudo-block-iterations)) |
| Memory, `pcg` | A few `n × block_size` arrays | Four vectors per column |
| Memory, `fgmres` | Up to `2 * restart * block_size` vectors per cycle | `2 * restart + 1` vectors per column in progress |
| Kernels | Python and C++ | Python and C++ |
| License | MIT | MIT |

::: info
Several right-hand sides need a SchurILU version newer than 0.2.0. Until
it is released, [install from source](/guide/getting-started/#installation).
:::

## When to use it

Pass all right-hand sides at once whenever you have them together, for
example several load cases, sources or time steps with the same matrix.
If a right-hand side depends on the solution of the previous one, solve
them one by one instead.

The default `method="auto"` selects `"block"` for two or more columns (and
`"pseudo"` in extended precision, which the block methods do not
support). The two methods suit different problems:

| | `"block"` | `"pseudo"` |
| --- | --- | --- |
| Best for | Slowly converging problems, weak preconditioners | Nearly exact preconditioners, results that must equal separate solves |
| Cost of one iteration | Dense products and factorizations of `n × block_size` arrays on top of $A$ and $M^{-1}$ | The vector work of separate solves |

The input does not show how hard a problem is, and `"block"` is the safer
choice: in our timings it took up to about three times as long as
`"pseudo"` on easy problems, while `"pseudo"` took many times as long on
some hard ones, and some problems converged only with `"block"`. For many
solves with the same matrix, time both.

A single column, of shape `(n,)` or `(n, 1)`, always uses the standard
[PCG](/solvers/pcg/) or [FGMRES](/solvers/fgmres/) iteration.

## How it works

Let $R_0 = B - AX_0$ and $Z_0 = M^{-1}R_0$ be the initial residuals and
preconditioned residuals of a group of $k$ columns. A block method looks
for every column of the solution in the block Krylov space

$$
\mathcal{K}_m(M^{-1}A, Z_0) =
\mathrm{span}\{Z_0,\ M^{-1}A Z_0,\ \dots,\ (M^{-1}A)^{m-1} Z_0\},
$$

the sum of the Krylov spaces of the single columns. Its dimension is up to
$mk$, and each column is optimal over all of it: block CG minimizes the
$A$-norm of each error, block GMRES each residual norm. The space for one
column grows by up to $k$ dimensions per iteration rather than by one, so
in exact arithmetic and without restarts no column needs more iterations
than it would alone.

For block CG this has a clear effect on the convergence bound of
[PCG](/solvers/pcg/#how-it-works). Let
$\lambda_1 \le \dots \le \lambda_n$ be the eigenvalues of $M^{-1}A$. Up to
a constant factor, $\kappa = \lambda_n / \lambda_1$ is replaced by
$\lambda_n / \lambda_k$: the $k - 1$ smallest eigenvalues, which often
cause slow convergence, no longer count
([O'Leary 1980](/reference/bibliography/#oleary-1980)).

The price is dense linear algebra. Scalars of the single-vector method
become $k \times k$ matrices, and inner products and updates become
products with $n \times k$ blocks. The other difficulty is that columns of
the block can become linearly dependent, for instance when one system
converges before the others. Both methods below remove such directions
as they appear, so zero, repeated and dependent right-hand sides are
allowed.

### Block conjugate gradients

`pcg` uses the variant of block CG that keeps the residual block in
factored form,

$$
R_j = Q_j \sigma_j, \qquad Q_j^H M^{-1} Q_j = I,
$$

with a small matrix $\sigma_j$. It goes back to
[Dubrulle (2001)](/reference/bibliography/#dubrulle-2001), who called it
BCGrQ; it is also known as DR-BCG. Only the well-conditioned factor $Q_j$
enters the recurrences, so a nearly dependent residual block does no harm:

```text
R ← B − A X;  factor R = Q σ with Qᴴ M⁻¹ Q = I
Z ← M⁻¹ Q;  S ← Z
for j = 1, …, maxiter
    W ← A S;  ξ ← (Sᴴ W)⁻¹
    X ← X + S ξ σ
    T ← Q − W ξ                          # residual block is now T σ
    stop if every column of T σ is small
    factor T = Q ζ with Qᴴ M⁻¹ Q = I     # drops directions that are roundoff
    Z ← M⁻¹ Q;  S ← Z + S ζᴴ
    σ ← ζ σ
R ← B − A X;  start again with the columns that miss their tolerance
```

With one column this is ordinary PCG with normalized residuals.

SchurILU's details:

- **Factorization.** $Q$ comes from a pivoted Cholesky factorization of
  the Gram matrix $T^H M^{-1} T$. Columns that it leaves out are
  orthogonalized again, and dropped if only roundoff remains.
- **Breakdown.** If $S^H A S$ is not positive definite, the unfinished
  columns of the group start over in two halves from the last checked
  solution. A column for which $A$ or $M$ is not positive definite is
  separated in this way and gets a negative `info`; the others can still
  converge.
- **Nonsymmetric preconditioners.** The short recurrence needs a
  Hermitian $M$. When the solver detects that $Q^H M^{-1} Q$ is not
  Hermitian, as with [ILUT](/methods/ilut/), it computes the coefficients
  by explicit projections as in flexible CG. This often converges, but
  there is no guarantee; check `info`, or use `fgmres`.

### Block FGMRES

`fgmres` and `fgmrez` extend the [FGMRES](/solvers/fgmres/#how-it-works)
relation to blocks,

$$
A Z_m = V_{m+1} \bar H_m,
$$

where $V_{m+1}$ has orthonormal columns and $\bar H_m$ is now block
Hessenberg. One small least-squares problem with several right-hand
sides gives the minimal residual of every column. Because the
preconditioned vectors $Z_m$ are stored, $M$ may change from step to step.

A block method can waste work: after a few steps some combinations of the
residuals are already below the tolerance, yet the full block is still
multiplied by $A$ and $M^{-1}$. *Deflation* avoids that. Before each step
the residual block, with every column divided by its tolerance, is split
by a small singular value decomposition. Directions with a singular value
above one still matter for some column; $A$ and $M^{-1}$ are applied to
these only:

```text
R ← B − A X
while a column misses its tolerance and fewer than maxiter iterations
    factor R = V G with orthonormal V            # drops dependent directions
    repeat until every column is small or Z is full
        split the candidate directions: keep those that still matter
        Z(new) ← M⁻¹ V(kept);  W ← A Z(new)
        orthogonalize W against V and append the result to V
        update the triangular factor of the block Hessenberg matrix and G
    Y ← solve the least-squares problem;  X ← X + Z Y
    R ← B − A X                                  # true residuals, then restart
```

The other directions are not lost: they stay in the basis as candidates
and return when they matter again. This is the deflation at each
iteration of
[Calandra et al. (2013)](/reference/bibliography/#calandra-et-al-2013).
The option `deflation` selects how often the choice is made:

| `deflation` | Directions that $A$ and $M^{-1}$ are applied to |
| --- | --- |
| `"step"` (default) | Chosen before every block iteration |
| `"restart"` | Chosen once, at the start of each cycle |
| `"rank"` | All that are numerically independent |

A cycle has room for `restart` times the number of columns in the group.
When deflation narrows the blocks, the cycle runs for more iterations in
the same memory. A column that does not converge returns its iterate with
the smallest residual at the end of a cycle.

### Groups

More columns per block save iterations but make each iteration more
expensive. `block_size` (default 8) limits the width: more right-hand
sides are split into groups of equal size (to within one column) that are
solved one after another. A larger value such as 16 can pay off for hard
problems and needs more memory.

### Pseudo-block iterations

`method="pseudo"` runs the single-vector algorithm for every column, with
its own coefficients and its own stopping test. The C++ kernels compute
the products with $A$ and $M^{-1}$ for up to 8 columns at once where the
operators store enough entries per row to gain from it. Multiplying a
sparse matrix by 8 vectors in one pass reads the matrix from memory
once instead of 8 times. The results do not depend on this choice.

Every column matches a separate solve bit for bit. The exception is `pcg`
with the Python kernels on a BLAS library whose rounding depends on memory
alignment, such as Accelerate on Intel Macs: there two equal calls can
already differ in the last digits.

## From the literature

Block conjugate gradients were introduced by O'Leary, who names several
right-hand sides as the first reason to use them:

> If there are $s$ systems to be solved, the block conjugate gradient
> algorithm will solve them in at most $\lceil n/s \rceil$ iterations and
> may involve less work than applying the conjugate gradient algorithm
> $s$ times.
>
> — [O'Leary (1980)](/reference/bibliography/#oleary-1980), p. 294

Dubrulle's variants address the weak point of the original algorithm:

> One of the main difficulties encountered in block designs concerns rank
> defects that may appear in the descent or residual matrices.
>
> — [Dubrulle (2001)](/reference/bibliography/#dubrulle-2001), p. 216

In the experiments of
[Tichý, Meurant and Šimonová (2025)](/reference/bibliography/#tichy-meurant-simonova-2025),
the variant used here converged faster than the other block CG variants
and reached the highest accuracy.

## Usage

Solve for eight random right-hand sides with ILU(0), and compare the two
methods. The callback receives an array with one residual norm per column
after each iteration:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
B = np.random.default_rng(0).standard_normal((A.shape[0], 8))
M = si.ilu0(A)
for method in ("block", "pseudo"):
    history = []
    X, info = si.pcg(A, B, M=M, tol=1e-8, method=method, callback=history.append)
    residual = np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)
    print(f"{method:6s}  X{X.shape}  info={info}  iterations={len(history)}"
          f"  {residual.max() <= 1e-8}")
```

<!-- output -->
```text
block   X(8000, 8)  info=[0 0 0 0 0 0 0 0]  iterations=20  True
pseudo  X(8000, 8)  info=[0 0 0 0 0 0 0 0]  iterations=28  True
```

`X` has the shape of `B`, and `info` holds one code per column with the
[usual meaning](/solvers/#return-codes).

On a hard problem the shared space matters more. This is the indefinite
Laplacian from the [FGMRES page](/solvers/fgmres/#usage), where short
restart cycles converge slowly. Counting the vectors that $M^{-1}$ is
applied to shows the total work:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20, shift=0.3)
B = np.random.default_rng(0).standard_normal((A.shape[0], 8))
ilu = si.ilut(A, droptol=1e-2, lfil=10)
widths = []

def M(V):  # (n,) or (n, w)
    widths.append(1 if V.ndim == 1 else V.shape[1])
    return ilu.solve(V)

M.accepts_blocks = True
for method, deflation in (("pseudo", None), ("block", "rank"), ("block", "step")):
    widths.clear()
    X, info = si.fgmres(A, B, M=M, tol=1e-8, restart=20, maxiter=2000,
                        method=method, deflation=deflation)
    print(f"{method:6s} {str(deflation):4s}  converged={not info.any()}"
          f"  calls={len(widths)}  vectors={sum(widths)}")
```

<!-- output -->
```text
pseudo None  converged=True  calls=318  vectors=2204
block  rank  converged=True  calls=21  vectors=161
block  step  converged=True  calls=21  vectors=152
```

Separate recurrences need about 275 applications of $M^{-1}$ per
right-hand side; the block method needs about 20. One cycle of 20 block
iterations builds a space of up to 160 dimensions, while the single-vector
method keeps at most 20 before it restarts. Deflation saves some more
applications towards the end.

### Tolerances per column

`tol` and `atol` take one number or a sequence of $k$ numbers. Each column
must meet its own tolerance:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
rng = np.random.default_rng(0)
B = rng.standard_normal((A.shape[0], 4))
B[:, 2] = 0                       # zero column
B[:, 3] = B[:, 0] - 2 * B[:, 1]   # dependent column
tol = np.array([1e-4, 1e-10, 1e-6, 1e-6])
X, info = si.pcg(A, B, M=si.ilu0(A), tol=tol)
print(info, np.linalg.norm(B - A @ X, axis=0) <= tol * np.linalg.norm(B, axis=0))
print("zero column:", not X[:, 2].any())
```

<!-- output -->
```text
[0 0 0 0] [ True  True  True  True]
zero column: True
```

### Operators that take several vectors

By default a callable, a `LinearOperator` or a
[`superlu`](/methods/superlu/) factor receives one vector at a time. An
operator can also receive an array of shape `(n, w)`:

- a `LinearOperator` does so if it defines `matmat`;
- a function, or an object `M` with a `solve` method, does so if it has a
  true attribute `accepts_blocks`. (For `M`, `solve` comes before
  `matmat`.)

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
B = np.random.default_rng(0).standard_normal((A.shape[0], 8))
M = si.ilu0(A)
shapes = set()

def matvec(V):
    shapes.add(V.shape)
    return A @ V

for accepts in (False, True):
    matvec.accepts_blocks = accepts
    shapes.clear()
    X, info = si.pcg(matvec, B, M=M, tol=1e-8)
    print(accepts, info.any(), sorted(shapes, key=len))
```

<!-- output -->
```text
False False [(8000,)]
True False [(8000, 8)]
```

The array is stored by rows and has the working precision, and the result
must have the same shape. The width `w` can change from call to call, and
a single vector always comes as `(n,)`. The Python kernels pass blocks
only with `method="block"`. If your operator rounds a block differently
from single vectors, `"pseudo"` no longer matches separate solves bit for
bit.

SchurILU's own factor objects take blocks without any of this: pass the
matrix and the factor directly, and the whole iteration stays in C++ (see
[kernels](/guide/backends/#keeping-the-iteration-in-c)).

### Parameters

The parameters of [`pcg`](/solvers/pcg/#parameters) and
[`fgmres`](/solvers/fgmres/#parameters) keep their meaning. With $k \ge 2$
columns these change or are added:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `b` | required | Right-hand sides, shape `(n, k)`. |
| `x0` | `None` | Initial guesses, same shape as `b`. |
| `tol`, `atol` | `1e-6`, `None` | One number, or a sequence of `k` numbers. |
| `maxiter` | `1000` | With `"block"`, block iterations per group. |
| `restart` | `20` | `fgmres` only. With `"block"`, block iterations per cycle at full width. |
| `callback` | `None` | Called with an array of `k` absolute residual norms after every iteration. |
| `method` | `"auto"` | `"block"`, `"pseudo"` or `"auto"`: `"block"` in single and double precision, else `"pseudo"`. |
| `block_size` | `None` | Largest group for `"block"`; `None` means 8. |
| `deflation` | `None` | `fgmres` only, for `"block"`: `"step"`, `"restart"` or `"rank"`; `None` means `"step"`. |

`block_size` and `deflation` raise `ValueError` with `method="pseudo"`.
The solvers return `(X, info)` with `X` of shape `(n, k)` and `info` an
integer array of length `k`. An exception raised for one column ends the
whole call.

<References :entries='["oleary-1980", "dubrulle-2001", "calandra-et-al-2013", "tichy-meurant-simonova-2025"]' />
