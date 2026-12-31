# SuperLU

`superlu` wraps SciPy's interface to the SuperLU library: an incomplete
LU factorization with threshold dropping and row pivoting
(`scipy.sparse.linalg.spilu`), or a complete sparse LU factorization
(`splu`) when `droptol` is zero. Before factoring, it applies a SchurILU
fill-reducing ordering to rows and columns. Use it as a robust reference,
as a direct solver for small Schur complements, or as an ILU with
pivoting.

[API reference](/reference/api/#superlu) ·
[`SuperLUResult`](/reference/api/#superluresult)

| Property | Value |
| --- | --- |
| Matrices | Square, real or complex |
| Fill control | `droptol` and `fill_factor`, passed to `spilu`; `droptol=0` gives complete LU |
| Pivoting | SuperLU's row pivoting, with threshold `diag_pivot_thresh` |
| Ordering | `"nd"` (default), `"amd"`, `"rcm"` or `"natural"`, applied symmetrically; or an explicit `perm` |
| Partial factorization | No |
| Kernels | SciPy (`spilu`, `splu`); no `backend` argument |
| License | MIT for the wrapper; SuperLU itself ships with SciPy |

## When to use it

- **Reference.** With `droptol=0`, `superlu` is a sparse direct solver.
  Use it to check what a perfect preconditioner would do, or to measure
  how much fill an exact factorization needs compared with an ILU.
- **Schur complement solver.** A two-level method often leaves a small
  Schur complement that is cheap to factor exactly. Pass
  `superlu(f.S, droptol=0)` to
  [`with_schur_solver`](/methods/partial-ilu/#two-level-solve). The armsC
  variant of [ARMS](/methods/arms/) uses incomplete SuperLU on its last
  level by default.
- **Pivoting ILU.** SuperLU's incomplete factorization uses partial
  pivoting by rows, an option when the SchurILU factorizations without
  pivoting run into small pivots.

The factors live in SciPy. A SchurILU Krylov solver running in C++ calls
back into Python for each application, which costs more per iteration
than a SchurILU factor; see [kernels](/guide/backends/).

## How it works

`superlu` computes a permutation $p$ (new to old) with the requested
[ordering](/orderings/), forms $B = A(p, p)$ in CSC format, and hands it to
SuperLU with SuperLU's own column ordering turned off
(`permc_spec="NATURAL"`), so that the SchurILU ordering is the one used:

```text
p ← reorder(A, ordering), or perm if given
B ← A(p, p)                         # duplicates summed, explicit zeros removed
if droptol is 0 or None:  lu ← splu(R B)                       # complete LU, R scales the rows
else:                     lu ← spilu(B, drop_tol, fill_factor)  # incomplete LU, R = I
solve(b):  y ← lu.solve(R b(p));  x(p) ← y
```

SuperLU factors $P_r R B = L U$, where $P_r$ is a row permutation from
partial pivoting. `diag_pivot_thresh` is, in SciPy's words, the
threshold used for a diagonal entry to be an acceptable pivot. In the
incomplete case, `drop_tol` is the drop tolerance and `fill_factor` an
upper bound on the fill ratio. SuperLU options that `superlu` does not
pass (such as SciPy's `drop_rule` and the expert `options`) keep SciPy's
defaults.

### Row scaling

Partial pivoting compares the entries of a column, which come from
different rows. If the rows have very different units, it picks rows by
their units and the solution loses accuracy. Before a complete LU,
`superlu` therefore multiplies each row by the power of two that brings its
largest entry into $[0.5, 1)$, if the smallest of these row maxima is below
$0.1$ times the largest, as in SuperLU's expert driver `dgssvx`. The scaled
rows still differ by a factor of up to 2, so the diagonal entry stays the
pivot if it is at least half of the largest candidate
(`diag_pivot_thresh=0.5`, unless you pass your own).

The rows stay as they are, and the factors are those of `splu`, if

- the row maxima are within a factor of 10 of each other,
- each diagonal entry is the largest in its column, as in many
  discretized diffusion problems: the pivots are good without scaling, and
  scaled rows would bring more fill, or
- an entry would underflow.

If the columns have different units, the largest entries of the rows are in
the large columns, and scaling the rows can also move pivots off the diagonal
and bring more fill. Pass `scale=False` if the units of the rows are
comparable.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

rng = np.random.default_rng(0)
x, d = rng.standard_normal(900), 10.0 ** rng.uniform(-4, 4, 900)
A = fd3d(30, 30).multiply(d[:, None]).tocsr()     # each row in its own unit
for scale in (True, False):
    M = si.superlu(A, droptol=0, scale=scale)
    r = np.abs(A @ x - A @ M.solve(A @ x)) / (abs(A) @ np.abs(x))
    print(f"scale={scale!s:6} fill={si.factor_nnz(M) / A.nnz:5.2f}  residual={r.max():.0e}")
```

<!-- output -->
```text
scale=True   fill= 5.16  residual=7e-16
scale=False  fill=14.65  residual=1e-12
```

Incomplete LU does not scale the rows. If their units differ much, scale $A$
and $b$ first: SuperLU can otherwise find the matrix singular.

Before factoring, `superlu` rejects matrices that are singular by
structure: an empty row or column, or a zero diagonal together with
structural rank below $n$, raises `RuntimeError`.

## From the literature

SuperLU's complete factorization, the supernodal LU with partial
pivoting, is described by
[Demmel et al. (1999)](/reference/bibliography/#demmel-et-al-1999). The
incomplete factorization that `spilu` calls, with its threshold dropping
and fill bound, is described by
[Li and Shao (2011)](/reference/bibliography/#li-shao-2011). See those
papers and the SuperLU documentation for the details of the pivoting and
dropping rules, which SchurILU does not reimplement.

## Usage

Sweep the drop tolerance on a 3-D Laplacian, and raise the fill bound for
the smallest tolerance:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for droptol, fill_factor in [(1e-2, 20), (1e-3, 20), (1e-4, 20), (1e-4, 40), (0, 20)]:
    M = si.superlu(A, droptol=droptol, fill_factor=fill_factor)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = si.factor_nnz(M) / A.nnz
    print(f"droptol={droptol:g}  fill_factor={fill_factor}  fill={fill:.2f}  "
          f"iterations={len(history)}")
```

<!-- output -->
```text
droptol=0.01  fill_factor=20  fill=4.01  iterations=15
droptol=0.001  fill_factor=20  fill=9.81  iterations=7
droptol=0.0001  fill_factor=20  fill=16.85  iterations=12
droptol=0.0001  fill_factor=40  fill=17.02  iterations=4
droptol=0  fill_factor=20  fill=28.07  iterations=1
```

With `droptol=0` the factorization is exact and FGMRES converges in one
iteration, at a fill ratio of 28. Note the third and fourth lines:
raising `fill_factor` from 20 to 40 hardly changes the final fill (16.85
against 17.02) but brings the iterations from 12 down to 4: the bound
changed which entries were kept, although the fill ratio by this count
stayed below 20. If a smaller tolerance makes the preconditioner worse, try a
larger `fill_factor`.

The ordering matters most for the complete factorization:

```python
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
for ordering in ("natural", "rcm", "amd", "nd"):
    M = si.superlu(A, droptol=0, ordering=ordering)
    print(f"{ordering:7}  fill={si.factor_nnz(M) / A.nnz:.2f}")
```

<!-- output -->
```text
natural  fill=113.87
rcm      fill=67.20
amd      fill=30.19
nd       fill=28.07
```

The result is a [`SuperLUResult`](/reference/api/#superluresult). It has
`solve(b)` for `b` of shape `(n,)` or `(n, k)` (also complex `b` with real
factors), `matvec` and `@` as aliases, and the attributes `lu` (the SciPy
`SuperLU` object), `perm`, `n`, `dtype` and `nnz`. It has no `__call__`
and no `to_linear_operator`: SchurILU's solvers and `with_schur_solver`
use its `solve` method directly, and for SciPy solvers you wrap it in a
`LinearOperator`:

```python
import numpy as np
import schurilu as si
from scipy.sparse.linalg import LinearOperator, gmres
from schurilu.utils import fd3d

A = fd3d(32, 32)
b = np.random.default_rng(0).standard_normal(A.shape[0])
interface = np.arange(A.shape[0]) % 32 == 16
p = np.argsort(interface, kind="stable")
f = si.ilu0(si.permute(A, p), nB=np.count_nonzero(~interface))
M = f.with_schur_solver(si.superlu(f.S, droptol=0), p=p)
history = []
x, info = si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
print(f"two-level, SuperLU on S: iterations={len(history)}  info={info}")

S = si.superlu(A, droptol=1e-3)
op = LinearOperator(A.shape, matvec=S.solve, dtype=S.dtype)
x, info = gmres(A, b, M=op)
print(f"SciPy GMRES: info={info}  "
      f"converged={np.linalg.norm(b - A @ x) <= 1e-5 * np.linalg.norm(b)}")
```

<!-- output -->
```text
two-level, SuperLU on S: iterations=29  info=0
SciPy GMRES: info=0  converged=True
```

The first line repeats the
[two-level example](/methods/partial-ilu/#compare-two-schur-complement-solvers)
with `superlu` in place of SciPy's `splu`, with the same 29 iterations.
`factor_nnz` counts the entries of $L$ and $U$ with each pivot once.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `droptol` | `1e-4` | Drop tolerance passed to `spilu` as `drop_tol`. `0` or `None` computes the complete LU with `splu`. |
| `fill_factor` | `20.0` | Upper bound on the fill ratio, passed to `spilu`; at least 1. SciPy's own default is 10. Not used for complete LU. |
| `ordering` | `"nd"` | Symmetric ordering: `"nd"` (or `"nested_dissection"`), `"amd"`, `"rcm"` or `"natural"`. |
| `perm` | `None` | Explicit new-to-old permutation; overrides `ordering`. |
| `diag_pivot_thresh` | `None` | SuperLU's threshold for accepting the diagonal as pivot; `None` keeps SciPy's default, or uses 0.5 if the rows are scaled. |
| `scale` | `True` | Scale the rows before the complete LU if their sizes differ much; see [row scaling](#row-scaling). Not used for incomplete LU. |
| `check_finite` | `True` | Check `A` for NaN and Inf; see [skipping the checks](/guide/backends/#skipping-the-checks). |

`float32`, `float64`, `complex64` and `complex128` matrices keep their
type; other types are converted to `float64`, or `complex128` if complex.

<References :entries='["demmel-et-al-1999", "li-shao-2011"]' />
