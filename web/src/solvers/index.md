# Krylov solvers

The linear solvers accept preconditioners directly and share conventions
for tolerances, return codes and callbacks. For spectral calculations,
choose between a short projection and a solver that checks eigenpairs
against the original problem.

| Function | Use it for | Returns |
| --- | --- | --- |
| [`fgmres`](/solvers/fgmres/) | General square systems; right preconditioning that may change from step to step | `(x, info)` |
| [`fgmrez`](/solvers/fgmres/#fgmrez) | The same, always in complex arithmetic | `(x, info)` |
| [`pcg`](/solvers/pcg/) | Hermitian positive definite systems with a Hermitian positive definite preconditioner | `(x, info)` |
| [`planczos`](/solvers/eigenvalues/#planczos) | Ritz values of a preconditioned Hermitian operator, e.g. to estimate its condition number | array |
| [`arnoldi`](/solvers/eigenvalues/#arnoldi) | Dominant eigenvalues and Schur vectors of any operator | `(V, H, m, iters)` |
| [`eigen.extreme`, `near` and `solve`](/solvers/spectrum/) | Hermitian extremes, shifts and intervals | Eigenpairs with diagnostics |
| [`eigen.eigs`](/solvers/spectrum/#general-matrices) | General square operator | Eigenpairs, Schur vectors and optional left vectors |

## Calling a solver

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A)
x, info = si.fgmres(A, b, M=M, tol=1e-8)
print(info, f"{np.linalg.norm(b - A @ x) / np.linalg.norm(b):.1e}")
```

<!-- output -->
```text
0 3.0e-09
```

The signatures are

```text
fgmres(A, b, x0=None, M=None, tol=1e-6, maxiter=1000, restart=20, atol=None,
       callback=None, *, method="auto", block_size=None, deflation=None,
       backend=None)
fgmrez(…same as fgmres…)
pcg(A, b, x0=None, M=None, tol=1e-6, maxiter=1000, atol=None,
    callback=None, *, method="auto", block_size=None, backend=None)
```

The third positional argument is the initial guess `x0` and the fourth is
`M`: `fgmres(A, b, M)` passes `M` as the initial guess and fails. Pass
everything after `b` by keyword. `method`, `block_size` and `deflation`
matter only for [several right-hand sides](/solvers/block/).

### Choosing the solver by name

`solve` calls one of the three solvers by its name, for example when the
name comes from a configuration file. The options and the result are those
of the direct call:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilu0(A)
x, info = si.solve(A, b, M=M, solver="pcg", tol=1e-8)
y, _ = si.pcg(A, b, M=M, tol=1e-8)
print(info, np.array_equal(x, y))
try:
    si.solve(A, b, M=M, solver="pcg", restart=30)
except TypeError as exc:
    print(exc)
```

<!-- output -->
```text
0 True
solver "pcg" has no option 'restart'
```

`solve` never chooses the solver itself, and it rejects options that the
named solver does not have.

## Operators and preconditioners

`A` can be a SciPy sparse matrix, a dense array, a SciPy
`LinearOperator` or a Python callable `v ↦ A v`.

`M` is the action of the inverse of the preconditioner: the solver
computes $z = M^{-1} v$ by calling it. SchurILU looks for, in order:

1. a `solve` method — every factor object of this package
   ([`ILUResult`](/reference/api/#iluresult),
   [`ARMSResult`](/reference/api/#armsresult),
   [`GeMSLR`](/reference/api/#gemslr), …);
2. a `matvec` method — a SciPy `LinearOperator`;
3. a callable;
4. matrix multiplication — a sparse or dense matrix is *multiplied*, so it
   must be an approximate inverse, not an approximation of $A$.

`M=None` means no preconditioning. In the example below, the ILU object,
a callable and a `LinearOperator` that wrap it give the same iterations;
`None` and the sparse FSAI(0) matrix are shown for comparison:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-2, lfil=10)
G = si.fsai0(A).L
preconditioners = {
    "None": None,
    "ILUResult": M,
    "callable": lambda v: M.solve(v),
    "LinearOperator": M.to_linear_operator(),
    "sparse matrix": G.T @ G,
}
for name, P in preconditioners.items():
    history = []
    x, info = si.fgmres(A, b, M=P, tol=1e-8, restart=30, callback=history.append)
    print(f"{name:15s} info={info}  iterations={len(history)}")
```

<!-- output -->
```text
None            info=0  iterations=103
ILUResult       info=0  iterations=18
callable        info=0  iterations=18
LinearOperator  info=0  iterations=18
sparse matrix   info=0  iterations=46
```

The sparse matrix here is the explicit approximate inverse $G^T G$ of
[FSAI(0)](/methods/fsai0/). For several right-hand sides, an operator can
also [take a block of vectors](/solvers/block/#operators-that-take-several-vectors)
in one call.

### Keeping the iteration in C++

When the solver runs in C++, it applies a sparse or dense `A` and `M` in
compiled code. A factor object whose `backend` is `"cpp"` is also applied
in compiled code: this holds for ILU, ILUTP, FSAI(0), two-level, ARMS and
GeMSLR objects. A callable, a `LinearOperator` or a
[`superlu`](/methods/superlu/) factor calls back into Python at every
application. To keep the whole iteration in C++, pass the sparse matrix
and the factor object themselves, not wrappers. The solver's backend is
chosen per call and need not match the factor's; see
[kernels](/guide/backends/).

## Stopping test

A solve succeeds when the recomputed residual satisfies

$$
\lVert b - A x \rVert_2 \le \max(\texttt{atol},\ \texttt{tol} \cdot \lVert b \rVert_2).
$$

The test uses $\lVert b \rVert$, not the initial residual, so the target
does not depend on `x0`, the initial guess (zero when omitted). The
default `atol=None` means zero; with a zero right-hand side only `atol`
applies. Inside an iteration the solvers
watch a cheap residual estimate, and they confirm convergence with the
true residual $b - Ax$ before returning. `maxiter` counts iterations (for
FGMRES, inner iterations across all restarts). FGMRES alone also takes
`restart`, the number of steps per cycle (default 20); see
[FGMRES](/solvers/fgmres/).

## Return codes

| `info` | Meaning |
| --- | --- |
| `0` | Converged: the test above holds for the returned `x`. |
| `k > 0` | Not converged after `k` iterations; `x` is the last iterate. With `maxiter=0` and a residual above the tolerance, `info` is 1. |
| `-k` | PCG only: breakdown at iteration `k`, because $(r, z)$ or $(p, Ap)$ was not positive or not finite. `A` or `M` is not positive definite. |

A preconditioner or operator that returns NaN or Inf raises `ValueError`.

## Callbacks

`callback(norm)` is called once per iteration with an absolute residual
norm, so `len(history)` is the number of iterations. FGMRES reports its
least-squares estimate inside a restart cycle and the true residual at
the end of each cycle; PCG reports the norm of its updated residual (the
true residual when it confirms convergence). For
relative values, divide by $\lVert b \rVert$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0])
history = []
x, info = si.fgmres(A, b, tol=1e-8, restart=10, maxiter=50, callback=history.append)
print(info, len(history))
relative = np.array(history) / np.linalg.norm(b)
print(" ".join(f"{r:.1e}" for r in relative[9::10]))
print(f"{np.linalg.norm(b - A @ x) / np.linalg.norm(b):.1e}")
```

<!-- output -->
```text
50 50
2.5e-02 4.9e-03 1.5e-03 5.9e-04 2.4e-04
2.4e-04
```

Without a preconditioner and with a short restart, 50 iterations are not
enough: `info` is 50, and the last callback value (a true residual, since
50 is a multiple of `restart`) matches the residual of the returned `x`.

## Working precision

| Solver | Working type |
| --- | --- |
| `fgmres` | From `b` and `x0`, at least `float32`. Complex when `A`, `M` or `x0` has a complex dtype. |
| `fgmrez` | At least `complex128`. |
| `pcg` | From `b`, `A`, `M` and `x0`, at least `float32`. |

`fgmres` ignores the precision of `A`: a `float32` right-hand side gives a
single-precision solve even with a double-precision matrix. For a
tolerance below single-precision roundoff, pass a `float64` `b`.

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(20, 20, 20)
b = np.random.default_rng(0).standard_normal(A.shape[0], dtype=np.float32)
x, info = si.fgmres(A, b, tol=1e-5, restart=30)
y, flag = si.pcg(A, b, tol=1e-5)
z, code = si.fgmrez(A, b, tol=1e-5, restart=30)
print(x.dtype, y.dtype, z.dtype)
```

<!-- output -->
```text
float32 float64 complex128
```

A callable has no dtype. If a callable `A` or `M` returns complex values
in a real `fgmres` solve, the solver raises `TypeError`; use
[`fgmrez`](/solvers/fgmres/#fgmrez).

## Right-hand sides

`b` and `x0` may be vectors or single columns of shape `(n, 1)`; the
solution is then a vector of shape `(n,)`. Flatten a column `b` before
computing `b - A @ x`.

For `b` of shape `(n, k)` with $k \ge 2$ the solvers return `X` of the same
shape and an array `info` with one code per column. By default they search
one Krylov space for all columns, which takes fewer iterations than
separate solves; see [several right-hand sides](/solvers/block/).

## From the literature

The convention that `M` is an operation, not a matrix, is the one of
flexible Krylov methods:

> However, in some cases, no matrix M is available. Instead, the operation
> M⁻¹x is the result of some unspecified computation, possibly another
> iterative process.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §9.4, p. 287

Chapters 6 and 9 of the same book cover the Krylov methods and their
preconditioned forms used here.

<References :entries='["saad-2003"]' />
