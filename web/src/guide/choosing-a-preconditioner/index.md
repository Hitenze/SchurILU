# Choosing a preconditioner

No preconditioner is best for every matrix. This page gives a starting
point based on what you know about your problem, a recipe for tuning
it, and an example that compares several methods on one matrix. Treat
the recommendations as first guesses to measure, not rules.

## Start here

| If your problem… | Try first | Starting parameters | Why |
| --- | --- | --- | --- |
| is a general sparse matrix and you have no other information | [`ilut`](/methods/ilut/) | `droptol=1e-2`, `lfil=10`; then `1e-3`, `20` | Numerical dropping adapts the pattern to the values. Two parameters trade memory for iterations. |
| is diagonally dominant, or you need the cheapest setup | [`ilu0`](/methods/ilu0/) | none; `modified=True` for MILU | No fill beyond the pattern of `A`; memory equals `nnz(A)`. |
| needs memory known before the factorization | [`iluk`](/methods/iluk/) | `lfil=1`, then `2` | The pattern depends only on the structure of `A`. |
| is Hermitian positive definite and you want CG | [`fsai0`](/methods/fsai0/) with [`pcg`](/solvers/pcg/) | `repair=False` | PCG needs a Hermitian positive definite preconditioner; FSAI(0) is one by construction and is applied by two sparse products. |
| has zero or small diagonal entries, or `n_pivot_replaced > 0` | [`ilutp`](/methods/ilutp/), or [`ddpq`](/orderings/ddpq/) then partial ILU | `permtol=0.1` (default); larger values swap more often | Column pivoting or a diagonal-dominance ordering avoids tiny pivots. |
| makes ILUT need too much fill | [`arms`](/methods/arms/) or [`GeMSLR`](/methods/gemslr/) | defaults: `arms(A)`, `GeMSLR(A)` | Multilevel methods factor an easy block and recurse on the rest. |
| has structure suited to domain decomposition | [`GeMSLR`](/methods/gemslr/) | `nlev=2`, `k=4`, `rank_k=5` (defaults) | Interior blocks are independent; low-rank corrections handle the Schur complement. |
| has an interface you want to solve in different ways | [partial ILU](/methods/partial-ilu/) with `nB` and `with_schur_solver` | the same parameters as the full factorization | One elimination of the interior is reused with any Schur complement solver. |
| must fit a tight memory budget | `ilu0`, `iluk(lfil=1)`, `ilut` with small `lfil`, or `fsai0` | `lfil` of 5 to 10 | Fill ratio near 1 or below. FSAI(0) stores only a lower triangle. |
| is moderately sized and you can afford near-direct accuracy | [`superlu`](/methods/superlu/) | `droptol=1e-4` (default); `0` for complete LU | Few iterations, at the cost of SuperLU fill. `solve` accepts many right-hand sides at once. |
| is complex | any ILU with [`fgmres`](/solvers/fgmres/) | as for real matrices | Use `fgmrez` when a real system has a complex preconditioner. |

Some practical notes:

- **Symmetry and PCG.** Threshold dropping (ILUT, ILUC, ILUTP, ARMS)
  does not preserve symmetry in general, so use those with FGMRES. PCG
  needs a Hermitian positive definite preconditioner. `fsai0` is one by
  construction; ILU(0) and ILU(k) of a symmetric matrix can be tried with
  `pcg` if you check `info`.
- **Parallelism.** SchurILU runs each kernel on one thread, and
  [`schurilu.parallel`](/guide/parallel/) runs the C++ kernels on several
  CPU threads. GeMSLR (independent interior blocks) and FSAI(0) (applied by
  sparse products only) have structure suited to parallel computing; for
  ILU, the [ordering](/guide/parallel/#orderings-for-parallel-ilu) decides
  how much can run at once. The C++ kernels release Python's global
  interpreter lock, so you can also run independent problems in separate
  Python threads.
- **Licenses.** `ilutp`, `arms` and the threaded k-way partitioner behind
  `schurilu.parallel.GeMSLR` are LGPL-2.1-only; the other
  preconditioners are MIT. See [license](/reference/license/).

## Comparing methods on one matrix

`rlap2d(nx, ny, epsilon, theta)` builds a rotated anisotropic diffusion
operator: diffusion is `epsilon` times weaker in one direction, rotated
by the angle `theta`. With `epsilon=0.01` it is a harder test than the
plain Laplacian. The script below builds four ILU preconditioners and
reports their fill ratio and the FGMRES(30) iterations to reach a
relative residual of $10^{-8}$:

```python
import numpy as np
import schurilu as si
from schurilu.utils import rlap2d

A = rlap2d(64, 64, 0.01, np.pi / 6)
b = np.random.default_rng(0).standard_normal(A.shape[0])
candidates = {
    "none": lambda: None,
    "ilu0": lambda: si.ilu0(A),
    "iluk(2)": lambda: si.iluk(A, lfil=2),
    "ilut(1e-2, 10)": lambda: si.ilut(A, droptol=1e-2, lfil=10),
    "iluc(1e-2, 10)": lambda: si.iluc(A, droptol=1e-2, lfil=10),
}
print(f"n={A.shape[0]}  nnz={A.nnz}")
for name, build in candidates.items():
    M = build()
    history = []
    x, info = si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    fill = 0.0 if M is None else si.factor_nnz(M) / A.nnz
    print(f"{name:15s} fill={fill:4.2f}  iterations={len(history):3d}  info={info}")
```

<!-- output -->
```text
n=4096  nnz=36100
none            fill=0.00  iterations=663  info=0
ilu0            fill=1.00  iterations=113  info=0
iluk(2)         fill=1.86  iterations= 43  info=0
ilut(1e-2, 10)  fill=2.25  iterations= 13  info=0
iluc(1e-2, 10)  fill=2.04  iterations= 14  info=0
```

ILU(2) and ILUT store about twice as many entries as `A`, but ILUT
needs 13 iterations where ILU(2) needs 43. Level-based fill chooses the
pattern from the structure of `A` alone, while ILUT keeps the entries
that are large; that matters when, as here, the coefficients of the
stencil differ by orders of magnitude. Crout ILU behaves like ILUT. On
the plain Laplacian `fd3d` the differences are much smaller, so measure
on your own matrices.

## A tuning recipe

1. **Measure a baseline.** Factor with ILUT at `droptol=1e-2, lfil=10`,
   then record the fill ratio `si.factor_nnz(M) / A.nnz` and the
   iteration count, for example `len(history)` from a `callback`.
2. **Try an ordering.** Reordering is cheap and can change the quality
   of an incomplete factorization a lot; see [below](#ordering-first).
3. **Check the pivots.** `M.n_pivot_replaced` and the `RuntimeWarning`
   tell you whether tiny pivots were replaced. A handful is often
   harmless; many suggest [`ilutp`](/methods/ilutp/), a
   [ddPQ](/orderings/ddpq/) ordering, or [ARMS](/methods/arms/). A warning
   that the triangular solves overflow points to an
   [unstable factorization](/primer/incomplete-factorizations/#stability).
4. **Sweep the parameters.** Lower `droptol` by factors of ten and raise
   `lfil` with it (for example 10, 20, 40). Stop when the fill grows
   faster than the iterations fall: setup time and memory grow with fill,
   and every iteration applies the factors once. The
   [ILUT page](/methods/ilut/#usage) shows such a sweep.
5. **Adjust the Krylov solver.** If FGMRES stalls at each restart, a
   larger `restart` (30 to 50) may help, at the cost of storing more
   basis vectors.
6. **Go multilevel.** If ILUT cannot reach an acceptable iteration count
   within your memory budget, try [ARMS](/methods/arms/) or
   [GeMSLR](/methods/gemslr/).

### Ordering first

Orderings designed for sparse direct solvers do not always help an
incomplete factorization; see [From the literature](#from-the-literature).
To test an ordering, factor `permute(A, p)` (that is, `A[p][:, p]`),
solve with the permuted right-hand side `b[p]`, and scatter the result
back with `x[p] = y`:

```python
import numpy as np
import schurilu as si
from schurilu.utils import rlap2d

A = rlap2d(64, 64, 0.01, np.pi / 6)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for order in ("natural", "rcm", "amd", "nd"):
    p = np.arange(A.shape[0]) if order == "natural" else si.reorder(A, order)
    B = si.permute(A, p)
    row = []
    for M in (si.ilu0(B), si.ilut(B, droptol=1e-2, lfil=10)):
        history = []
        y, info = si.fgmres(B, b[p], M=M, tol=1e-8, restart=30,
                            callback=history.append)
        row.append(f"fill={si.factor_nnz(M) / A.nnz:4.2f} iterations={len(history):3d}")
    print(f"{order:8s} ILU(0): {row[0]}   ILUT: {row[1]}")

x = np.empty_like(y)
x[p] = y
residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
print(f"residual of the original system: {residual:.0e}")
```

<!-- output -->
```text
natural  ILU(0): fill=1.00 iterations=113   ILUT: fill=2.25 iterations= 13
rcm      ILU(0): fill=1.00 iterations= 14   ILUT: fill=0.86 iterations= 13
amd      ILU(0): fill=1.00 iterations=147   ILUT: fill=1.74 iterations= 35
nd       ILU(0): fill=1.00 iterations=141   ILUT: fill=1.75 iterations= 35
residual of the original system: 8e-09
```

Here the fill-reducing orderings AMD and nested dissection make both
factorizations worse, while RCM helps, as the literature reports. The
size of the RCM gain is specific to this matrix: SciPy's RCM (which the
Python backend uses) can start the sweep at a different corner of the
grid from SchurILU's C++ RCM. Both orderings have the same bandwidth,
yet ILU(0) then needs about 97 iterations instead of 14, a sign that
the direction of the sweep matters on an anisotropic problem.
Compare orderings on your own matrix and reuse the winner.

## From the literature

Saad's book summarizes the experience with orderings for low-fill
incomplete factorizations:

> If ILU(0), or some low-fill, incomplete factorization is being used,
> then it is often reported that it is generally not a good idea to
> reorder the matrix. Among candidate permutations that can be applied,
> the RCM is the most likely to yield an improvement.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), §10.6.1, p. 350

Its notes to the chapter give a rule of thumb:

> A rule of thumb is that the reversed Cuthill-McKee ordering does quite
> well on average.
>
> — [Saad (2003)](/reference/bibliography/#saad-2003), ch. 10, Notes and References, p. 368

<References :entries='["saad-2003"]' />
