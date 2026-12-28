# Overview

SchurILU is a Python package for solving large sparse linear systems
$Ax = b$ with preconditioned Krylov methods. It provides incomplete LU
factorizations, Schur complement and multilevel preconditioners, a
sparse approximate inverse, Krylov solvers and graph orderings. The
interface uses NumPy arrays and SciPy sparse matrices; the work is done
by C++ kernels, or by an equivalent Python implementation when the
extension is not installed.

You can also compute [eigenpairs](/solvers/spectrum/) and work with
[kernel matrices](/guide/kernel-matrices/) too large to store in full.
Use local arrays on one machine or distribute rows across MPI processes.

## Who it is for

- **Users of iterative solvers** who need more control than SciPy's
  `spilu` offers: other ILU variants, drop rules, partial factorizations,
  multilevel methods, and solvers that keep the whole iteration in C++.
- **Researchers** who study incomplete factorizations and Schur
  complement methods and want readable reference implementations with
  documented conventions.
- **Students** who want to learn how these methods work. The
  [primer](/primer/) explains the ideas, and each method page gives the
  formulas, pseudocode and excerpts from the original papers.

## How the pieces fit

A preconditioned Krylov solve has three parts:

1. **A matrix.** Any SciPy sparse matrix or dense array. Optionally, an
   [ordering](/orderings/) permutes it first, which can improve the
   quality of an incomplete factorization.
2. **A preconditioner object** $M \approx A^{-1}$. A factorization such
   as [`ilut`](/methods/ilut/) returns an object whose `solve(b)` applies
   $M$ cheaply. (The [primer](/primer/preconditioning/) instead writes the
   preconditioner as $M \approx A$ and applies $M^{-1}$.)
3. **A Krylov solver.** [`fgmres`](/solvers/fgmres/) or
   [`pcg`](/solvers/pcg/) takes `A`, `b` and `M`. FGMRES applies $M$ on
   the right: it solves $AMy = b$ and returns $x = My$. A good $M$ makes
   $AM$ close to the identity, so the solver needs few iterations.

```text
A ──(ordering)──► factorization ──► M ──► fgmres(A, b, M=M) ──► x
```

The preconditioner objects share a small protocol: `solve(b)` applies
$M$, and all except `SuperLUResult` also accept `M(b)` and provide
`to_linear_operator()` for SciPy's solvers.
[`factor_nnz(M)`](/reference/api/#factor_nnz) counts the stored entries
of any of them.

### Partial factorizations and Schur complements

The feature that gives SchurILU its name is the partial factorization.
Order the unknowns so that a block $B$ comes first:

$$
A = \begin{pmatrix} B & F \\ E & C \end{pmatrix},
\qquad
S = C - E B^{-1} F .
$$

Eliminating $B$ leaves the Schur complement $S$, a smaller system on the
remaining unknowns. With `nB`, `ilu0`, `iluk` and `ilut` eliminate only
the leading `nB` unknowns and return an approximation of $S$.
`with_schur_solver` then combines the elimination with any solver you
choose for $S$, so you can compare interface solvers without
refactoring. The multilevel methods build on the same idea:
[ARMS](/methods/arms/) factors $S$ again recursively, and
[GeMSLR](/methods/gemslr/) corrects it with a low-rank update. The
[ddPQ](/orderings/ddpq/) ordering chooses a block $B$ that is easy to
factor. See [partial ILU](/methods/partial-ilu/) and the
[Schur complement primer](/primer/schur-complements/).

## A complete example

Factor a 3-D Laplacian with ILUT and solve with flexible GMRES:

```python
import numpy as np
import schurilu as si
from schurilu.utils import fd3d

A = fd3d(10, 10, 10)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = si.ilut(A, droptol=1e-3, lfil=20)
x, info = si.fgmres(A, b, M=M, tol=1e-10)

residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
print(f"info={info}, relative residual={residual:.1e}")
```

<!-- output -->
```text
info=0, relative residual=4.9e-11
```

The next example uses a partial factorization. On a 32 × 32 grid, one
column of grid points is the interface; ordering it last makes it the
trailing block. Partial ILU(0) eliminates the interior once, and two
preconditioners reuse that elimination with different solvers for the
32 × 32 Schur complement:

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
print(f"interior: {f.nB}  interface: {f.S.shape[0]}")

diagonal = f.with_schur_solver(diags(1 / f.S.diagonal()), p=p)
direct = f.with_schur_solver(splu(f.S.tocsc()), p=p)
for name, M in [("diagonal of S", diagonal), ("sparse LU of S", direct)]:
    history = []
    x, info = si.fgmres(A, b, M=M, restart=30, tol=1e-6, callback=history.append)
    print(f"{name:15s} iterations={len(history)}  info={info}")
```

<!-- output -->
```text
interior: 992  interface: 32
diagonal of S   iterations=37  info=0
sparse LU of S  iterations=29  info=0
```

Both preconditioners act in the original ordering because `p` is passed
to `with_schur_solver`. The better interface solver saves iterations; the
interior factors are computed only once.

## What is in the package

| Task | Functions | Pages |
| --- | --- | --- |
| Classical and threshold ILU | `ilu0`, `iluk`, `ilut`, `iluc`, `ilutp` | [ILU(0)](/methods/ilu0/), [ILU(k)](/methods/iluk/), [ILUT](/methods/ilut/), [ILUC](/methods/iluc/), [ILUTP](/methods/ilutp/) |
| Partial ILU and two-level solves | `nB`, `with_schur_solver`, `TwoLevel` | [Partial ILU](/methods/partial-ilu/) |
| Multilevel preconditioners | `arms`, `GeMSLR` | [ARMS](/methods/arms/), [GeMSLR](/methods/gemslr/) |
| Approximate inverse and SuperLU | `fsai0`, `superlu` | [FSAI(0)](/methods/fsai0/), [SuperLU](/methods/superlu/) |
| Krylov solvers | `fgmres`, `fgmrez`, `pcg`, `solve` | [FGMRES](/solvers/fgmres/), [CG](/solvers/pcg/), [several right-hand sides](/solvers/block/) |
| Eigenvalue estimates | `planczos`, `arnoldi` | [Eigenvalues](/solvers/eigenvalues/) |
| Orderings | `rcm`, `amd`, `nested_dissection`, `ddpq`, `reorder`, `permute` | [Orderings](/orderings/) |
| Graph partitioning | `multilevel_partition`, `spectral_kway`, k-way helpers | [Partitioning](/orderings/partitioning/) |
| Several CPU threads | `schurilu.parallel` | [Parallel](/guide/parallel/) |
| Kernels and test matrices | `use_backend`, `set_backend`, `fd3d`, `rlap2d` | [Kernels](/guide/backends/), [API](/reference/api/#utilities) |

ARMS, ILUTP, the threaded k-way partitioner behind
`schurilu.parallel.GeMSLR` and the EVSL, pEVSL and SchurCheb eigensolvers
are licensed LGPL-2.1-only; the rest of SchurILU is MIT. See [license](/reference/license/).

## How this documentation is organized

- **Guide** (this section) is the operating manual:
  [getting started](/guide/getting-started/),
  [kernels, data types and inputs](/guide/backends/),
  [using several CPU threads](/guide/parallel/), and
  [choosing a preconditioner](/guide/choosing-a-preconditioner/).
- **[Primer](/primer/)** is a short textbook: sparse systems and Krylov
  methods, preconditioning, incomplete factorizations, orderings, Schur
  complements and multilevel methods.
- **Method pages** cover one [preconditioner](/methods/),
  [solver](/solvers/) or [ordering](/orderings/) each: when to use it,
  how it works, what the literature says, and how to call it.
- **[API reference](/reference/api/)** lists every public function and
  class with its signature. The [bibliography](/reference/bibliography/)
  collects the cited works.
