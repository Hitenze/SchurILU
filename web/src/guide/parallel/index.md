# Using several CPU threads

The functions in `schurilu` run on one thread. The module
`schurilu.parallel` provides the same preconditioners on several CPU
threads: it runs the C++ kernels on the thread pool of
[PyTorch](https://pytorch.org). The preconditioners work with the usual
Krylov solvers, which then use the same threads.

::: info
`schurilu.parallel` needs SchurILU 0.3.0 or later.
:::

## Installation

The module needs Python 3.10 or later, the compiled extension and
PyTorch 2.10 or later. Install PyTorch first, then SchurILU with the
`parallel` extra:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "schurilu[parallel]"
```

From a clone of the repository, use `".[parallel]"` in the second line.

The first line installs PyTorch's CPU build, which is all SchurILU uses.
If you skip it, pip on Linux x86-64 downloads the much larger CUDA build.
If you already have PyTorch 2.10 or later, with or without GPU support,
pip keeps it.

`import schurilu` does not load PyTorch; only `import schurilu.parallel`
does.

## A first example

Import the module as `sip` and replace `si.ilut` by `sip.ilut`. The
solver call does not change:

<!-- no-run -->
```python
import numpy as np
import torch
import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d

torch.set_num_threads(4)
A = fd3d(24, 24, 24)
b = np.random.default_rng(0).standard_normal(A.shape[0])
M = sip.ilut(A, droptol=1e-2, lfil=10)
x, info = si.fgmres(A, b, M=M, tol=1e-8)
print(info, np.linalg.norm(b - A @ x) <= 1e-8 * np.linalg.norm(b))
```

```text
0 True
```

`torch.set_num_threads` sets the number of threads for the setup, the
solves with `M` and the solver. Use at most the number of physical cores:
sparse kernels are limited by memory bandwidth, which two hardware threads
on one core share. Small operations run on one thread, since starting the
others would take longer than the work.

## What runs in parallel

| Function | On several threads |
| --- | --- |
| `sip.ilu0`, `sip.iluk`, `sip.ilut` | Factorization and triangular solves, by level schedules and independent subtrees |
| `sip.fsai0` | Local factorizations and both sparse products |
| `sip.arms`, `sip.GeMSLR` | The work inside each level; `sip.GeMSLR` also partitions large graphs |
| `sip.prepare(factor)` | Solves with a factor you already have, such as one from `si.iluc` or `si.ilutp` |
| `sip.SpMV(A)` | Products with `A`, as `op @ b` or as the operator `A` of a solver without preconditioner |
| `si.pcg`, `si.fgmres`, `si.fgmrez` | Products with `A` and `M`, and vector operations on long vectors, when `M` or `A` is one of the objects above |
| `si.planczos` | Products with `A` if `A` is a `sip.SpMV`, and with `M` if `M` is one of the objects above; everything else on one thread |

The functions take the same parameters as those in `schurilu`, except
`backend`: the C++ kernels always run. The result `M` has `solve(b)`,
`M(b)` and `to_linear_operator()`, and `M.factor` is the ordinary result
object, for example an [`ILUResult`](/reference/api/#iluresult). Matrices
and right-hand sides can also be CPU tensors; `M.solve` returns a tensor
for a tensor.

## Orderings for parallel ILU

How much of an ILU can run in parallel depends on the order of the
unknowns. `sip.ilu0`, `sip.iluk` and `sip.ilut` take one of three
orderings:

| `ordering` | Factorization order |
| --- | --- |
| `"wavefront"` | The original order (default). |
| `"multicolor"` | A greedy coloring; unknowns of one color are independent in the pattern of `A`. |
| `"nd"` | [Nested dissection](/orderings/nested-dissection/), with `leaf_size=64`. |

`"multicolor"` and `"nd"` allow more parallel work but can change fill and
convergence:

<!-- no-run -->
```python
import numpy as np
import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d

A = fd3d(24, 24, 24)
b = np.random.default_rng(0).standard_normal(A.shape[0])
for ordering in ("wavefront", "multicolor", "nd"):
    M = sip.ilut(A, droptol=1e-2, lfil=10, ordering=ordering)
    history = []
    si.fgmres(A, b, M=M, tol=1e-8, restart=30, callback=history.append)
    print(f"{ordering:10s}  fill={si.factor_nnz(M.factor) / A.nnz:.2f}  "
          f"iterations={len(history)}")
```

```text
wavefront   fill=2.36  iterations=20
multicolor  fill=2.02  iterations=31
nd          fill=2.08  iterations=28
```

`M.p` is the ordering: `M.factor` factors `A[M.p][:, M.p]`. `M.solve`
takes and returns vectors in the original order, so you never permute
anything yourself. Time setup and solve on your own matrix to choose.

## Comparison with the serial functions

With the default ordering, the factors and `M.solve(b)` are the same as
those of the serial C++ functions, at any thread count. There are three
differences:

- **GeMSLR on large graphs.** From 16,384 vertices on, `sip.GeMSLR` uses
  its own threaded k-way partitioner. The hierarchy, and with it the
  factors and the iteration count, differs from that of `si.GeMSLR`. It
  does not depend on the thread count.
- **Long vectors.** With 65,536 or more unknowns, the solvers sum inner
  products in blocks, so the last bits of the solution can differ from
  the serial solver. They do not depend on the thread count.
- **Block FGMRES.** For [several right-hand sides](/solvers/block/), it
  uses PyTorch's dense kernels on two or more threads, and the last bits
  can change with the thread count.

To give `sip.GeMSLR` the hierarchy of `si.GeMSLR`, compute it once and
pass it:

<!-- no-run -->
```python
import numpy as np
import schurilu as si
import schurilu.parallel as sip
from schurilu.reordering import multilevel_partition_kway
from schurilu.utils import fd3d

A = fd3d(30, 30, 30)
b = np.random.default_rng(0).standard_normal(A.shape[0])
S = si.GeMSLR(A, nlev=3, k=4)
p, lev_ptr, _ = multilevel_partition_kway(A, nlev=3, k=4)
M = sip.GeMSLR(A, p=p, lev_ptr=lev_ptr)
print(np.array_equal(sip.GeMSLR(A, nlev=3, k=4).factor.p, S.p))
print(np.array_equal(M.factor.p, S.p), np.array_equal(M.solve(b), S.solve(b)))
```

```text
False
True True
```

## Good to know

- **Factors are read-only.** `M` reads the arrays of `M.factor` in place,
  so writing to them raises `ValueError`. Pass `readonly=False` to give
  `M` its own copy and keep `M.factor` writable. `sip.prepare(factor)`
  does the same to the arrays of `factor`.
- **Forked processes run serially.** PyTorch's threads do not survive
  `fork`, so `schurilu.parallel` uses one thread in a forked child. Import
  `schurilu` before the fork. For worker processes with threads, use
  `multiprocessing.get_context("spawn")`.
