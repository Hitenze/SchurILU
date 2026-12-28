---
layout: home
title: Incomplete LU and Schur complement preconditioners
hero:
  name: SchurILU
  text: Incomplete LU and Schur complement preconditioners
  tagline: Solve sparse systems, compute eigenpairs and apply kernel matrices from NumPy and SciPy, on one core, several threads or MPI processes.
  image:
    src: /logo.svg
    alt: Lower and upper triangular factors with a trailing Schur complement block
  actions:
    - theme: brand
      text: Get started
      link: /guide/getting-started/
    - theme: alt
      text: Read the primer
      link: /primer/
    - theme: alt
      text: Choose a preconditioner
      link: /guide/choosing-a-preconditioner/
features:
  - title: Classical and threshold ILU
    details: ILU(0), ILU(k), ILUT, Crout ILU and ILUTP with modified variants, row scaling options and pivot monitoring.
    link: /methods/
  - title: Schur complements and multilevel methods
    details: Partial factorizations expose the Schur complement and couplings. Swap the interface solver, or recurse with ARMS and GeMSLR.
    link: /methods/partial-ilu/
  - title: Krylov solvers
    details: Flexible GMRES and preconditioned CG, for one or several right-hand sides, keep the iteration and the preconditioner in C++, plus Lanczos and Arnoldi eigenvalue estimates.
    link: /solvers/
  - title: Orderings and partitioning
    details: RCM, approximate minimum degree, nested dissection, ddPQ for diagonal dominance, and multilevel k-way graph partitioning.
    link: /orderings/
  - title: Eigenpairs and spectral intervals
    details: Compute extreme eigenpairs, search around a shift, slice a spectrum and extract left and right vectors of general matrices.
    link: /solvers/spectrum/
  - title: Kernel matrices
    details: Apply a covariance in tiles, compress it with H² or HSS, build preconditioners and fit Gaussian processes.
    link: /guide/kernel-matrices/
---

## A small example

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

`info == 0` means FGMRES converged. The [getting started](/guide/getting-started/)
guide covers installation and the main objects, and the
[primer](/primer/) explains the ideas behind each method.
