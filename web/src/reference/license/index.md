# License

SchurILU is distributed under two licenses.

| Component | License |
| --- | --- |
| [ARMS](/methods/arms/) and [ILUTP](/methods/ilutp/) | [LGPL-2.1-only](https://github.com/Hitenze/SchurILU/blob/main/LICENSE.LGPL-2.1-only) |
| Threaded k-way partitioner (`src/cpp/parallel_partition.hpp`) | LGPL-2.1-only, as in [ParGeMSLR](https://github.com/Hitenze/pargemslr) |
| [EVSL, pEVSL and SchurCheb](/solvers/spectrum/), their numerical kernels and the associated tests | LGPL-2.1-only |
| Everything else, including shared utilities | [MIT](https://github.com/Hitenze/SchurILU/blob/main/LICENSE) |
| This documentation (`web/`) | MIT, like every file not listed below |

## ARMS and ILUTP

ARMS and ILUTP were implemented independently in Python and C++ from the
published algorithms. To respect Yousef Saad's preference that
implementations of the same algorithm share a license, both use
LGPL-2.1-only, matching
[ITSOL 2.0](https://www-users.cse.umn.edu/~saad/software/ITSOL/COPYRIGHT.html).
These files are covered:

```text
src/schurilu/preconditioners/arms.py
src/schurilu/preconditioners/_armsc.py
src/schurilu/preconditioners/_arms_superlu.py
src/schurilu/preconditioners/ilutp.py
src/cpp/arms.hpp
src/cpp/arms_solve.hpp
src/cpp/bind_arms.cpp
src/cpp/bind_ilutp.hpp
src/cpp/ilutp.hpp
```

## Eigensolvers

SchurILU's EVSL, pEVSL and SchurCheb implementations use LGPL-2.1-only.
This covers both native source files below and the Python files marked
`SPDX-License-Identifier: LGPL-2.1-only` in the listed directories.

```text
src/schurilu/eigen/
src/cpp/bind_eigen.cpp
src/cpp/eigen_kernels.hpp
tests/eigen/
tests_mpi/
```

## Compiled extension

The compiled extension `schurilu._core` contains ARMS, ILUTP, the
threaded k-way partitioner and eigenvalue kernels. Its C++ sources and CMake build file ship with
the package in `schurilu/_native_src`, and the source distribution contains
the Python modules, C++ sources and build configuration of the same release.

## Third-party components

The optional PTSS adapters use a separately installed package. PTSS,
HiGP and H2Pack libraries are distributed separately under their own
terms. For academic attribution see the
[kernel references](/reference/bibliography/#kernel-matrices).

The extension also includes [nanobind](https://github.com/wjakob/nanobind)
(BSD-3-Clause) and [robin-map](https://github.com/Tessil/robin-map) (MIT).
The reference software for ARMS and ILUTP is distributed separately:
[ITSOL 2.0](https://www-users.cse.umn.edu/~saad/software/ITSOL/COPYRIGHT.html)
(LGPL-2.1-only),
[SPARSKIT2](https://www-users.cse.umn.edu/~saad/software/SPARSKIT/README)
(LGPL-2.1-or-later) and Saad's
[MATLAB teaching suite](https://www-users.cse.umn.edu/~saad/software/)
(armsC). See
[NOTICE](https://github.com/Hitenze/SchurILU/blob/main/NOTICE).

## Literature excerpts

Method pages quote short passages from the works in the
[bibliography](/reference/bibliography/) to explain and attribute the
algorithms. The quoted text remains the work of its authors and
publishers; each excerpt names its source, section and page.
