# SchurILU.jl

Julia interface to SchurILU's C++ kernels: ILU0, ILU(k), ILUT, ILUC, ILUTP,
ARMS and FSAI(0) preconditioners, two-level Schur preconditioners, FGMRES and
PCG, and graph orderings. It calls the kernels through `libschurilu` (the C
interface in `bindings/c`), so results match the Python package bit for bit
and run at the speed of the C++ code.

```sh
cmake -S bindings/c -B build/capi && cmake --build build/capi
julia --project=bindings/julia -e 'using Pkg; Pkg.test()'
```

```julia
using SchurILU, SparseArrays, LinearAlgebra

P = ilut(A; droptol = 1e-3, lfil = 20)
x, info = fgmres(A, b; M = P, tol = 1e-10)
ldiv!(y, P, r)          # no allocation
```

Set `ENV["SCHURILU_LIB"]` before precompiling to use a library elsewhere.
