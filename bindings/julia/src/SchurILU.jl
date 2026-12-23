"""
    SchurILU

Incomplete LU, ARMS and FSAI preconditioners, Krylov solvers and graph
orderings from SchurILU's C++ kernels, called through its C interface
(`libschurilu`). Results match the Python package's compiled backend bit for
bit.

The library is found at `ENV["SCHURILU_LIB"]` when SchurILU is precompiled,
or else at `build/capi/libschurilu` in the repository; build it with

    cmake -S bindings/c -B build/capi && cmake --build build/capi
"""
module SchurILU

using Libdl
using LinearAlgebra
using SparseArrays
import LinearAlgebra: ldiv!, mul!
import SparseArrays: nnz

export ilu0, iluk, ilut, iluc, ilutp, arms, fsai0, with_schur_solver
export AbstractPreconditioner, ILUFactor, ILUTPFactor, ARMSFactor, FSAIFactor, TwoLevel, KernelOperator
export lower, upper, inverse_pivots, schur_complement, lower_coupling, upper_coupling
export leading_block, column_permutation, pivots_replaced, column_swaps, nlevels
export fgmres, pcg
export rcm, amd, nested_dissection, ddpq, kway_partition, multilevel_partition_kway
export set_complex_contraction, has_itsol, SchurILUError

include("capi.jl")
include("operators.jl")
include("factors.jl")
include("krylov.jl")
include("ordering.jl")

function __init__()
    isfile(libschurilu) || error(
        "libschurilu not found at $libschurilu. Build it with `cmake -S bindings/c -B build/capi && " *
        "cmake --build build/capi`, or set ENV[\"SCHURILU_LIB\"] and precompile SchurILU again.")
    env = get(ENV, "SCHURILU_LIB", nothing)
    if env !== nothing && normpath(env) != libschurilu
        @warn "SCHURILU_LIB changed since SchurILU was precompiled; still using $libschurilu"
    end
    abi = ccall((:schurilu_abi_version, libschurilu), Int32, ())
    abi == ABI_VERSION || error("libschurilu has ABI version $abi; SchurILU.jl needs $ABI_VERSION")
    CALLBACK[] = @cfunction(_callback, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
    RELEASE[] = @cfunction(_release, Cvoid, (Ptr{Cvoid},))
    PROGRESS[] = @cfunction(_progress, Cvoid, (Ptr{Cvoid}, Cdouble))
    return nothing
end

end # module
