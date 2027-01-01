# Factorizations: ILU0, ILU(k), ILUT, ILUC, ILUTP, ARMS, FSAI0 and two-level
# Schur preconditioners.

# schurilu_factor_info
struct FactorInfo
    kind::Int32
    dtype::Int32
    n::Int64
    nb::Int64
    nnz::Int64
    pivots_replaced::Int64
    first_pivot_replaced::Int64
    column_swaps::Int64
    levels::Int64
end

"""Owns a schurilu_factor and the operators made from it."""
mutable struct FactorHandle
    ptr::Ptr{Cvoid}
    info::FactorInfo
    function FactorHandle(ptr::Ptr{Cvoid})
        info = Ref{FactorInfo}()
        check(ccall((:schurilu_factor_get_info, libschurilu), Int32, (Ptr{Cvoid}, Ptr{FactorInfo}), ptr, info))
        h = new(ptr, info[])
        finalizer(h) do h
            ccall((:schurilu_factor_free, libschurilu), Cvoid, (Ptr{Cvoid},), h.ptr)
            h.ptr = C_NULL
        end
        return h
    end
end

function factor_handle(f)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    check(f(out))
    return FactorHandle(out[])
end

for (name, doc) in ((:ILUFactor, "An ILU factorization: ILU0, ILU(k), ILUT or ILUC, complete or partial."),
                    (:ILUTPFactor, "An ILUTP factorization: ILUT with column pivoting."),
                    (:ARMSFactor, "An ARMS multilevel preconditioner; it applies in double precision by default."),
                    (:FSAIFactor, "An FSAI(0) factorized sparse approximate inverse."))
    @eval begin
        @doc $doc struct $name{T} <: AbstractPreconditioner{T}
            handle::FactorHandle
            n::Int
            cache::OpCache
        end
        function $name{T}(h::FactorHandle) where {T}
            P = $name{T}(h, Int(h.info.n), OpCache())
            finalizer(free_ops!, P.cache)
            return P
        end
    end
end

const Factor = Union{ILUFactor, ILUTPFactor, ARMSFactor, FSAIFactor}

function build_factor_op(h::FactorHandle, code)
    return new_op(out -> ccall((:schurilu_op_from_factor, libschurilu), Int32,
                               (Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}), h.ptr, code, out))
end
op_handle(P::Factor, ::Type{S}) where {S} = cached(code -> build_factor_op(P.handle, code), P.cache, S)
retain(P::Factor, code) = build_factor_op(P.handle, code)

info(P::Factor) = P.handle.info
nnz(P::Factor) = Int(info(P).nnz)

"""Order of the leading block factored by a partial ILU (n for a complete one)."""
leading_block(F::Union{ILUFactor, ILUTPFactor}) = Int(info(F).nb)
"""Number of pivots replaced because they were zero or too small."""
pivots_replaced(F::Union{ILUFactor, ILUTPFactor}) = Int(info(F).pivots_replaced)
"""Number of column swaps (ILUTP and the last level of ARMS)."""
column_swaps(F::Union{ILUTPFactor, ARMSFactor}) = Int(info(F).column_swaps)
"""Number of ARMS levels, the last one included."""
nlevels(F::ARMSFactor) = Int(info(F).levels)

function Base.show(io::IO, P::Factor)
    print(io, nameof(typeof(P)), "{", eltype(P), "}(n = ", P.n, ", nnz = ", nnz(P))
    P isa ARMSFactor && print(io, ", levels = ", nlevels(P))
    if P isa Union{ILUFactor, ILUTPFactor} && leading_block(P) < P.n
        print(io, ", leading block = ", leading_block(P))
    end
    print(io, ")")
end

function part(F, code::Int32, ::Type{T}) where {T}
    view = Ref{CsrC}()
    status = GC.@preserve F ccall((:schurilu_factor_get_csr, libschurilu), Int32, (Ptr{Cvoid}, Int32, Ptr{CsrC}),
                                  F.handle.ptr, code, view)
    status == 1 && return nothing
    check(status)
    return GC.@preserve F sparse_from_view(view[], T)
end
factor_type(F) = julia_type(info(F).dtype)

"""Strict lower factor L (unit diagonal implied), n × n, as a SparseMatrixCSC."""
lower(F::Union{ILUFactor, ILUTPFactor, FSAIFactor}) = part(F, Int32(1), factor_type(F))
"""Strict upper factor U (pivots in `inverse_pivots`), n × n."""
upper(F::Union{ILUFactor, ILUTPFactor}) = part(F, Int32(2), factor_type(F))
"""Approximate Schur complement of a partial factorization, or `nothing`."""
schur_complement(F::ILUFactor) = leading_block(F) < F.n ? part(F, Int32(3), factor_type(F)) : nothing
"""Transformed lower coupling E inv(U_B) of a partial factorization, or `nothing`."""
lower_coupling(F::ILUFactor) = leading_block(F) < F.n ? part(F, Int32(4), factor_type(F)) : nothing
"""Transformed upper coupling inv(L_B) F of a partial factorization, or `nothing`."""
upper_coupling(F::ILUFactor) = leading_block(F) < F.n ? part(F, Int32(5), factor_type(F)) : nothing

"""Reciprocal pivots (length n; the first `leading_block(F)` entries are used)."""
function inverse_pivots(F::Union{ILUFactor, ILUTPFactor})
    values = Ref{Ptr{Cvoid}}()
    len = Ref{Int64}()
    GC.@preserve F check(ccall((:schurilu_factor_get_diagonal, libschurilu), Int32,
                               (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Int64}), F.handle.ptr, values, len))
    return GC.@preserve F copy(unsafe_wrap(Array, Ptr{factor_type(F)}(values[]), Int(len[])))
end

"""The column permutation of an ILUTP factorization (1-based): the factors are those of `A[:, perm]`."""
function column_permutation(F::ILUTPFactor)
    perm = Ref{Ptr{Int64}}()
    len = Ref{Int64}()
    GC.@preserve F check(ccall((:schurilu_factor_get_permutation, libschurilu), Int32,
                               (Ptr{Cvoid}, Ptr{Ptr{Int64}}, Ptr{Int64}), F.handle.ptr, perm, len))
    return GC.@preserve F one_based(unsafe_wrap(Array, perm[], Int(len[])))
end

# --- Factorizations ----------------------------------------------------------

square(A) = size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square, got $(size(A))"))
block(nb) = nb === nothing ? Int64(-1) : Int64(nb)
triple(v, name) = v isa Number ? (v, v, v) :
    length(v) == 3 ? Tuple(v) : throw(ArgumentError("$name must be a number or three numbers"))

function factorize(f, A)
    square(A)
    a = csr(A)
    T = eltype(a.data)
    h = GC.@preserve a factor_handle(out -> f(cview(a), out))
    return h, T
end

"""
    ilu0(A; nb = nothing, modified = false) -> ILUFactor

ILU(0): the factors keep the sparsity pattern of `A`. `nb` factors only the
leading `nb × nb` block and forms the Schur complement of the rest (see
`with_schur_solver`); `modified` gives MILU(0).
"""
function ilu0(A::AbstractMatrix; nb = nothing, modified::Bool = false)
    h, T = factorize(A) do a, out
        ccall((:schurilu_ilu0, libschurilu), Int32, (Ref{CsrC}, Int64, Int32, Ptr{Ptr{Cvoid}}),
              a, block(nb), modified, out)
    end
    return ILUFactor{T}(h)
end

"""
    iluk(A, lfil = 1; nb = nothing, modified = false) -> ILUFactor

ILU(k): keep fill up to level `lfil`, one level or three (leading block,
coupling blocks, Schur complement).
"""
function iluk(A::AbstractMatrix, lfil = 1; nb = nothing, modified::Bool = false)
    levels = Int64[triple(lfil, "lfil")...]
    h, T = factorize(A) do a, out
        ccall((:schurilu_iluk, libschurilu), Int32, (Ref{CsrC}, Int64, Ptr{Int64}, Int32, Ptr{Ptr{Cvoid}}),
              a, block(nb), levels, modified, out)
    end
    return ILUFactor{T}(h)
end

# schurilu_ilut_options
struct IlutOptions
    nb::Int64
    droptol::NTuple{3, Float64}
    lfil::NTuple{3, Int64}
    modified::Int32
    drop_fill::Int32
    drop_row::Int32
    row_scale::Int32
    drop_lower::Int32
    reserved::Int32
end

"""
    ilut(A; droptol = 1e-2, lfil = 100, nb = nothing, modified = false,
         drop_fill = true, drop_row = true, row_scale = :mean,
         drop_lower = :coefficient) -> ILUFactor

Threshold ILU. `droptol` and `lfil` (entries kept per row of L and U) take
one value or three (leading block, coupling blocks, Schur complement).
`row_scale` is `:mean` or `:l2`, `drop_lower` `:multiplier` or
`:coefficient`.
"""
function ilut(A::AbstractMatrix; droptol = 1e-2, lfil = 100, nb = nothing, modified::Bool = false,
              drop_fill::Bool = true, drop_row::Bool = true, row_scale::Symbol = :mean,
              drop_lower::Symbol = :coefficient)
    scale = row_scale === :mean ? 0 : row_scale === :l2 ? 1 : throw(ArgumentError("row_scale must be :mean or :l2"))
    lower_rule = drop_lower === :multiplier ? 0 : drop_lower === :coefficient ? 1 :
                 throw(ArgumentError("drop_lower must be :multiplier or :coefficient"))
    o = options(r -> ccall((:schurilu_ilut_options_init, libschurilu), Cvoid, (Ptr{IlutOptions},), r),
                IlutOptions; nb = block(nb),
                droptol = Float64.(triple(droptol, "droptol")), lfil = Int64.(triple(lfil, "lfil")),
                modified, drop_fill, drop_row, row_scale = scale, drop_lower = lower_rule)
    h, T = factorize(A) do a, out
        ccall((:schurilu_ilut, libschurilu), Int32, (Ref{CsrC}, Ref{IlutOptions}, Ptr{Ptr{Cvoid}}), a, o, out)
    end
    return ILUFactor{T}(h)
end

const ILUC_DROPS = Dict(:matlab => -1, :standard => 0, :average => 1, :inverse_norm => 2, :sign => 3,
                        :greedy => 4)

"""
    iluc(A; droptol = 1e-2, lfil = 100, drop = :standard,
         symmetrize_pattern = false) -> ILUFactor

Crout ILU, computed in double precision. `lfil = nothing` keeps every
entry. `drop` is one of `:standard`, `:matlab`, `:average`,
`:inverse_norm`, `:sign`, `:greedy`, or Python's code for it (0, -1, 1–4).
"""
function iluc(A::AbstractMatrix; droptol::Real = 1e-2, lfil = 100, drop::Union{Symbol, Integer} = :standard,
              symmetrize_pattern::Bool = false)
    rule = drop isa Integer ? (-1 <= drop <= 4 ? Int(drop) : nothing) : get(ILUC_DROPS, drop, nothing)
    rule === nothing && throw(ArgumentError("drop must be one of $(join(keys(ILUC_DROPS), ", ")) or -1:4"))
    h, T = factorize(A) do a, out
        ccall((:schurilu_iluc, libschurilu), Int32, (Ref{CsrC}, Float64, Int64, Int32, Int32, Ptr{Ptr{Cvoid}}),
              a, droptol, lfil === nothing ? -1 : lfil, rule, symmetrize_pattern, out)
    end
    return ILUFactor{T}(h)
end

# schurilu_ilutp_options
struct IlutpOptions
    droptol::NTuple{2, Float64}
    lfil::NTuple{2, Int64}
    permtol::Float64
    mband::Int64
end

pair(v, name) = v isa Number ? (v, v) :
    length(v) == 2 ? Tuple(v) : throw(ArgumentError("$name must be a number or two numbers"))

"""
    ilutp(A; droptol = 1e-2, lfil = 100, permtol = 0.1, mband = nothing) -> ILUTPFactor

ILUT with column pivoting. `droptol` and `lfil` take one value or two (L,
U); `permtol = 0` disables pivoting; `mband` limits the columns searched.
Needs a library built with the ITSOL methods (see `has_itsol`).
"""
function ilutp(A::AbstractMatrix; droptol = 1e-2, lfil = 100, permtol::Real = 0.1, mband = nothing)
    o = options(r -> ccall((:schurilu_ilutp_options_init, libschurilu), Cvoid, (Ptr{IlutpOptions},), r),
                IlutpOptions; droptol = Float64.(pair(droptol, "droptol")),
                lfil = Int64.(pair(lfil, "lfil")), permtol, mband = mband === nothing ? -1 : mband)
    h, T = factorize(A) do a, out
        ccall((:schurilu_ilutp, libschurilu), Int32, (Ref{CsrC}, Ref{IlutpOptions}, Ptr{Ptr{Cvoid}}), a, o, out)
    end
    return ILUTPFactor{T}(h)
end

# schurilu_arms_options
struct ArmsOptions
    nlev::Int64
    droptol::NTuple{7, Float64}
    lfil::NTuple{7, Int64}
    tol_dd::Float64
    bsize::Int64
    permtol::Float64
    scale::Int32
    last_ordering::Int32
    last_pivot::Int32
    pq_scan_c::Int32
end

seven(v, ::Type{T}, name) where {T} = v isa Number ? ntuple(_ -> T(v), 7) :
    length(v) == 7 ? T.(Tuple(v)) : throw(ArgumentError("$name must be a number or seven numbers"))

"""
    arms(A; nlev = 10, droptol = nothing, lfil = nothing, tol_dd = 0.7, bsize = 30,
         permtol = 0.99, scale = true, last_ordering = true, last_pivot = true,
         pq_scan = :c) -> ARMSFactor

ARMS (ITSOL variant). `droptol` and `lfil` take one value or seven; by
default `droptol = 1e-3 .* (1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004)` and
`lfil = 50 * max(nnz ÷ n, 1)`. The preconditioner applies in double
precision; with single-precision vectors the factors are rounded to it.
Needs a library built with the ITSOL methods (see `has_itsol`).
"""
function arms(A::AbstractMatrix; nlev::Integer = 10, droptol = nothing, lfil = nothing, tol_dd::Real = 0.7,
              bsize::Integer = 30, permtol::Real = 0.99, scale::Bool = true, last_ordering::Bool = true,
              last_pivot::Bool = true, pq_scan::Symbol = :c)
    pq_scan in (:c, :matlab) || throw(ArgumentError("pq_scan must be :c or :matlab"))
    given = Dict{Symbol, Any}(:nlev => nlev, :tol_dd => tol_dd, :bsize => bsize, :permtol => permtol,
                              :scale => scale, :last_ordering => last_ordering, :last_pivot => last_pivot,
                              :pq_scan_c => pq_scan === :c)
    droptol === nothing || (given[:droptol] = seven(droptol, Float64, "droptol"))
    lfil === nothing || (given[:lfil] = seven(lfil, Int64, "lfil"))
    o = options(r -> ccall((:schurilu_arms_options_init, libschurilu), Cvoid, (Ptr{ArmsOptions},), r),
                ArmsOptions; given...)
    h, T = factorize(A) do a, out
        ccall((:schurilu_arms, libschurilu), Int32, (Ref{CsrC}, Ref{ArmsOptions}, Ptr{Ptr{Cvoid}}), a, o, out)
    end
    return ARMSFactor{wide(T)}(h)
end

"""
    fsai0(A; assume_positive_definite = false) -> FSAIFactor

FSAI(0) for a Hermitian positive definite `A`: `A⁻¹ ≈ Lᵀ L` with the
pattern of the lower triangle. Positive definiteness is verified from the
diagonal and diagonal dominance; when that is inconclusive (where Python
falls back to LAPACK) an `SchurILUError` reports it unsupported unless
`assume_positive_definite = true`.
"""
function fsai0(A::AbstractMatrix; assume_positive_definite::Bool = false)
    h, T = factorize(A) do a, out
        ccall((:schurilu_fsai0, libschurilu), Int32, (Ref{CsrC}, Int32, Ptr{Ptr{Cvoid}}),
              a, assume_positive_definite, out)
    end
    return FSAIFactor{T}(h)
end

# --- Two-level Schur preconditioners ----------------------------------------

"""
    TwoLevel{T}

The two-level preconditioner of a partial ILU factorization and a solver for
its Schur complement; see `with_schur_solver`.
"""
mutable struct TwoLevel{T} <: AbstractPreconditioner{T}
    partial::ILUFactor
    solver::Ptr{Cvoid}                  # owned operator handle on the Schur solver
    keep::Any                           # Julia objects the solver uses
    p::Union{Nothing, Vector{Int64}}    # 0-based, as the library takes them
    q::Union{Nothing, Vector{Int64}}
    n::Int
    cache::OpCache
end

function free_two_level!(P::TwoLevel)
    free_ops!(P.cache)
    free_op(P.solver)
end

function op_handle(P::TwoLevel, ::Type{S}) where {S}
    return cached(P.cache, S) do code
        block = GC.@preserve P new_op(out -> ccall((:schurilu_op_two_level, libschurilu), Int32,
                                                   (Ptr{Cvoid}, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
                                                   P.partial.handle.ptr, P.solver, code, out))
        P.q === nothing && return block
        try
            pp, qq = P.p, P.q
            return GC.@preserve pp qq new_op(out -> ccall((:schurilu_op_permuted, libschurilu), Int32,
                (Ptr{Int64}, Ptr{Int64}, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
                pp === nothing ? C_NULL : pointer(pp), pointer(qq), block, code, out))
        finally
            free_op(block)
        end
    end
end
retain(P::TwoLevel, code) = retain_typed(op_handle(P, julia_type(code)), code)

solver_op(s::AbstractPreconditioner) = (retain(s, dtype(eltype(s))), s)
solver_op(s::KernelOperator) = (retain(s, 0), s)
solver_op(s::AbstractMatrix) = (op = KernelOperator(s); (retain(op, 0), op))

function permutation_of(v, n, name)
    v === nothing && return nothing
    length(v) == n || throw(DimensionMismatch("$name must have length $n"))
    isperm(v) || throw(ArgumentError("$name is not a permutation of 1:$n"))
    return zero_based(v)
end

"""
    with_schur_solver(F::ILUFactor, solver; p = nothing, q = p) -> TwoLevel

Combine a partial factorization (`nb < n`) with a solver for its Schur
complement: `z = L_B \\ b_B`, `y = solver(b_C - E z)`,
`x_B = U_B \\ (z - F y)`, `x_C = y`. The solver may be a preconditioner (for
example `ilut(schur_complement(F))`), a `KernelOperator`, a matrix applied
as an approximate inverse, or a function `f!(y, x)` on vectors of length
`n - nb`. With permutations (1-based, length `n`) the system is solved as
`rhs = b[p]`, then `x[q] = solution`; `q` defaults to `p`.
"""
function with_schur_solver(F::ILUFactor{T}, solver; p = nothing, q = p) where {T}
    k = F.n - leading_block(F)
    k > 0 || throw(ArgumentError("the factorization is complete; factor with nb < n"))
    pp = permutation_of(p, F.n, "p")
    qq = permutation_of(q, F.n, "q")
    ptr, keep = solver isa Union{AbstractPreconditioner, KernelOperator, AbstractMatrix} ?
                solver_op(solver) : solver_op(KernelOperator(solver, k, T))
    code = Ref{Int32}()
    check(ccall((:schurilu_op_get_shape, libschurilu), Int32, (Ptr{Cvoid}, Ptr{Int64}, Ptr{Int32}),
                ptr, C_NULL, code))
    S = promote_type(T, julia_type(code[]))
    P = TwoLevel{S}(F, ptr, keep, pp, qq, F.n, OpCache())
    finalizer(free_two_level!, P)
    return P
end

Base.show(io::IO, P::TwoLevel{T}) where {T} =
    print(io, "TwoLevel{$T}(n = $(P.n), leading block = $(leading_block(P.partial)))")
