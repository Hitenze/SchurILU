# Operators applied by the kernels: matrices, Julia functions, permutations.

"""
    AbstractPreconditioner{T}

A preconditioner applied by the kernels, acting naturally in element type
`T`. Apply it with `ldiv!(y, P, x)`, `ldiv!(P, x)` or `P \\ x`, in any of
`Float32`, `Float64`, `ComplexF32`, `ComplexF64` (values are converted as
NumPy casts them; a complex preconditioner cannot act on real vectors). This
is the `ldiv!` form of preconditioner that Julia's Krylov packages take.

Applying one preconditioner from several tasks at once is not safe: each
keeps work vectors. Use one per task.
"""
abstract type AbstractPreconditioner{T} end

# The operator handle of P in element type S; built on first use.
function op_handle end

Base.eltype(::AbstractPreconditioner{T}) where {T} = T
Base.size(P::AbstractPreconditioner) = (P.n, P.n)
Base.size(P::AbstractPreconditioner, d::Integer) = d <= 2 ? P.n : 1

# `owner` holds the handle: it must stay alive while the kernels run, since
# a Julia callback inside the operator may trigger garbage collection.
function apply!(owner, op::Ptr{Cvoid}, y::DenseVector{S}, x::DenseVector{S}) where {S <: Scalar}
    GC.@preserve owner x y check(ccall((:schurilu_op_apply, libschurilu), Int32,
                                       (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), op, x, y))
    return y
end

function checked_lengths(n, y, x)
    length(x) == n && length(y) == n ||
        throw(DimensionMismatch("vectors of length $(length(x)) and $(length(y)) for an operator of order $n"))
    Base.mightalias(x, y) && throw(ArgumentError("x and y must not overlap; use ldiv!(P, x) to work in place"))
end

function ldiv!(y::DenseVector{S}, P::AbstractPreconditioner{T}, x::DenseVector{S}) where {S <: Scalar, T}
    T <: Complex && S <: Real && throw(ArgumentError("a complex preconditioner cannot act on $S vectors"))
    checked_lengths(P.n, y, x)
    return apply!(P, op_handle(P, S), y, x)
end

function ldiv!(P::AbstractPreconditioner{T}, x::DenseVector{S}) where {S <: Scalar, T}
    T <: Complex && S <: Real && throw(ArgumentError("a complex preconditioner cannot act on $S vectors"))
    length(x) == P.n || throw(DimensionMismatch("vector of length $(length(x)) for an operator of order $(P.n)"))
    w = workspace(P, S, length(x))
    copyto!(w, x)
    return ldiv!(x, P, w)
end

# Other vector types go through a dense copy.
function ldiv!(y::AbstractVector, P::AbstractPreconditioner, x::AbstractVector)
    S = promote_type(eltype(y), eltype(x))
    S <: Scalar || throw(ArgumentError("unsupported element type $S"))
    return copyto!(y, ldiv!(Vector{S}(undef, length(y)), P, Vector{S}(x)))
end
ldiv!(P::AbstractPreconditioner, x::AbstractVector) = copyto!(x, P \ x)

function Base.:\(P::AbstractPreconditioner{T}, x::AbstractVector) where {T}
    S = promote_type(T, kernel_type(eltype(x)))
    return ldiv!(Vector{S}(undef, length(x)), P, Vector{S}(x))
end

"""Per-type operator handles and work vectors shared by the preconditioner types."""
mutable struct OpCache
    ops::Vector{Ptr{Cvoid}}
    work::Vector{Any}
    OpCache() = new(fill(C_NULL, 4), Any[nothing, nothing, nothing, nothing])
end

function cached(build, cache::OpCache, ::Type{S}) where {S}
    code = dtype(S)
    op = @inbounds cache.ops[code]
    if op == C_NULL
        op = build(code)
        cache.ops[code] = op
    end
    return op
end

function workspace(P::AbstractPreconditioner, ::Type{S}, n) where {S}
    cache = P.cache
    w = cache.work[dtype(S)]
    if w === nothing
        w = Vector{S}(undef, n)
        cache.work[dtype(S)] = w
    end
    return w::Vector{S}
end

function free_ops!(cache::OpCache)
    for (i, op) in enumerate(cache.ops)
        op == C_NULL || ccall((:schurilu_op_free, libschurilu), Cvoid, (Ptr{Cvoid},), op)
        cache.ops[i] = C_NULL
    end
end

function new_op(f)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    check(f(out))
    return out[]
end

"""
    KernelOperator{T}

A linear operator applied by the kernels, in element type `T`: a sparse or
dense matrix (`y = A x`), a Julia function `f!(y, x)`, the inverse action of
a preconditioner, or a permutation of another operator. Krylov solvers and
`with_schur_solver` take it. Apply it with `mul!(y, op, x)` or `op * x`.

    KernelOperator(A::SparseMatrixCSC)      # copied once
    KernelOperator(A::Matrix)
    KernelOperator(f!, n, T)                # f!(y::Vector{T}, x::Vector{T})
    KernelOperator(P::AbstractPreconditioner, T = eltype(P))
    KernelOperator(op; p = nothing, q = nothing)   # y[q] = op(x[p])
"""
mutable struct KernelOperator{T}
    ptr::Ptr{Cvoid}
    n::Int
    function KernelOperator{T}(ptr::Ptr{Cvoid}) where {T}
        n = Ref{Int64}(0)
        code = Ref{Int32}(0)
        check(ccall((:schurilu_op_get_shape, libschurilu), Int32, (Ptr{Cvoid}, Ptr{Int64}, Ptr{Int32}),
                    ptr, n, code))
        if julia_type(code[]) !== T
            free_op(ptr)
            error("operator acts in $(julia_type(code[])), not $T")
        end
        op = new{T}(ptr, Int(n[]))
        finalizer(op) do o
            ccall((:schurilu_op_free, libschurilu), Cvoid, (Ptr{Cvoid},), o.ptr)
            o.ptr = C_NULL
        end
        return op
    end
end

"""Wrap an owned operator handle in its own element type."""
function wrap_op(ptr::Ptr{Cvoid})
    code = Ref{Int32}(0)
    check(ccall((:schurilu_op_get_shape, libschurilu), Int32, (Ptr{Cvoid}, Ptr{Int64}, Ptr{Int32}),
                ptr, C_NULL, code))
    return KernelOperator{julia_type(code[])}(ptr)
end

"""The same operator in element type `S`, sharing its data."""
Base.convert(::Type{KernelOperator{S}}, op::KernelOperator{S}) where {S} = op
Base.convert(::Type{KernelOperator{S}}, op::KernelOperator) where {S <: Scalar} =
    KernelOperator{S}(retain(op, dtype(S)))

Base.eltype(::KernelOperator{T}) where {T} = T
Base.size(op::KernelOperator) = (op.n, op.n)
Base.size(op::KernelOperator, d::Integer) = d <= 2 ? op.n : 1
Base.show(io::IO, op::KernelOperator{T}) where {T} = print(io, "KernelOperator{$T}(n = $(op.n))")

function mul!(y::DenseVector{T}, op::KernelOperator{T}, x::DenseVector{T}) where {T}
    checked_lengths(op.n, y, x)
    return apply!(op, op.ptr, y, x)
end
Base.:*(op::KernelOperator{T}, x::AbstractVector) where {T} = mul!(Vector{T}(undef, op.n), op, Vector{T}(x))

function KernelOperator(A::SparseMatrixCSC)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    a = csr(A)
    T = eltype(a.data)
    ptr = GC.@preserve a new_op(out -> ccall((:schurilu_op_from_csr, libschurilu), Int32,
                                             (Ref{CsrC}, Int32, Ptr{Ptr{Cvoid}}), cview(a), 0, out))
    return KernelOperator{T}(ptr)
end

function KernelOperator(A::AbstractMatrix)
    A isa AbstractSparseMatrix && return KernelOperator(sparse(A))
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    T = kernel_type(eltype(A))
    rows = Matrix{T}(transpose(A))   # row-major values
    ptr = GC.@preserve rows new_op(out -> ccall((:schurilu_op_from_dense, libschurilu), Int32,
                                                (Int64, Int32, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
                                                n, dtype(T), pointer(rows), 0, out))
    return KernelOperator{T}(ptr)
end

function KernelOperator(P::AbstractPreconditioner, ::Type{T} = eltype(P)) where {T <: Scalar}
    return KernelOperator{T}(retain(P, dtype(T)))
end

function KernelOperator(op::KernelOperator{T}; p = nothing, q = nothing) where {T}
    pp = p === nothing ? nothing : zero_based(p)
    qq = q === nothing ? nothing : zero_based(q)
    for v in (pp, qq)
        v === nothing || length(v) == op.n || throw(DimensionMismatch("permutations must have length $(op.n)"))
    end
    ptr = GC.@preserve pp qq op new_op(out -> ccall((:schurilu_op_permuted, libschurilu), Int32,
        (Ptr{Int64}, Ptr{Int64}, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
        pp === nothing ? C_NULL : pointer(pp), qq === nothing ? C_NULL : pointer(qq), op.ptr, dtype(T), out))
    return KernelOperator{T}(ptr)
end

# --- Julia functions as operators -------------------------------------------
#
# C calls a fixed trampoline with a context pointer to the Julia object, so
# the function may be any callable (closures included) on every platform.
# The context stays rooted in CONTEXTS until the C library releases it,
# which happens when the last operator using it is freed.

const CALLBACK = Ref{Ptr{Cvoid}}(C_NULL)
const RELEASE = Ref{Ptr{Cvoid}}(C_NULL)
const CONTEXTS = Dict{Ptr{Cvoid}, Any}()
const CONTEXTS_LOCK = Threads.SpinLock()   # finalizers may release; they must not yield

mutable struct CallbackContext{T, F}
    f::F
    n::Int
end

function call_back(ctx::CallbackContext{T}, x::Ptr{Cvoid}, y::Ptr{Cvoid}) where {T}
    xv = unsafe_wrap(Array, Ptr{T}(x), ctx.n)
    yv = unsafe_wrap(Array, Ptr{T}(y), ctx.n)
    ctx.f(yv, xv)
    return Cint(0)
end

function _callback(ctx::Ptr{Cvoid}, x::Ptr{Cvoid}, y::Ptr{Cvoid})::Cint
    try
        return call_back(unsafe_pointer_to_objref(ctx), x, y)
    catch e
        task_local_storage(CALLBACK_ERROR, e)
        return Cint(1)
    end
end

function _release(ctx::Ptr{Cvoid})::Cvoid
    lock(CONTEXTS_LOCK)
    try
        delete!(CONTEXTS, ctx)
    finally
        unlock(CONTEXTS_LOCK)
    end
    return nothing
end

function KernelOperator(f, n::Integer, ::Type{T}) where {T <: Scalar}
    n >= 0 || throw(ArgumentError("n must be nonnegative"))
    ctx = CallbackContext{T, typeof(f)}(f, Int(n))
    key = pointer_from_objref(ctx)
    lock(CONTEXTS_LOCK)
    try
        CONTEXTS[key] = ctx
    finally
        unlock(CONTEXTS_LOCK)
    end
    # On failure the library calls release itself, which unroots ctx.
    ptr = new_op(out -> ccall((:schurilu_op_from_callback, libschurilu), Int32,
                              (Int64, Int32, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
                              n, dtype(T), CALLBACK[], key, RELEASE[], 0, out))
    return KernelOperator{T}(ptr)
end

"""Number of Julia callbacks still referenced by the C library."""
live_callbacks() = (lock(CONTEXTS_LOCK); try length(CONTEXTS) finally unlock(CONTEXTS_LOCK) end)

# A new operator handle on the same node in element type code `code` (0:
# the operator's own), owned by the caller and freed with free_op.
retain(op::KernelOperator{T}, code) where {T} = GC.@preserve op retain_typed(op.ptr, code == 0 ? dtype(T) : code)
function retain_typed(ptr::Ptr{Cvoid}, code)
    # Without permutations the library returns a handle on the same node.
    return new_op(out -> ccall((:schurilu_op_permuted, libschurilu), Int32,
                               (Ptr{Int64}, Ptr{Int64}, Ptr{Cvoid}, Int32, Ptr{Ptr{Cvoid}}),
                               C_NULL, C_NULL, ptr, code, out))
end
free_op(ptr::Ptr{Cvoid}) = ccall((:schurilu_op_free, libschurilu), Cvoid, (Ptr{Cvoid},), ptr)
