# Restarted flexible GMRES and preconditioned conjugate gradients.

# schurilu_krylov_options
struct KrylovOptions
    tol::Float64
    atol::Float64
    maxiter::Int64
    restart::Int64
    progress::Ptr{Cvoid}
    progress_ctx::Ptr{Cvoid}
end

const PROGRESS = Ref{Ptr{Cvoid}}(C_NULL)

mutable struct ProgressContext{F}
    f::F
    err::Any
end

function _progress(ctx::Ptr{Cvoid}, norm::Cdouble)::Cvoid
    p = unsafe_pointer_to_objref(ctx)::ProgressContext
    p.err === nothing || return nothing
    try
        p.f(norm)
    catch e
        p.err = e
    end
    return nothing
end

# The element type an argument brings to the working type, as NumPy's dtype.
natural(x::AbstractArray) = kernel_type(eltype(x))
natural(op::KernelOperator) = eltype(op)
natural(P::Factor) = factor_type(P)
natural(P::AbstractPreconditioner) = eltype(P)
natural(::Nothing) = Float32
natural(f) = Float32

iscomplex(x) = natural(x) <: Complex

# An operator handle for A in any element type: the kernels build the action
# in the working type from the shared node.
operand(A::KernelOperator, ::Type, n) = (A.ptr, A)
operand(A::AbstractMatrix, ::Type, n) = (op = KernelOperator(A); (op.ptr, op))
operand(f, ::Type{T}, n) where {T} = (op = KernelOperator(f, n, T); (op.ptr, op))
preconditioner(::Nothing, ::Type, n) = (C_NULL, nothing)
preconditioner(M::AbstractPreconditioner, ::Type{T}, n) where {T} = (op_handle(M, T), M)
preconditioner(M, ::Type{T}, n) where {T} = operand(M, T, n)

function krylov(A, b, ::Type{T}, M, x0, tol, atol, maxiter, restart, callback, gmres) where {T}
    n = length(b)
    if A isa Union{AbstractMatrix, KernelOperator}
        size(A, 1) == size(A, 2) == n || throw(DimensionMismatch("A has size $(size(A)), b has length $n"))
    end
    tol >= 0 && isfinite(tol) || throw(ArgumentError("tol must be finite and nonnegative"))
    atol >= 0 && isfinite(atol) || throw(ArgumentError("atol must be finite and nonnegative"))
    rhs = Vector{T}(b)
    x = x0 === nothing ? zeros(T, n) : Vector{T}(x0)
    length(x) == n || throw(DimensionMismatch("x0 has length $(length(x)), b has length $n"))
    a, keep_a = operand(A, T, n)
    m, keep_m = preconditioner(M, T, n)
    ctx = callback === nothing ? nothing : ProgressContext(callback, nothing)
    o = KrylovOptions(tol, atol, maxiter, restart, ctx === nothing ? C_NULL : PROGRESS[],
                      ctx === nothing ? C_NULL : pointer_from_objref(ctx))
    info = Ref{Int64}(0)
    status = GC.@preserve keep_a keep_m ctx rhs x if gmres
        ccall((:schurilu_fgmres, libschurilu), Int32,
              (Ptr{Cvoid}, Ptr{Cvoid}, Int32, Ptr{Cvoid}, Ptr{Cvoid}, Ref{KrylovOptions}, Ptr{Int64}),
              a, m, dtype(T), pointer(rhs), pointer(x), o, info)
    else
        ccall((:schurilu_pcg, libschurilu), Int32,
              (Ptr{Cvoid}, Ptr{Cvoid}, Int32, Ptr{Cvoid}, Ptr{Cvoid}, Ref{KrylovOptions}, Ptr{Int64}),
              a, m, dtype(T), pointer(rhs), pointer(x), o, info)
    end
    ctx === nothing || ctx.err === nothing || throw(ctx.err)
    check(status)
    return x, Int(info[])
end

"""
    fgmres(A, b; M = nothing, x0 = nothing, tol = 1e-6, atol = 0.0, maxiter = 1000,
           restart = 20, callback = nothing) -> (x, info)

Solve `A x = b` by restarted flexible GMRES with right preconditioner `M`,
as `schurilu.fgmres` does, bit for bit. `A` is a matrix, a `KernelOperator`
or a function `f!(y, x)`; `M` a preconditioner or a `KernelOperator` (an
approximate inverse). The stopping test is
`‖b - A x‖ ≤ max(atol, tol ‖b‖)`. `callback(r)` receives each residual
estimate. `info` is 0 on convergence, else the iterations used.

As in Python, the iteration runs in the type of `b` (at least `Float32`),
widened to `ComplexF64` when `A`, `M` or `x0` is complex and widened by
`x0`; the type of a real `A` or `M` does not matter.
"""
function fgmres(A, b::AbstractVector; M = nothing, x0 = nothing, tol::Real = 1e-6, atol::Real = 0.0,
                maxiter::Integer = 1000, restart::Integer = 20, callback = nothing)
    complex_basis = any(iscomplex, (A, M)) || (x0 !== nothing && iscomplex(x0))
    T = promote_type(natural(b), complex_basis ? ComplexF64 : Float32)
    x0 === nothing || (T = promote_type(T, natural(x0)))
    return krylov(A, b, T, M, x0, tol, atol, maxiter, restart, callback, true)
end

"""
    pcg(A, b; M = nothing, x0 = nothing, tol = 1e-6, atol = 0.0, maxiter = 1000,
        callback = nothing) -> (x, info)

Preconditioned conjugate gradients for Hermitian positive definite `A`, as
`schurilu.pcg`. `info` is 0 on convergence, `-k` after a breakdown at
iteration `k`, else `maxiter`. Works in the common type of `b`, `A` and `M`
(at least `Float32`).
"""
function pcg(A, b::AbstractVector; M = nothing, x0 = nothing, tol::Real = 1e-6, atol::Real = 0.0,
             maxiter::Integer = 1000, callback = nothing)
    T = promote_type(natural(b), natural(A), natural(M), Float32)
    x0 === nothing || (T = promote_type(T, natural(x0)))
    return krylov(A, b, T, M, x0, tol, atol, maxiter, 0, callback, false)
end
