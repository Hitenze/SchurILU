# The C interface: library location, types, status codes and CSR input.

const libschurilu = normpath(get(ENV, "SCHURILU_LIB",
    joinpath(@__DIR__, "..", "..", "..", "build", "capi", "libschurilu." * Libdl.dlext)))
const ABI_VERSION = Int32(1)

"""Element types the kernels compute in."""
const Scalar = Union{Float32, Float64, ComplexF32, ComplexF64}

dtype(::Type{Float32}) = Int32(1)
dtype(::Type{Float64}) = Int32(2)
dtype(::Type{ComplexF32}) = Int32(3)
dtype(::Type{ComplexF64}) = Int32(4)
const JULIA_TYPES = (Float32, Float64, ComplexF32, ComplexF64)
julia_type(code::Integer) = JULIA_TYPES[code]

"""The type the kernels use for input of element type `T`, as NumPy promotes."""
kernel_type(::Type{T}) where {T <: Scalar} = T
kernel_type(::Type{T}) where {T <: Real} = Float64
kernel_type(::Type{T}) where {T <: Complex} = ComplexF64

"""The double-precision type of the same kind: what ARMS applies in."""
wide(::Type{T}) where {T <: Real} = Float64
wide(::Type{T}) where {T <: Complex} = ComplexF64

"""
    SchurILUError(code, msg)

A failure reported by the kernels: a numerical breakdown (code 3), an
unsupported request (4), a failing callback (5) or an internal error (6).
Invalid arguments raise `ArgumentError` instead.
"""
struct SchurILUError <: Exception
    code::Int32
    msg::String
end

const ERROR_KINDS = Dict{Int32, String}(3 => "numerical failure", 4 => "unsupported", 5 => "callback failure",
                                        6 => "internal error")
Base.showerror(io::IO, e::SchurILUError) =
    print(io, "SchurILUError (", get(ERROR_KINDS, e.code, "status $(e.code)"), "): ", e.msg)

const CALLBACK_ERROR = :schurilu_callback_error

function check(status::Int32)
    status == 0 && return nothing
    msg = unsafe_string(ccall((:schurilu_last_error, libschurilu), Cstring, ()))
    if status == 5
        # A Julia callback threw: raise its exception rather than the C status.
        err = pop!(task_local_storage(), CALLBACK_ERROR, nothing)
        err === nothing || throw(err)
    end
    status == 1 && throw(ArgumentError(msg))
    status == 2 && throw(OutOfMemoryError())
    throw(SchurILUError(status, msg))
end

# schurilu_csr
struct CsrC
    nrows::Int64
    ncols::Int64
    itype::Int32
    dtype::Int32
    indptr::Ptr{Cvoid}
    indices::Ptr{Cvoid}
    data::Ptr{Cvoid}
end

const INT64 = Int32(2)

"""Compressed sparse row storage with 0-based Int64 indices, owned by Julia."""
struct Csr{T}
    nrows::Int
    ncols::Int
    indptr::Vector{Int64}
    indices::Vector{Int64}
    data::Vector{T}
end

# Only valid inside GC.@preserve of `a`.
cview(a::Csr{T}) where {T} =
    CsrC(a.nrows, a.ncols, INT64, T === Nothing ? Int32(2) : dtype(T), pointer(a.indptr), pointer(a.indices),
         T === Nothing ? C_NULL : pointer(a.data))

"""
Row storage of `A` with sorted column indices: one counting pass over the
column storage, O(nnz). Values are converted to the kernel type.
"""
function csr(A::SparseMatrixCSC{Tv}) where {Tv}
    T = kernel_type(Tv)
    m, n = size(A)
    colptr, rowval, nzval = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    total = Int(colptr[n + 1]) - 1
    indptr = zeros(Int64, m + 1)
    @inbounds for k in 1:total
        indptr[rowval[k] + 1] += 1
    end
    @inbounds for i in 1:m
        indptr[i + 1] += indptr[i]
    end
    next = indptr[1:m]
    indices = Vector{Int64}(undef, total)
    data = Vector{T}(undef, total)
    @inbounds for j in 1:n, k in Int(colptr[j]):(Int(colptr[j + 1]) - 1)
        i = rowval[k]
        p = next[i] += 1
        indices[p] = j - 1
        data[p] = nzval[k]
    end
    return Csr{T}(m, n, indptr, indices, data)
end
csr(A::AbstractMatrix) = csr(sparse(A))

"""
The pattern of `transpose(A)` from the column storage of `A`, without
values. The ordering kernels symmetrize the pattern, so it gives the same
graph as `A` with no transpose.
"""
function pattern(A::SparseMatrixCSC)
    m, n = size(A)
    m == n || throw(DimensionMismatch("matrix must be square, got $m × $n"))
    colptr, rowval = SparseArrays.getcolptr(A), rowvals(A)
    total = Int(colptr[n + 1]) - 1
    indptr = Int64[c - 1 for c in colptr]
    indices = Int64[rowval[k] - 1 for k in 1:total]
    return Csr{Nothing}(n, m, indptr, indices, Nothing[])
end
pattern(A::AbstractMatrix) = pattern(sparse(A))

"""Copy a C view (0-based Int64 CSR) into a SparseMatrixCSC."""
function sparse_from_view(v::CsrC, ::Type{T}) where {T}
    m, n = Int(v.nrows), Int(v.ncols)
    indptr = unsafe_wrap(Array, Ptr{Int64}(v.indptr), m + 1)
    total = Int(indptr[m + 1])
    indices = unsafe_wrap(Array, Ptr{Int64}(v.indices), total)
    data = unsafe_wrap(Array, Ptr{T}(v.data), total)
    # The row storage of the view is the column storage of its transpose.
    At = SparseMatrixCSC(n, m, indptr .+ 1, indices .+ 1, copy(data))
    return copy(transpose(At))
end

# An options struct with the library's defaults (`init(ref)` fills them in),
# with the given fields overridden.
function options(init, ::Type{O}; overrides...) where {O}
    ref = Ref{O}()
    init(ref)
    o = ref[]
    return O((haskey(overrides, f) ? convert(fieldtype(O, f), overrides[f]) : getfield(o, f)
              for f in fieldnames(O))...)
end

"""
    has_itsol()

Whether `libschurilu` was built with ILUTP and ARMS, the methods derived
from ITSOL.
"""
has_itsol() = ccall((:schurilu_has_itsol_methods, libschurilu), Int32, ()) != 0

"""
    set_complex_contraction(T, mode)

How complex products of element type `T` (`ComplexF32` or `ComplexF64`)
contract a multiply-add: `:none` (default), `:first` or `:second`. The
Python package mirrors NumPy's choice; set the same mode to reproduce its
complex results exactly. The setting is process-wide.
"""
function set_complex_contraction(::Type{T}, mode::Symbol) where {T <: Union{ComplexF32, ComplexF64}}
    code = mode === :none ? Int32(0) : mode === :first ? Int32(1) : mode === :second ? Int32(2) :
           throw(ArgumentError("mode must be :none, :first or :second"))
    check(ccall((:schurilu_set_complex_contraction, libschurilu), Int32, (Int32, Int32), dtype(T), code))
end

one_based(v::AbstractVector{<:Integer}) = Int[x + 1 for x in v]
zero_based(v::AbstractVector{<:Integer}) = Int64[x - 1 for x in v]
