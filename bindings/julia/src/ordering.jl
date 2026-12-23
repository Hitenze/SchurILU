# Fill-reducing orderings, pivoting permutations and graph partitions. All
# results are 1-based; permutations are new-to-old (`A[p, p]` is reordered).

function ordering(f, A)
    a = pattern(A)
    perm = Vector{Int64}(undef, a.nrows)
    GC.@preserve a perm check(f(cview(a), perm))
    return one_based(perm)
end

"""
    rcm(A) -> Vector{Int}

Reverse Cuthill–McKee ordering of the symmetrized pattern of `A`.
"""
rcm(A::AbstractMatrix) =
    ordering((a, p) -> ccall((:schurilu_order_rcm, libschurilu), Int32, (Ref{CsrC}, Ptr{Int64}), a, p), A)

"""
    amd(A; dense = 10.0) -> Vector{Int}

Approximate minimum degree ordering. Rows with more than
`max(16, dense * sqrt(n))` entries are ordered last.
"""
amd(A::AbstractMatrix; dense::Real = 10.0) =
    ordering((a, p) -> ccall((:schurilu_order_amd, libschurilu), Int32, (Ref{CsrC}, Float64, Ptr{Int64}),
                             a, dense, p), A)

"""
    nested_dissection(A; leaf_size = 256) -> Vector{Int}

Nested dissection ordering; parts of at most `leaf_size` vertices are
ordered by minimum degree.
"""
nested_dissection(A::AbstractMatrix; leaf_size::Integer = 256) =
    ordering((a, p) -> ccall((:schurilu_order_nd, libschurilu), Int32, (Ref{CsrC}, Int64, Ptr{Int64}),
                             a, leaf_size, p), A)

"""
    ddpq(A; tol = 0.1, scan = :matlab) -> (p, q, nb)

Diagonally dominant row and column permutations: `A[p, q]` has a leading
`nb × nb` block whose pivots pass the dominance test. Candidate rows have a
dominance ratio of at least `tol` times the best; `scan = :c` scans each row
from its pivot.
"""
function ddpq(A::AbstractMatrix; tol::Real = 0.1, scan::Symbol = :matlab)
    scan in (:matlab, :c) || throw(ArgumentError("scan must be :matlab or :c"))
    square(A)
    a = csr(A)
    p = Vector{Int64}(undef, a.nrows)
    q = Vector{Int64}(undef, a.nrows)
    nb = Ref{Int64}(0)
    GC.@preserve a p q check(ccall((:schurilu_ddpq, libschurilu), Int32,
                                   (Ref{CsrC}, Float64, Int32, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                                   cview(a), tol, scan === :c, p, q, nb))
    return one_based(p), one_based(q), Int(nb[])
end

# schurilu_partition_options
struct PartitionOptions
    method::Int32
    ufactor::Float64
    niter::Int64
    ncuts::Int64
    seed::UInt64
    contig::Int32
end

function partition_options(method, ufactor, niter, ncuts, seed, contig)
    code = method === :auto ? -1 : method === :kway ? 0 : method === :recursive ? 1 :
           throw(ArgumentError("method must be :auto, :kway or :recursive"))
    init(r) = ccall((:schurilu_partition_options_init, libschurilu), Cvoid, (Ptr{PartitionOptions},), r)
    return options(init, PartitionOptions; method = code, ufactor, niter, ncuts, seed, contig)
end

"""
    kway_partition(A, k; method = :auto, ufactor = 30.0, niter = 10, ncuts = 1,
                   seed = 0, contig = false) -> Vector{Int}

Partition the graph of `A` into `k` parts; returns a label in `1:k` for each
vertex. `method = :auto` uses recursive bisection below 8 parts.
"""
function kway_partition(A::AbstractMatrix, k::Integer; method::Symbol = :auto, ufactor::Real = 30.0,
                        niter::Integer = 10, ncuts::Integer = 1, seed::Integer = 0, contig::Bool = false)
    o = partition_options(method, ufactor, niter, ncuts, seed, contig)
    return ordering((a, p) -> ccall((:schurilu_kway_partition, libschurilu), Int32,
                                    (Ref{CsrC}, Int64, Ref{PartitionOptions}, Ptr{Int64}), a, k, o, p), A)
end

"""
    multilevel_partition_kway(A, nlev = 2, k = 4, minsep = 16; method = :auto,
                              ufactor = 30.0, niter = 10, ncuts = 1, seed = 0,
                              contig = false) -> (perm, level_ptr, domain_ptr)

Multilevel ordering by repeated `k`-way partitioning: level `l` is
`perm[level_ptr[l]:level_ptr[l+1]-1]`; `domain_ptr` delimits the domains of
the levels that have a separator the same way.
"""
function multilevel_partition_kway(A::AbstractMatrix, nlev::Integer = 2, k::Integer = 4, minsep::Integer = 16;
                                   method::Symbol = :auto, ufactor::Real = 30.0, niter::Integer = 10,
                                   ncuts::Integer = 1, seed::Integer = 0, contig::Bool = false)
    nlev >= 1 && k >= 2 || throw(ArgumentError("need nlev >= 1 and k >= 2"))
    o = partition_options(method, ufactor, niter, ncuts, seed, contig)
    a = pattern(A)
    n = a.nrows
    levels = min(nlev, n + 1)   # more cannot occur
    perm = Vector{Int64}(undef, n)
    lev = Vector{Int64}(undef, levels + 1)
    dom = Vector{Int64}(undef, 1 + k * (levels - 1))
    nl = Ref{Int64}(0)
    nd = Ref{Int64}(0)
    GC.@preserve a perm lev dom check(ccall((:schurilu_multilevel_kway, libschurilu), Int32,
        (Ref{CsrC}, Int64, Int64, Int64, Ref{PartitionOptions}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64},
         Ptr{Int64}), cview(a), levels, k, minsep, o, perm, lev, nl, dom, nd))
    return one_based(perm), one_based(lev[1:(nl[] + 1)]), one_based(dom[1:nd[]])
end
