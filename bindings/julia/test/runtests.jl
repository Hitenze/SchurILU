# SchurILU.jl reproduces the Python package bit for bit, Krylov solves up to
# rounding: the fixtures in bindings/fixtures come from its C++ backend
# (bindings/fixtures/generate.py).

using SchurILU
using SchurILU: live_callbacks
using LinearAlgebra
using SparseArrays
using Test
using Random: randperm, MersenneTwister

const FIXTURES = normpath(joinpath(@__DIR__, "..", "..", "fixtures"))

struct Case
    dir::String
    meta::Dict{String, String}
end

function Case(name::AbstractString)
    dir = joinpath(FIXTURES, name)
    meta = Dict{String, String}()
    for line in eachline(joinpath(dir, "meta.txt"))
        k, v = split(line, '='; limit = 2)
        meta[k] = v
    end
    return Case(dir, meta)
end

Base.getindex(c::Case, k) = c.meta[k]
Base.haskey(c::Case, k) = haskey(c.meta, k)
int(c::Case, k) = parse(Int, c[k])
num(c::Case, k) = parse(Float64, c[k])
has(c::Case, name) = isfile(joinpath(c.dir, name))
suffix(::Type{Float64}) = "f64"
suffix(::Type{Float32}) = "f32"
raw(c::Case, name, ::Type{T}) where {T} = reinterpret(T, read(joinpath(c.dir, name))) |> collect
index(c::Case, name) = raw(c, name * ".i64", Int64)
values(c::Case, name, ::Type{T}) where {T} = raw(c, "$name.$(suffix(T))", T)

"""The stored CSR matrix `name` (m × n) as a SparseMatrixCSC."""
function matrix(c::Case, name, m, n, ::Type{T}) where {T}
    p, j, v = index(c, name * "_indptr"), index(c, name * "_indices"), values(c, name * "_data", T)
    return copy(transpose(SparseMatrixCSC(n, m, p .+ 1, j .+ 1, v)))
end

bits(x::AbstractArray{T}) where {T} = reinterpret(Unsigned === T ? T : (sizeof(T) == 8 ? UInt64 : UInt32), x)
same(a, b) = length(a) == length(b) && bits(collect(a)) == bits(collect(b))

"""
Equal up to rounding, relative to the largest entry. The iterations use the C
library's hypot, whose last bit differs between platforms.
"""
close_to(a, b, eps) = length(a) == length(b) &&
    maximum(abs, a .- b; init = 0.0) <= 1e3 * eps * maximum(abs, b; init = 0.0)

"""Same stored pattern, in the same order, and the same values bit for bit."""
function same_matrix(ours::SparseMatrixCSC, theirs::SparseMatrixCSC)
    size(ours) == size(theirs) || return false
    SparseArrays.getcolptr(ours) == SparseArrays.getcolptr(theirs) || return false
    rowvals(ours) == rowvals(theirs) || return false
    return same(nonzeros(ours), nonzeros(theirs))
end

function check_ilu(c::Case, F, ::Type{T}) where {T}
    n, nb = int(c, "n"), int(c, "nb")
    @test F.n == n
    @test leading_block(F) == nb
    @test nnz(F) == int(c, "nnz")
    @test pivots_replaced(F) == int(c, "pivots_replaced")
    @test same_matrix(lower(F), matrix(c, "L", n, n, T))
    @test same_matrix(upper(F), matrix(c, "U", n, n, T))
    @test same(inverse_pivots(F), values(c, "D", T))
    if has(c, "S_indptr.i64")
        @test same_matrix(schur_complement(F), matrix(c, "S", n - nb, n - nb, T))
        @test same_matrix(lower_coupling(F), matrix(c, "E", n - nb, nb, T))
        @test same_matrix(upper_coupling(F), matrix(c, "F", nb, n - nb, T))
    elseif F isa ILUFactor
        @test schur_complement(F) === nothing
    end
    if has(c, "perm.i64")
        @test column_permutation(F) == index(c, "perm") .+ 1
        @test column_swaps(F) > 0
    end
    b = values(c, "b", T)
    @test same(F \ b, values(c, "x", T))
end

function factor_case(name, ::Type{T}) where {T}
    c = Case(name)
    n = int(c, "n")
    A = matrix(c, "A", n, n, T)
    method = c["method"]
    F = if method in ("ilut", "ilut_partial")
        tol = parse.(Float64, split(c["droptol"], ','))
        fill = parse.(Int, split(c["lfil"], ','))
        nb = method == "ilut_partial" ? int(c, "nb") : nothing
        ilut(A; droptol = length(tol) == 1 ? tol[1] : tol, lfil = length(fill) == 1 ? fill[1] : fill, nb)
    elseif method == "ilu0"
        ilu0(A)
    elseif method == "iluc"
        lfil = int(c, "lfil")
        iluc(A; droptol = num(c, "droptol"), lfil = lfil < 0 ? nothing : lfil,
             drop = c["drop"] == "-1" ? :matlab : :standard)
    elseif method == "iluk"
        iluk(A, int(c, "level"); modified = c["modified"] == "1")
    elseif method == "ilutp"
        ilutp(A; droptol = num(c, "droptol"), lfil = int(c, "lfil"), permtol = num(c, "permtol"))
    end
    @test eltype(F) == T
    check_ilu(c, F, T)
end

@testset "SchurILU.jl" begin
    @testset "factorizations $name" for name in ["ilut_grid", "ilut_random", "ilut_partial", "ilu0_grid",
                                                    "iluc_grid", "iluc_random", "iluk_random", "ilutp_random"],
                                         T in (Float64, Float32)
        name == "ilutp_random" && !has_itsol() && continue
        factor_case("$(name)_$(suffix(T))", T)
    end

    @testset "two-level $T" for T in (Float64, Float32)
        c = Case("two_level_$(suffix(T))")
        n, nb = int(c, "n"), int(c, "nb")
        A = matrix(c, "A", n, n, T)
        F = ilut(A; droptol = (1e-3, 1e-3, 1e-4), nb)
        inner = ilut(schur_complement(F))
        b = values(c, "b", T)
        @test same(with_schur_solver(F, inner) \ b, values(c, "x", T))
        p = index(c, "p") .+ 1
        @test same(with_schur_solver(F, inner; p) \ b, values(c, "xp", T))
        w = values(c, "w", T)
        M = with_schur_solver(F, (y, x) -> (y .= w .* x))
        @test same(M \ b, values(c, "xf", T))
        @test eltype(M) == T
    end

    @testset "fsai0 $name" for name in ["fsai0_grid", "fsai0_gram"], T in (Float64, Float32)
        c = Case("$(name)_$(suffix(T))")
        n = int(c, "n")
        A = matrix(c, "A", n, n, T)
        assume = c["assume"] == "1"
        assume && @test_throws SchurILUError fsai0(A)
        M = fsai0(A; assume_positive_definite = assume)
        @test same_matrix(lower(M), matrix(c, "L", n, n, T))
        @test same(M \ values(c, "b", T), values(c, "x", T))
    end

    if has_itsol()
        @testset "arms $name" for name in ["arms_grid", "arms_noscale"], T in (Float64, Float32)
            c = Case("$(name)_$(suffix(T))")
            n = int(c, "n")
            A = matrix(c, "A", n, n, T)
            flag(k) = !haskey(c, k) || c[k] == "1"
            M = arms(A; scale = flag("scale"), last_pivot = flag("last_pivot"))
            @test eltype(M) == Float64
            @test nnz(M) == int(c, "nnz")
            @test nlevels(M) == int(c, "levels")
            @test same(M \ values(c, "b", Float64), values(c, "x", Float64))
        end
    end

    @testset "krylov $tag $T" for tag in ["fgmres", "fgmres_plain", "pcg", "pcg_limit", "fgmres_x0",
                                          "pcg_zero_rhs"],
                                  T in (Float64, Float32)
        c = Case("$(tag)_$(suffix(T))")
        n = int(c, "n")
        A = matrix(c, "A", n, n, T)
        b = values(c, "b", T)
        M = c["precondition"] == "1" ? ilut(A; droptol = 1e-2) : nothing
        x0 = has(c, "x0.$(suffix(T))") ? values(c, "x0", T) : nothing
        history = Float64[]
        kw = (; M, x0, tol = num(c, "tol"), atol = haskey(c, "atol") ? num(c, "atol") : 0.0,
              callback = r -> push!(history, r))
        x, info = if c["method"] == "fgmres"
            fgmres(A, b; restart = int(c, "restart"), kw...)
        else
            pcg(A, b; maxiter = haskey(c, "maxiter") ? int(c, "maxiter") : 1000, kw...)
        end
        @test eltype(x) == T
        @test info == int(c, "info")
        @test close_to(x, values(c, "x", T), eps(T))
        @test close_to(history, values(c, "history", Float64), eps(T))
    end

    @testset "orderings $name" for name in ["ordering_grid", "ordering_random"]
        c = Case(name)
        n = int(c, "n")
        A = matrix(c, "A", n, n, Float64)
        one(name) = index(c, name) .+ 1
        @test rcm(A) == one("rcm")
        @test amd(A) == one("amd")
        @test amd(A; dense = 1.0) == one("amd_dense1")
        @test nested_dissection(A) == one("nd")
        @test nested_dissection(A; leaf_size = 8) == one("nd_leaf8")
        @test ddpq(A) == (one("ddpq_p"), one("ddpq_q"), int(c, "ddpq_nb"))
        @test ddpq(A; tol = 0.5, scan = :c) == (one("ddpq_c_p"), one("ddpq_c_q"), int(c, "ddpq_c_nb"))
        @test kway_partition(A, 4) == one("kway4")
        @test kway_partition(A, 12; method = :kway, seed = 9, contig = true) == one("kway12_seed")
        @test multilevel_partition_kway(A, 3, 4, 8) == (one("ml_perm"), one("ml_lev"), one("ml_dom"))
        # The orderings read the pattern only: values and storage type do not matter.
        @test rcm(Matrix(A)) == one("rcm")
        @test rcm(A .!= 0) == one("rcm")
    end

    @testset "operators" begin
        n = 40
        A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.5, n - 1))
        F = ilut(A; droptol = 1e-3)
        x = collect(range(-1.0, 1.0; length = n))
        y = similar(x)
        ldiv!(y, F, x)
        @test @allocated(ldiv!(y, F, x)) == 0
        z = copy(x)
        ldiv!(F, z)
        @test z == y
        # Other element types: converted as NumPy casts, the factors rounded.
        xs = Float32.(x)
        @test F \ xs isa Vector{Float64}
        ys = similar(xs)
        @test ldiv!(ys, F, xs) === ys
        xc = ComplexF64.(x, x)
        @test F \ xc ≈ (F \ x) .* (1 + im)
        @test_throws DimensionMismatch ldiv!(zeros(n + 1), F, x)
        @test_throws ArgumentError ldiv!(y, F, y)
        # A complex preconditioner cannot act on real vectors.
        Fc = ilut(ComplexF64.(A))
        @test_throws ArgumentError ldiv!(y, Fc, x)

        op = SchurILU.KernelOperator(A)
        @test op * x == A * x
        @test SchurILU.KernelOperator(Matrix(A)) * x ≈ A * x
        @test convert(SchurILU.KernelOperator{Float32}, op) * xs ≈ Float32.(A * x)
        perm = randperm(MersenneTwister(3), n)
        @test SchurILU.KernelOperator(op; p = perm, q = perm) * x ≈ (y2 = similar(x); y2[perm] = (A * x[perm]); y2)
        @test SchurILU.KernelOperator(F) * x == F \ x
    end

    @testset "callbacks" begin
        n = 30
        A = spdiagm(0 => fill(3.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
        b = ones(n)
        collected() = (GC.gc(); GC.gc(); live_callbacks())
        before = collected()
        x, info = fgmres((y, x) -> mul!(y, A, x), b; tol = 1e-12)
        @test info == 0
        @test norm(A * x - b) <= 1e-10
        x, info = fgmres(A, b; M = (y, x) -> (y .= x ./ 3), tol = 1e-12)
        @test info == 0
        # A Julia exception inside a callback reaches the caller unchanged.
        @test_throws DomainError fgmres((y, x) -> throw(DomainError(1.0)), b)
        @test_throws KeyError fgmres(A, b; callback = r -> throw(KeyError(:stop)))
        failing() = with_schur_solver(ilut(A; nb = 20), (y, x) -> error("schur")) \ b
        @test_throws ErrorException failing()
        live() = (M = with_schur_solver(ilut(A; nb = 20), (y, x) -> (y .= x)); GC.@preserve M collected())
        @test live() == before + 1
        # Each function is released with the last operator using it.
        @test collected() == before
        # The operator stays alive while the kernels call back into Julia.
        hold() = with_schur_solver(ilut(A; nb = 20), (y, x) -> (GC.gc(); y .= x)) \ b
        @test hold() ≈ with_schur_solver(ilut(A; nb = 20), (y, x) -> (y .= x)) \ b
        op = SchurILU.KernelOperator((y, x) -> (GC.gc(); mul!(y, A, x)), n, Float64)
        @test op * b ≈ A * b
    end

    @testset "krylov working type" begin
        n = 20
        A = spdiagm(0 => fill(4.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
        b = ones(n)
        A32, b32 = Float32.(A), Float32.(b)
        wt(f, args...; kw...) = eltype(first(f(args...; kw...)))
        # FGMRES: the type of b, complex128 when A, M or x0 is complex.
        @test wt(fgmres, A, b32) == Float32
        @test wt(fgmres, A, ComplexF32.(b)) == ComplexF32
        @test wt(fgmres, ComplexF32.(A), b32) == ComplexF64
        @test wt(fgmres, A32, b32; x0 = zeros(n)) == Float64
        @test wt(fgmres, A32, b32; M = ilut(ComplexF32.(A32))) == ComplexF64
        # PCG: the common type of b, A and M.
        @test wt(pcg, A32, b32) == Float32
        @test wt(pcg, A, b32) == Float64
        @test wt(pcg, A32, b32; M = ilut(A)) == Float64
        has_itsol() && @test wt(pcg, A32, b32; M = arms(A32)) == Float32
    end

    @testset "errors" begin
        @test_throws ArgumentError ilut(sparse([1.0 0; 0 1]); droptol = -1)
        @test_throws DimensionMismatch ilut(sprand(3, 4, 0.5))
        @test_throws ArgumentError ilut(sparse([1.0 NaN; 0 1]))
        @test_throws ArgumentError with_schur_solver(ilut(sparse(1.0I, 4, 4)), x -> x)
        @test_throws ArgumentError set_complex_contraction(ComplexF64, :bad)
        set_complex_contraction(ComplexF64, :none)
    end
end
