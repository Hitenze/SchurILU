# Time ILUT and its application from Julia on the matrix of
# bindings/c/bench/abi_overhead.cpp, whose "direct C++" column is the
# reference. Factor times include converting the SparseMatrixCSC to rows.
#
#   julia --project=bindings/julia bindings/julia/bench/abi_overhead.jl [m] [repeats]

using SchurILU, SparseArrays, LinearAlgebra

function grid(m)
    n = m^3
    rows, cols, vals = Int[], Int[], Float64[]
    w = (-1.1, -1.05, -1.2, 6.0, -0.8, -0.95, -0.9)
    for z in 0:(m - 1), y in 0:(m - 1), x in 0:(m - 1)
        i = (z * m + y) * m + x
        nb = (z > 0 ? i - m * m : -1, y > 0 ? i - m : -1, x > 0 ? i - 1 : -1, i,
              x + 1 < m ? i + 1 : -1, y + 1 < m ? i + m : -1, z + 1 < m ? i + m * m : -1)
        for k in 1:7
            nb[k] >= 0 || continue
            push!(rows, i + 1); push!(cols, nb[k] + 1); push!(vals, w[k])
        end
    end
    return sparse(rows, cols, vals, n, n)
end

best_of(f, repeats) = minimum(1:repeats) do _
    t = time_ns(); f(); (time_ns() - t) / 1e9
end

function main(m = 50, repeats = 5)
    A = grid(m)
    n = size(A, 1)
    b = [1.0 + (i % 7) / 7 for i in 0:(n - 1)]
    x = similar(b)
    F = ilut(A; droptol = 1e-3, lfil = 20)
    ldiv!(x, F, b)
    factor = best_of(() -> ilut(A; droptol = 1e-3, lfil = 20), repeats)
    applies = 50
    apply = best_of(() -> (for _ in 1:applies; ldiv!(x, F, b); end), repeats) / applies
    println("n = $n, nnz(L+U) = $(nnz(F))")
    println("factor  ", round(factor * 1e3; digits = 3), " ms")
    println("apply   ", round(apply * 1e3; digits = 3), " ms  (", @allocated(ldiv!(x, F, b)), " bytes allocated)")
end

main(map(s -> parse(Int, s), ARGS)...)
