// Precondition a 3-D convection-diffusion system with ILUT and solve it with
// restarted FGMRES, calling SchurILU's kernel templates directly.
//
//   cmake -S bindings/cpp -B build/cpp && cmake --build build/cpp
//   build/cpp/ilut_fgmres [grid size]
#include "ilu.hpp"
#include "krylov.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using schurilu::idx_t;

int main(int argc, char **argv) {
    const idx_t m = argc > 1 ? std::atoi(argv[1]) : 30;
    const idx_t n = m * m * m;

    // CSR storage with sorted column indices in every row.
    std::vector<idx_t> ptr{0}, col;
    std::vector<double> val;
    for (idx_t z = 0; z < m; ++z)
        for (idx_t y = 0; y < m; ++y)
            for (idx_t x = 0; x < m; ++x) {
                const idx_t i = (z * m + y) * m + x;
                const idx_t nb[7] = {z > 0 ? i - m * m : -1, y > 0 ? i - m : -1, x > 0 ? i - 1 : -1, i,
                                     x + 1 < m ? i + 1 : -1, y + 1 < m ? i + m : -1,
                                     z + 1 < m ? i + m * m : -1};
                const double w[7] = {-1.1, -1.05, -1.2, 6.0, -0.8, -0.95, -0.9};
                for (int k = 0; k < 7; ++k)
                    if (nb[k] >= 0) {
                        col.push_back(nb[k]);
                        val.push_back(w[k]);
                    }
                ptr.push_back(idx_t(col.size()));
            }

    // ILUT with drop tolerance 1e-3 and at most 20 entries per row of L and
    // U (the three values cover the B, E/F and S blocks of a partial
    // factorization; a complete one uses the first).
    auto f = schurilu::ilut<double, idx_t>(n, n, ptr.data(), col.data(), val.data(), 1e-3, 1e-3, 1e-3, 20,
                                           20, 20, false);
    schurilu::Triangles<double> M{n, n, {n, f.L.ptr.data(), f.L.idx.data(), f.L.val.data()},
                                  {n, f.U.ptr.data(), f.U.idx.data(), f.U.val.data()}, f.D.data()};
    schurilu::Csr<double> A{n, ptr.data(), col.data(), val.data()};

    // Stop when ||b - A x|| <= 1e-10 ||b||. The tolerance takes the relative
    // part as a value and a power of two; schurilu_fgmres in the C interface
    // splits it exactly as the Python package does.
    std::vector<double> b(n, 1.0), x(n, 0.0);
    double bnorm = 0;
    for (double v : b) bnorm += v * v;
    bnorm = std::sqrt(bnorm);
    idx_t iterations = 0;
    schurilu::krylov::System<double> sys{n, b.data(), A, M, {}, {0.0, 1e-10 * bnorm, 0},
                                         [&](double) { ++iterations; }, 0};
    const idx_t info = schurilu::krylov::fgmres(sys, x.data(), 30, 500);

    std::vector<double> r(n);
    A(x.data(), r.data());
    double rnorm = 0;
    for (idx_t i = 0; i < n; ++i) rnorm += (b[i] - r[i]) * (b[i] - r[i]);
    rnorm = std::sqrt(rnorm);
    std::printf("n = %lld, nnz(L+U) = %lld, iterations = %lld, info = %lld, ||b - Ax|| / ||b|| = %.2e\n",
                (long long)n, (long long)(f.L.idx.size() + f.U.idx.size()), (long long)iterations,
                (long long)info, rnorm / bnorm);
    return info == 0 && rnorm <= 1e-9 * bnorm ? 0 : 1;
}
