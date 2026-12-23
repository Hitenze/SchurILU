// Compare calling SchurILU's C++ kernels directly with calling them through
// the C ABI (libschurilu). Both paths use the same kernels and compiler
// flags; the difference is the C layer's input validation, type dispatch and
// result bookkeeping.
//
// From the repository root, after cmake -S bindings/c -B build/capi
// and cmake --build build/capi:
//
//   clang++ -std=c++17 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math \
//       -Isrc/cpp -Ibindings/c/include bindings/c/bench/abi_overhead.cpp \
//       -Lbuild/capi -lschurilu -Wl,-rpath,$PWD/build/capi -o abi_overhead
#include "schurilu.h"

#include "ilu.hpp"
#include "operators.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using schurilu::idx_t;

struct Matrix {
    idx_t n;
    std::vector<int64_t> ptr, col;
    std::vector<double> val;
};

// A 3-D convection-diffusion operator on an m^3 grid (7-point stencil).
static Matrix grid(idx_t m) {
    Matrix a;
    a.n = m * m * m;
    a.ptr.push_back(0);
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
                        a.col.push_back(nb[k]);
                        a.val.push_back(w[k]);
                    }
                a.ptr.push_back(int64_t(a.col.size()));
            }
    return a;
}

template <class F> static double best_of(int repeats, F &&f) {
    double best = 1e300;
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

static void check(schurilu_status s) {
    if (s != SCHURILU_OK) {
        std::fprintf(stderr, "schurilu error %d: %s\n", s, schurilu_last_error());
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    const idx_t m = argc > 1 ? std::atoi(argv[1]) : 50;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 5;
    const int applies = 50;
    const Matrix a = grid(m);
    const idx_t n = a.n;
    const double tol = 1e-3;
    const idx_t lfil = 20;
    std::vector<double> b(n), x1(n), x2(n);
    for (idx_t i = 0; i < n; ++i) b[i] = 1.0 + double(i % 7) / 7.0;

    // Direct: the kernel templates, as a C++ program would call them.
    double direct_factor = best_of(repeats, [&] {
        auto f = schurilu::ilut<double, int64_t>(n, n, a.ptr.data(), a.col.data(), a.val.data(), tol,
                                                 tol, tol, lfil, lfil, lfil, false);
        (void)f;
    });
    auto f = schurilu::ilut<double, int64_t>(n, n, a.ptr.data(), a.col.data(), a.val.data(), tol, tol,
                                             tol, lfil, lfil, lfil, false);
    schurilu::Triangles<double> tri{n, n, {n, f.L.ptr.data(), f.L.idx.data(), f.L.val.data()},
                                    {n, f.U.ptr.data(), f.U.idx.data(), f.U.val.data()}, f.D.data()};
    double direct_apply = best_of(repeats, [&] {
        for (int k = 0; k < applies; ++k) tri(b.data(), x1.data());
    }) / applies;

    // Through the C ABI.
    schurilu_csr view{n, n, SCHURILU_INT64, SCHURILU_FLOAT64, a.ptr.data(), a.col.data(), a.val.data()};
    schurilu_ilut_options o;
    schurilu_ilut_options_init(&o);
    o.droptol[0] = o.droptol[1] = o.droptol[2] = tol;
    o.lfil[0] = o.lfil[1] = o.lfil[2] = lfil;
    double abi_factor = best_of(repeats, [&] {
        schurilu_factor *h = nullptr;
        check(schurilu_ilut(&view, &o, &h));
        schurilu_factor_free(h);
    });
    schurilu_factor *h = nullptr;
    check(schurilu_ilut(&view, &o, &h));
    schurilu_op *op = nullptr;
    check(schurilu_op_from_factor(h, 0, &op));
    double abi_apply = best_of(repeats, [&] {
        for (int k = 0; k < applies; ++k) check(schurilu_op_apply(op, b.data(), x2.data()));
    }) / applies;

    const bool identical = std::memcmp(x1.data(), x2.data(), n * sizeof(double)) == 0;
    std::printf("n = %lld, nnz(A) = %lld, nnz(L+U) = %lld\n", (long long)n, (long long)a.ptr[n],
                (long long)(f.L.idx.size() + f.U.idx.size()));
    std::printf("%-10s %14s %14s %10s\n", "", "direct C++", "C ABI", "overhead");
    std::printf("%-10s %12.3f ms %12.3f ms %9.2f%%\n", "factor", direct_factor * 1e3, abi_factor * 1e3,
                100 * (abi_factor / direct_factor - 1));
    std::printf("%-10s %12.3f ms %12.3f ms %9.2f%%\n", "apply", direct_apply * 1e3, abi_apply * 1e3,
                100 * (abi_apply / direct_apply - 1));
    std::printf("solutions bitwise identical: %s\n", identical ? "yes" : "NO");
    schurilu_op_free(op);
    schurilu_factor_free(h);
    return identical ? 0 : 1;
}
