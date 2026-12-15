#pragma once

#include "krylov.hpp"

namespace schurilu {

template <class T> struct Correction {
    idx_t n, rank;
    const T *Z, *G;
    real_t<T> shift;
    Executor exec;
    std::vector<T> coefficients, weights, omitted;

    Correction(idx_t n, idx_t rank, const T *Z, const T *G, real_t<T> shift, Executor exec)
        : n(n), rank(rank), Z(Z), G(G), shift(shift), exec(exec),
          coefficients(rank), weights(rank), omitted(n) {}

    void project(const T *x) {
        exec.rows(rank, Executor::grain(n), [&](idx_t j) {
            coefficients[j] = krylov::dot(Z + j * n, x, n);
        });
    }

    void subtract(T *x) {
        exec.ranges(n, Executor::grain(rank), [&](idx_t first, idx_t last) {
            for (idx_t j = 0; j < rank; ++j)
                krylov::axpy(x + first, -coefficients[j], Z + j * n + first, last - first);
        });
    }

    void operator()(const T *x, T *y) {
        if (rank == 0) {
            exec.rows(n, Executor::vector_grain, [&](idx_t i) { y[i] = x[i] * shift; });
            return;
        }
        project(x);
        for (idx_t j = 0; j < rank; ++j) {
            T a = 0;
            for (idx_t k = 0; k < rank; ++k) a += mul(G[j * rank + k], coefficients[k]);
            weights[j] = a;
        }
        exec.ranges(n, Executor::grain(rank), [&](idx_t first, idx_t last) {
            std::fill(y + first, y + last, T(0));
            for (idx_t j = 0; j < rank; ++j)
                krylov::axpy(y + first, weights[j], Z + j * n + first, last - first);
        });
        if (rank == n) return;
        std::copy_n(x, n, omitted.data());
        subtract(omitted.data());
        if (shift != 1) {
            project(omitted.data());
            subtract(omitted.data());
        }
        krylov::axpy(y, T(shift), omitted.data(), n);
    }
};

template <class T>
Action<T> gemslr_level(Action<T> B, Csr<T> E, Csr<T> F, Action<T> next, Correction<T> correction) {
    return [B = std::move(B), E, F, next = std::move(next), correction = std::move(correction),
            rhs = std::vector<T>(E.rows), corrected = std::vector<T>(E.rows),
            tmp = std::vector<T>(F.rows), update = std::vector<T>(F.rows)]
           (const T *x, T *y) mutable {
        const idx_t k = F.rows;
        if (k) B(x, y);
        if (!E.rows) return;
        std::copy_n(x + k, E.rows, rhs.data());
        E(y, rhs.data(), true);
        correction(rhs.data(), corrected.data());
        next(corrected.data(), y + k);
        if (k) {
            F(y + k, tmp.data());
            B(tmp.data(), update.data());
            for (idx_t i = 0; i < k; ++i) y[i] -= update[i];
        }
    };
}

template <class T>
Action<T> schur_error(Action<T> B, Csr<T> E, Csr<T> F, Action<T> next, Csr<T> C) {
    return [B = std::move(B), E, F, next = std::move(next), C,
            cx = std::vector<T>(E.rows), tmp = std::vector<T>(F.rows),
            z = std::vector<T>(F.rows), update = std::vector<T>(E.rows)]
           (const T *x, T *y) mutable {
        next(x, cx.data());
        std::copy_n(x, E.rows, y);
        C(cx.data(), y, true);
        if (F.rows) {
            F(cx.data(), tmp.data());
            B(tmp.data(), z.data());
            E(z.data(), update.data());
            for (idx_t i = 0; i < E.rows; ++i) y[i] += update[i];
        }
    };
}

} // namespace schurilu
