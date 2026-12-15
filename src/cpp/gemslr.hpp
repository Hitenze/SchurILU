#pragma once

#include "krylov.hpp"

namespace schurilu {

template <class T> struct Correction {
    idx_t n, rank;
    const T *Z, *G;
    real_t<T> shift;
    std::vector<T> coefficients, omitted;

    Correction(idx_t n, idx_t rank, const T *Z, const T *G, real_t<T> shift)
        : n(n), rank(rank), Z(Z), G(G), shift(shift), coefficients(rank), omitted(n) {}

    void operator()(const T *x, T *y) {
        using krylov::dot;
        using krylov::axpy;
        if (rank == 0) {
            for (idx_t i = 0; i < n; ++i) y[i] = x[i] * shift;
            return;
        }
        for (idx_t j = 0; j < rank; ++j)
            coefficients[j] = dot(Z + j * n, x, n);
        std::fill_n(y, n, T(0));
        for (idx_t j = 0; j < rank; ++j) {
            T a = 0;
            for (idx_t k = 0; k < rank; ++k) a += mul(G[j * rank + k], coefficients[k]);
            axpy(y, a, Z + j * n, n);
        }
        if (rank == n) return;
        std::copy_n(x, n, omitted.data());
        for (idx_t j = 0; j < rank; ++j)
            axpy(omitted.data(), -coefficients[j], Z + j * n, n);
        // Reproject before a potentially large shift amplifies roundoff.
        if (shift != 1) {
            for (idx_t j = 0; j < rank; ++j)
                coefficients[j] = dot(Z + j * n, omitted.data(), n);
            for (idx_t j = 0; j < rank; ++j)
                axpy(omitted.data(), -coefficients[j], Z + j * n, n);
        }
        axpy(y, T(shift), omitted.data(), n);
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

// I - (C - E B^{-1} F) M_C, where M_C is the next level's inverse action.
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
