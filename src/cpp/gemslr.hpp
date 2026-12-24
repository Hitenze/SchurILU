#pragma once

#include "block_vectors.hpp"

namespace schurilu {

template <class T> struct Correction {
    idx_t n, rank;
    const T *Z, *G;
    real_t<T> shift;
    std::vector<T> coefficients, a, omitted;

    Correction(idx_t n, idx_t rank, const T *Z, const T *G, real_t<T> shift)
        : n(n), rank(rank), Z(Z), G(G), shift(shift) {}

    void operator()(const T *x, T *y, idx_t w) {
        using namespace krylov;
        if (rank == 0) {
            for (idx_t i = 0; i < n * w; ++i) y[i] = x[i] * shift;
            return;
        }
        coefficients.resize(rank * w);
        a.resize(w);
        const auto project = [&](const T *v) {
            for (idx_t j = 0; j < rank; ++j)
                vector_dots(Z + j * n, v, n, w, &coefficients[j * w]);
        };
        const auto deflate = [&](T *v) {
            for (idx_t j = 0; j < rank; ++j) {
                for (idx_t c = 0; c < w; ++c) a[c] = -coefficients[j * w + c];
                vector_axpy(v, a.data(), Z + j * n, n, w);
            }
        };
        project(x);
        std::fill_n(y, n * w, T(0));
        for (idx_t j = 0; j < rank; ++j) {
            std::fill(a.begin(), a.end(), T(0));
            for (idx_t k = 0; k < rank; ++k)
                for (idx_t c = 0; c < w; ++c)
                    a[c] += mul(G[j * rank + k], coefficients[k * w + c]);
            vector_axpy(y, a.data(), Z + j * n, n, w);
        }
        if (rank == n) return;
        omitted.assign(x, x + n * w);
        deflate(omitted.data());
        if (shift != 1) {
            project(omitted.data());
            deflate(omitted.data());
        }
        axpy(y, T(shift), omitted.data(), n * w);
    }
};

template <class T>
Action<T> gemslr_level(Action<T> B, Csr<T> E, Csr<T> F, Action<T> next, Correction<T> correction) {
    return [B = std::move(B), E, F, next = std::move(next), correction = std::move(correction),
            rhs = std::vector<T>(), corrected = std::vector<T>(), tmp = std::vector<T>(),
            update = std::vector<T>()](const T *x, T *y, idx_t w) mutable {
        const idx_t k = F.rows * w, m = E.rows * w;
        if (k) B(x, y, w);
        if (!m) return;
        rhs.assign(x + k, x + k + m);
        corrected.resize(m);
        E.subtract(y, rhs.data(), w);
        correction(rhs.data(), corrected.data(), w);
        next(corrected.data(), y + k, w);
        if (k) {
            tmp.resize(k);
            update.resize(k);
            F(y + k, tmp.data(), w);
            B(tmp.data(), update.data(), w);
            for (idx_t i = 0; i < k; ++i) y[i] -= update[i];
        }
    };
}

template <class T>
Action<T> schur_error(Action<T> B, Csr<T> E, Csr<T> F, Action<T> next, Csr<T> C) {
    return [B = std::move(B), E, F, next = std::move(next), C,
            cx = std::vector<T>(), tmp = std::vector<T>(), z = std::vector<T>(),
            update = std::vector<T>()](const T *x, T *y, idx_t w) mutable {
        const idx_t k = F.rows * w, m = E.rows * w;
        cx.resize(m);
        next(x, cx.data(), w);
        std::copy_n(x, m, y);
        C.subtract(cx.data(), y, w);
        if (k) {
            tmp.resize(k);
            z.resize(k);
            update.resize(m);
            F(cx.data(), tmp.data(), w);
            B(tmp.data(), z.data(), w);
            E(z.data(), update.data(), w);
            for (idx_t i = 0; i < m; ++i) y[i] += update[i];
        }
    };
}

} // namespace schurilu
