#pragma once

#include "block_vectors.hpp"

namespace schurilu {

template <class T> struct Correction {
    idx_t n, rank;
    const T *Z, *G;
    real_t<T> shift;
    Executor exec;
    std::vector<T> coefficients, weights, omitted;

    Correction(idx_t n, idx_t rank, const T *Z, const T *G, real_t<T> shift, Executor exec = {})
        : n(n), rank(rank), Z(Z), G(G), shift(shift), exec(exec) {}

    // coefficients[j * w + c] = dot(Z_j, v[:, c]); one thread per basis vector.
    void project(const T *v, idx_t w) {
        exec.rows(rank, Executor::grain(n * w), [&](idx_t j) {
            krylov::vector_dots(Z + j * n, v, n, w, &coefficients[j * w]);
        });
    }

    // v[:, c] += sum_j a[j * w + c] Z_j, rows split among threads, j in order.
    void accumulate(T *v, const T *a, idx_t w) {
        exec.ranges(n, Executor::grain(rank * w), [&](idx_t first, idx_t last) {
            for (idx_t j = 0; j < rank; ++j)
                krylov::vector_axpy(v + first * w, a + j * w, Z + j * n + first, last - first, w);
        });
    }

    void deflate(T *v, idx_t w) {
        for (idx_t i = 0; i < rank * w; ++i) weights[i] = -coefficients[i];
        accumulate(v, weights.data(), w);
    }

    void operator()(const T *x, T *y, idx_t w) {
        if (rank == 0) {
            exec.rows(n * w, Executor::vector_grain, [&](idx_t i) { y[i] = x[i] * shift; });
            return;
        }
        coefficients.resize(rank * w);
        weights.resize(rank * w);
        project(x, w);
        for (idx_t j = 0; j < rank; ++j)
            for (idx_t c = 0; c < w; ++c) {
                T a = 0;
                for (idx_t k = 0; k < rank; ++k) a += mul(G[j * rank + k], coefficients[k * w + c]);
                weights[j * w + c] = a;
            }
        exec.ranges(n, Executor::vector_grain, [&](idx_t first, idx_t last) {
            std::fill(y + first * w, y + last * w, T(0));
        });
        accumulate(y, weights.data(), w);
        if (rank == n) return;
        omitted.resize(n * w);
        std::copy_n(x, n * w, omitted.data());
        deflate(omitted.data(), w);
        if (shift != 1) {
            project(omitted.data(), w);
            deflate(omitted.data(), w);
        }
        exec.ranges(n * w, Executor::vector_grain, [&](idx_t first, idx_t last) {
            krylov::axpy(y + first, T(shift), omitted.data() + first, last - first);
        });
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
