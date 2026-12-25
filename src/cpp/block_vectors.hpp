#pragma once

// Vector operations on each column of a block stored by rows (see block.hpp).
// Results equal dot, length and axpy on that column.

#include "krylov.hpp"

namespace schurilu::krylov {

// Sums over n rows of term(i, j, sum) in the order of sum_terms.
template <idx_t P, class W, class Term> inline void sum_columns(idx_t n, W *out, Term term) {
    W sums[4][P] = {};
    idx_t i = 0;
    for (; i + 3 < n; i += 4)
        for (int l = 0; l < 4; ++l)
            for (idx_t j = 0; j < P; ++j) sums[l][j] += term(i + l, j);
    for (idx_t j = 0; j < P; ++j)
        out[j] = (sums[0][j] + sums[2][j]) + (sums[1][j] + sums[3][j]);
    for (; i < n; ++i)
        for (idx_t j = 0; j < P; ++j) out[j] += term(i, j);
}

// out[j] = dot_sum(X[:, j], Y[:, j]), before rounding to T
template <class T> void column_dot_sums(const T *X, const T *Y, idx_t n, idx_t w, Wide<T> *out) {
    using W = Wide<T>;
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        const T *x = X + offset, *y = Y + offset;
        sum_columns<P>(n, out + offset, [=](idx_t i, idx_t j) {
            return mul(conjv(W(x[i * w + j])), W(y[i * w + j]));
        });
    });
}

// out[j] = dot(X[:, j], Y[:, j])
template <class T> void column_dots(const T *X, const T *Y, idx_t n, idx_t w, T *out) {
    using W = Wide<T>;
    std::vector<W> sums(w);
    column_dot_sums(X, Y, n, w, sums.data());
    for (idx_t j = 0; j < w; ++j) out[j] = T(sums[j]);
}

// out[j] = squares(X[:, j])
template <class T> void column_squares(const T *X, idx_t n, idx_t w, double *out) {
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        const T *x = X + offset;
        sum_columns<P>(n, out + offset, [=](idx_t i, idx_t j) {
            double a = std::real(x[i * w + j]), b = std::imag(x[i * w + j]);
            return a * a + b * b;
        });
    });
}

// Column sums in the tiles of Tiles (krylov.hpp): under schurilu.parallel and for
// n >= 65536, f(first, size, partial) sums rows [first, first + size) and the tile sums are
// added in tile order. A column then gets the same bits as the one-vector solvers, at any
// thread count. Serial solves sum in one piece.
template <class W, class F>
void tiled_columns(idx_t n, idx_t w, Executor exec, W *out, const F &f) {
    constexpr idx_t tile = 8192;
    if (!exec || n < 65536) return f(idx_t(0), n, out);
    const idx_t count = (n + tile - 1) / tile;
    std::vector<W> partial(count * w);
    const Executor run = exec && n >= tile * exec.threads() ? exec : Executor{};
    run.rows(count, 1, [&](idx_t t) {
        const idx_t first = t * tile;
        f(first, std::min(tile, n - first), partial.data() + t * w);
    });
    for (idx_t j = 0; j < w; ++j) {
        W total = W(0);
        for (idx_t t = 0; t < count; ++t) total = total + partial[t * w + j];
        out[j] = total;
    }
}

// column_dots with the tiles of the one-vector solvers.
template <class T>
void tiled_dots(const T *X, const T *Y, idx_t n, idx_t w, T *out, Executor exec) {
    using W = Wide<T>;
    std::vector<W> sums(w);
    tiled_columns<W>(n, w, exec, sums.data(), [&](idx_t first, idx_t size, W *s) {
        column_dot_sums(X + first * w, Y + first * w, size, w, s);
    });
    for (idx_t j = 0; j < w; ++j) out[j] = T(sums[j]);
}

// column_lengths with the tiles of the one-vector solvers.
template <class T> void tiled_lengths(const T *X, idx_t n, idx_t w, double *out, Executor exec) {
    tiled_columns<double>(n, w, exec, out, [&](idx_t first, idx_t size, double *s) {
        column_squares(X + first * w, size, w, s);
    });
    std::vector<T> column;
    for (idx_t j = 0; j < w; ++j) {
        double &sum = out[j];
        if (std::isnan(sum)) continue;
        if (sum >= std::numeric_limits<double>::min() && std::isfinite(sum)) {
            sum = std::sqrt(sum);
        } else {
            column.resize(n);
            for (idx_t i = 0; i < n; ++i) column[i] = X[i * w + j];
            sum = row_norm2(column.data(), n);
        }
    }
}

// out[j] = dot(z, Y[:, j])
template <class T> void vector_dots(const T *z, const T *Y, idx_t n, idx_t w, T *out) {
    using W = Wide<T>;
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        const T *y = Y + offset;
        W sums[P];
        sum_columns<P>(n, sums, [=](idx_t i, idx_t j) {
            return mul(conjv(W(z[i])), W(y[i * w + j]));
        });
        for (idx_t j = 0; j < P; ++j) out[offset + j] = T(sums[j]);
    });
}

// out[j] = length(X[:, j])
template <class T> void column_lengths(const T *X, idx_t n, idx_t w, double *out) {
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        const T *x = X + offset;
        sum_columns<P>(n, out + offset, [=](idx_t i, idx_t j) {
            double a = std::real(x[i * w + j]), b = std::imag(x[i * w + j]);
            return a * a + b * b;
        });
    });
    std::vector<T> column;
    for (idx_t j = 0; j < w; ++j) {
        double &sum = out[j];
        if (std::isnan(sum)) continue;
        if (sum >= std::numeric_limits<double>::min() && std::isfinite(sum)) {
            sum = std::sqrt(sum);
        } else {
            column.resize(n);
            for (idx_t i = 0; i < n; ++i) column[i] = X[i * w + j];
            sum = row_norm2(column.data(), n);
        }
    }
}

// Y[:, j] += a[j] * X[:, j]
template <class T> void column_axpy(T *Y, const T *a, const T *X, idx_t n, idx_t w) {
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        T c[P];
        std::copy_n(a + offset, P, c);
        for (idx_t i = 0; i < n; ++i) {
            const T *x = X + i * w + offset;
            T *y = Y + i * w + offset;
            for (idx_t j = 0; j < P; ++j) y[j] += mul(c[j], x[j]);
        }
    });
}

// Y[:, j] += a[j] * z
template <class T> void vector_axpy(T *Y, const T *a, const T *z, idx_t n, idx_t w) {
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        T c[P];
        std::copy_n(a + offset, P, c);
        for (idx_t i = 0; i < n; ++i) {
            auto y = Lanes<T, P>::load(Y + i * w + offset);
            y.add(z[i], c);
            y.store(Y + i * w + offset);
        }
    });
}

} // namespace schurilu::krylov
