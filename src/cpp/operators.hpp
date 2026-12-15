#pragma once

#include "ilu.hpp"
#include <functional>

namespace schurilu {

template <class T> using Action = std::function<void(const T *, T *)>;

template <class T> struct Csr {
    idx_t rows;
    const idx_t *ptr, *col;
    const T *val;

    void operator()(const T *x, T *y, bool subtract = false) const {
        for (idx_t i = 0; i < rows; ++i) {
            T sum = 0;
            for (idx_t j = ptr[i]; j < ptr[i + 1]; ++j)
                sum += mul(val[j], x[col[j]]);
            y[i] = subtract ? y[i] - sum : sum;
        }
    }
};

template <class T> struct Triangles {
    idx_t n, k;
    Csr<T> L, U;
    const T *D;

    void forward(T *y) const { lower_solve(k, k < n, L.ptr, L.col, L.val, y); }
    void backward(T *y) const { upper_solve(k, k < n, U.ptr, U.col, U.val, D, y); }
    void operator()(const T *x, T *y) const {
        std::copy_n(x, n, y);
        forward(y);
        backward(y);
    }
};

template <class T>
Action<T> two_level(Triangles<T> f, Csr<T> E, Csr<T> F, Action<T> inner) {
    return [f, E, F, inner = std::move(inner), rhs = std::vector<T>(E.rows)]
           (const T *x, T *y) mutable {
        std::copy_n(x, f.k, y);
        f.forward(y);
        std::copy_n(x + f.k, E.rows, rhs.data());
        E(y, rhs.data(), true);
        inner(rhs.data(), y + f.k);
        F(y + f.k, y, true);
        f.backward(y);
    };
}

template <class T>
Action<T> permuted(idx_t n, const idx_t *p, const idx_t *q, Action<T> inner) {
    return [n, p, q, inner = std::move(inner), rhs = std::vector<T>(p ? n : 0),
            z = std::vector<T>(q ? n : 0)](const T *x, T *y) mutable {
        if (p)
            for (idx_t i = 0; i < n; ++i) rhs[i] = x[p[i]];
        inner(p ? rhs.data() : x, q ? z.data() : y);
        if (q)
            for (idx_t i = 0; i < n; ++i) y[q[i]] = z[i];
    };
}

// ITSOL stores untransformed E and F, so each needs one extra triangular solve.
template <class T>
Action<T> arms_level(Triangles<T> f, Csr<T> E, Csr<T> F, Action<T> inner) {
    return [f, E, F, inner = std::move(inner), rhs = std::vector<T>(E.rows),
            z = std::vector<T>(f.k)](const T *x, T *y) mutable {
        std::copy_n(x, f.k, y);
        f.forward(y);
        std::copy_n(y, f.k, z.data());
        f.backward(z.data());
        std::copy_n(x + f.k, E.rows, rhs.data());
        E(z.data(), rhs.data(), true);
        inner(rhs.data(), y + f.k);
        F(y + f.k, z.data());
        f.forward(z.data());
        for (idx_t i = 0; i < f.k; ++i) y[i] -= z[i];
        f.backward(y);
    };
}

template <class T>
Action<T> scaled_order(idx_t n, const idx_t *p, const idx_t *q, const double *d1,
                       const double *d2, Action<T> inner) {
    return [=, inner = std::move(inner), rhs = std::vector<T>(n), z = std::vector<T>(n)]
           (const T *x, T *y) mutable {
        for (idx_t i = 0; i < n; ++i)
            rhs[p ? p[i] : i] = d1 ? x[i] * real_t<T>(d1[i]) : x[i];
        inner(rhs.data(), z.data());
        for (idx_t i = 0; i < n; ++i) {
            T v = z[q ? q[i] : i];
            y[i] = d2 ? v * real_t<T>(d2[i]) : v;
        }
    };
}

} // namespace schurilu
