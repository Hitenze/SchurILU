#pragma once

#include "ilu.hpp"
#include "levels.hpp"
#include <functional>
#include <memory>

namespace schurilu {

template <class T> using Action = std::function<void(const T *, T *)>;

template <class T> struct Csr {
    idx_t rows;
    const idx_t *ptr, *col;
    const T *val;
    Executor exec{};

    void operator()(const T *x, T *y, bool subtract = false) const {
        const idx_t grain = exec && rows
            ? std::max<idx_t>(128, Executor::grain(1 + ptr[rows] / rows)) : rows;
        exec.rows(rows, grain, [&](idx_t i) {
            T sum = 0;
            for (idx_t j = ptr[i]; j < ptr[i + 1]; ++j)
                sum += mul(val[j], x[col[j]]);
            y[i] = subtract ? y[i] - sum : sum;
        });
    }
};

template <class T> struct Triangles {
    idx_t n, k;
    Csr<T> L, U;
    const T *D;

    std::shared_ptr<const Sweep> lower, upper;
    std::shared_ptr<const Levels> domains;

    Triangles(idx_t n, idx_t k, Csr<T> l, Csr<T> u, const T *d)
        : n(n), k(k), L(l), U(u), D(d) {
        if (L.exec) {
            lower = triangular_sweep(k, L.ptr, L.col, true);
            upper = triangular_sweep(k, U.ptr, U.col, false);
            if (k >= 4096 && (!lower || !upper || lower->levels.ptr.size() > 8)) {
                domains = subdomains(elimination_tree(k, L.ptr, L.col, U.ptr, U.col));
                if (domains) {
                    lower.reset();
                    upper.reset();
                }
            }
        }
    }

    template <bool Forward> void solve(T *y) const {
        const auto &wave = Forward ? lower : upper;
        if ((!domains && !wave) || L.exec.threads() == 1) {
            if constexpr (Forward) lower_solve(k, k < n, L.ptr, L.col, L.val, y);
            else upper_solve(k, k < n, U.ptr, U.col, U.val, D, y);
            return;
        }
        auto row = [&](idx_t i) {
            if constexpr (Forward) lower_row(i, k, k < n, L.ptr, L.col, L.val, y);
            else upper_row(i, k, k < n, U.ptr, U.col, U.val, D, y);
        };
        if (domains) {
            auto block = [&](idx_t i) {
                const auto &d = *domains;
                if constexpr (Forward) {
                    for (idx_t j = d.ptr[i]; j < d.ptr[i + 1]; ++j) row(d.order[j]);
                } else {
                    for (idx_t j = d.ptr[i + 1]; j > d.ptr[i]; --j) row(d.order[j - 1]);
                }
            };
            if constexpr (!Forward) block(0);
            L.exec.rows(domains->ptr.size() - 2, 1, [&](idx_t i) { block(i + 1); });
            if constexpr (Forward) block(0);
            return;
        }
        wave->levels.each([&](const idx_t *order, idx_t count) {
            L.exec.rows(count, wave->grain, [&](idx_t j) {
                wave->levels.template visit<Forward>(order[j], row);
            });
        });
    }

    void forward(T *y) const { solve<true>(y); }
    void backward(T *y) const { solve<false>(y); }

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
Action<T> permuted(idx_t n, const idx_t *p, const idx_t *q, Action<T> inner, Executor exec) {
    return [n, p, q, exec, inner = std::move(inner), rhs = std::vector<T>(p ? n : 0),
            z = std::vector<T>(q ? n : 0)](const T *x, T *y) mutable {
        if (p)
            exec.rows(n, Executor::vector_grain, [&](idx_t i) { rhs[i] = x[p[i]]; });
        inner(p ? rhs.data() : x, q ? z.data() : y);
        if (q)
            exec.rows(n, Executor::vector_grain, [&](idx_t i) { y[q[i]] = z[i]; });
    };
}

template <class T>
Action<T> scaled_order(idx_t n, const idx_t *p, const idx_t *q, const double *d1,
                       const double *d2, Action<T> inner, Executor exec) {
    return [=, inner = std::move(inner), rhs = std::vector<T>(n), z = std::vector<T>(n)]
           (const T *x, T *y) mutable {
        exec.rows(n, Executor::vector_grain, [&](idx_t i) {
            rhs[p ? p[i] : i] = d1 ? x[i] * real_t<T>(d1[i]) : x[i];
        });
        inner(rhs.data(), z.data());
        exec.rows(n, Executor::vector_grain, [&](idx_t i) {
            T v = z[q ? q[i] : i];
            y[i] = d2 ? v * real_t<T>(d2[i]) : v;
        });
    };
}

} // namespace schurilu
