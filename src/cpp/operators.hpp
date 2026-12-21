#pragma once

#include "ilu.hpp"
#include "levels.hpp"
#include <functional>
#include <memory>
#include <mutex>

namespace schurilu {

template <class T> using Action = std::function<void(const T *, T *)>;

template <class T>
inline void check_finite(const T *x, idx_t n, const char *message, Executor exec = {}) {
    exec.ranges(n, 32768, [&](idx_t first, idx_t last) {
        bool valid = true;
        for (idx_t i = first; i < last; ++i) valid &= finite(x[i]);
        if (!valid) throw std::invalid_argument(message);
    });
}

template <class T, class I = idx_t> struct Csr {
    idx_t rows;
    const I *ptr, *col;
    const T *val;
    Executor exec{};

    void multiply(const T *x, T *y, bool subtract, idx_t begin, idx_t end) const {
        for (idx_t i = begin; i < end; ++i) {
            T sum = 0;
            for (idx_t j = ptr[i]; j < ptr[i + 1]; ++j)
                sum += mul(val[j], x[col[j]]);
            y[i] = subtract ? y[i] - sum : sum;
        }
    }

    idx_t boundary(idx_t work) const {
        idx_t lo = 0, hi = rows;
        while (lo < hi) {
            const idx_t mid = lo + (hi - lo) / 2;
            if (ptr[mid] + mid < work) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    void operator()(const T *x, T *y, bool subtract = false) const {
        if (!rows) return;
        const idx_t work = rows + ptr[rows];
        if (!exec || work < 65536 || rows < 2 || work < 16384 * exec.threads())
            return multiply(x, y, subtract, 0, rows);
        // Partition the combined row and nonzero counts at whole-row boundaries.
        exec.ranges(work, 32768, [&](idx_t a, idx_t b) {
            multiply(x, y, subtract, a ? boundary(a) : 0, b == work ? rows : boundary(b));
        });
    }
};

template <class T> struct Triangles {
    idx_t n, k;
    Csr<T> L, U;
    const T *D;

    // Level schedules for the parallel sweeps, built on the first solve that
    // runs on more than one thread and shared by every copy of this operator.
    struct Schedule {
        std::once_flag once;
        std::shared_ptr<const Sweep> lower, upper;
        std::shared_ptr<const Subdomains> domains;
    };
    std::shared_ptr<Schedule> schedule;

    Triangles(idx_t n, idx_t k, Csr<T> l, Csr<T> u, const T *d)
        : n(n), k(k), L(l), U(u), D(d) {
        if (L.exec) schedule = std::make_shared<Schedule>();
    }

    const Schedule &plan() const {
        std::call_once(schedule->once, [this] {
            auto &s = *schedule;
            s.lower = triangular_sweep(k, L.ptr, L.col, true);
            s.upper = triangular_sweep(k, U.ptr, U.col, false);
            if (k >= 4096 && (!s.lower || !s.upper ||
                              (s.lower->levels.ptr.size() > 8 && s.lower->levels.pred.empty()))) {
                s.domains = subdomains(elimination_tree(k, L.ptr, L.col, U.ptr, U.col));
                if (s.domains) {
                    s.lower.reset();
                    s.upper.reset();
                }
            }
        });
        return *schedule;
    }

    template <bool Forward> void solve(T *y) const {
        idx_t threads = schedule ? L.exec.threads() : 1;
        const Schedule *s = threads > 1 ? &plan() : nullptr;
        const auto *wave = s ? (Forward ? s->lower : s->upper).get() : nullptr;
        const auto *domains = s ? s->domains.get() : nullptr;
        if (!domains && !wave) threads = 1;
        if (threads == 1) {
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
            // Separator chains: forward by increasing height, rows ascending; backward
            // by decreasing height, rows descending.
            const auto &sep = domains->separator;
            const idx_t heights = idx_t(sep.height_ptr.size()) - 1;
            auto separator = [&](idx_t h) {
                const idx_t first = sep.height_ptr[h], count = sep.height_ptr[h + 1] - first;
                L.exec.rows(count, 1, [&](idx_t c) {
                    const idx_t lo = sep.chain_ptr[first + c], hi = sep.chain_ptr[first + c + 1];
                    if constexpr (Forward) {
                        for (idx_t j = lo; j < hi; ++j) row(sep.rows[j]);
                    } else {
                        for (idx_t j = hi; j > lo; --j) row(sep.rows[j - 1]);
                    }
                });
            };
            if constexpr (!Forward)
                for (idx_t h = heights; h > 0; --h) separator(h - 1);
            L.exec.rows(domains->ptr.size() - 2, 1, [&](idx_t i) { block(i + 1); });
            if constexpr (Forward)
                for (idx_t h = 0; h < heights; ++h) separator(h);
            return;
        }
        if (!wave->levels.pred.empty()) {
            wave->levels.template tasks<Forward>(L.exec, threads, [&](idx_t, idx_t g) {
                wave->levels.template visit<Forward>(g, row);
            });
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
