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

template <class T> struct Stage;
// ARMS level steps; defined in arms_solve.hpp.
template <class T> void arms_down(Stage<T> &s, const T *x, T *y);
template <class T> void arms_up(Stage<T> &s, T *y);

// One level of a nested solve. A chain of levels runs in two loops, not by
// recursion, so deep hierarchies (thousands of ARMS levels) fit any stack.
template <class T> struct Stage {
    enum Kind { Schur, Arms, Permute, Scale } kind;
    idx_t n;
    Triangles<T> f{0, 0, {}, {}, nullptr};
    Csr<T> E{}, F{};
    const idx_t *p = nullptr, *q = nullptr;
    const double *d1 = nullptr, *d2 = nullptr;
    Executor exec{};
    std::vector<T> rhs, z;

    void allocate() {
        switch (kind) {
        case Schur: rhs.resize(E.rows); break;
        case Arms: rhs.resize(E.rows), z.resize(f.k); break;
        case Permute: rhs.resize(p ? n : 0), z.resize(q ? n : 0); break;
        case Scale: rhs.resize(n), z.resize(n); break;
        }
    }

    // Prepare the inner right-hand side ix and where the inner result goes, iy.
    void down(const T *x, T *y, const T *&ix, T *&iy) {
        const idx_t k = f.k;
        switch (kind) {
        case Schur:
            std::copy_n(x, k, y);
            f.forward(y);
            std::copy_n(x + k, E.rows, rhs.data());
            E(y, rhs.data(), true);
            ix = rhs.data(), iy = y + k;
            break;
        case Arms:
            arms_down(*this, x, y);
            ix = rhs.data(), iy = y + k;
            break;
        case Permute:
            if (p) exec.rows(n, Executor::vector_grain, [&](idx_t i) { rhs[i] = x[p[i]]; });
            ix = p ? rhs.data() : x, iy = q ? z.data() : y;
            break;
        case Scale:
            exec.rows(n, Executor::vector_grain, [&](idx_t i) {
                rhs[p ? p[i] : i] = d1 ? x[i] * real_t<T>(d1[i]) : x[i];
            });
            ix = rhs.data(), iy = z.data();
            break;
        }
    }

    void up(T *y) {
        switch (kind) {
        case Schur:
            F(y + f.k, y, true);
            f.backward(y);
            break;
        case Arms:
            arms_up(*this, y);
            break;
        case Permute:
            if (q) exec.rows(n, Executor::vector_grain, [&](idx_t i) { y[q[i]] = z[i]; });
            break;
        case Scale:
            exec.rows(n, Executor::vector_grain, [&](idx_t i) {
                T v = z[q ? q[i] : i];
                y[i] = d2 ? v * real_t<T>(d2[i]) : v;
            });
            break;
        }
    }
};

template <class T> Stage<T> schur_stage(Triangles<T> f, Csr<T> E, Csr<T> F, bool arms) {
    Stage<T> s{arms ? Stage<T>::Arms : Stage<T>::Schur, f.n};
    s.f = f, s.E = E, s.F = F;
    return s;
}

template <class T>
Stage<T> order_stage(idx_t n, const idx_t *p, const idx_t *q, Executor exec) {
    Stage<T> s{Stage<T>::Permute, n};
    s.p = p, s.q = q, s.exec = exec;
    return s;
}

template <class T>
Stage<T> scale_stage(idx_t n, const idx_t *p, const idx_t *q, const double *d1, const double *d2,
                     Executor exec) {
    Stage<T> s{Stage<T>::Scale, n};
    s.p = p, s.q = q, s.d1 = d1, s.d2 = d2, s.exec = exec;
    return s;
}

template <class T> Action<T> chain(std::vector<Stage<T>> stages, Action<T> inner) {
    if (stages.empty()) return inner;
    // Work vectors are allocated innermost level first, the order the nested
    // closures used; the solve speed is sensitive to their placement.
    for (size_t i = stages.size(); i-- > 0;) stages[i].allocate();
    std::vector<T *> ys(stages.size());
    return [stages = std::move(stages), inner = std::move(inner),
            ys = std::move(ys)](const T *x, T *y) mutable {
        for (size_t i = 0; i < stages.size(); ++i) {
            ys[i] = y;
            stages[i].down(x, y, x, y);
        }
        inner(x, y);
        for (size_t i = stages.size(); i-- > 0;) stages[i].up(ys[i]);
    };
}

} // namespace schurilu
