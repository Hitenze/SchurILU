#pragma once

#include "block.hpp"
#include "levels.hpp"
#include <functional>
#include <memory>
#include <mutex>

namespace schurilu {

// Y = op(X) on w vectors stored by rows. Any w >= 1 works at each call.
template <class T> class Action {
    std::function<void(const T *, T *, idx_t)> fn;

public:
    Action() = default;
    template <class F, class = std::enable_if_t<!std::is_same_v<std::decay_t<F>, Action>>>
    Action(F f) : fn(std::move(f)) {}

    void operator()(const T *x, T *y, idx_t w = 1) const { fn(x, y, w); }
    explicit operator bool() const { return bool(fn); }
};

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

    void operator()(const T *x, T *y, idx_t w = 1) const { multiply(x, y, w, false); }
    void subtract(const T *x, T *y, idx_t w = 1) const { multiply(x, y, w, true); }

    void multiply_rows(const T *x, T *y, idx_t w, bool subtract, idx_t begin, idx_t end) const {
        if (w != 1) return csr_multiply_rows(begin, end, ptr, col, val, x, y, w, subtract);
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

    // Each row is computed by one thread with the serial arithmetic, so the result
    // does not depend on the thread count.
    void multiply(const T *x, T *y, idx_t w, bool subtract) const {
        if (!rows) return;
        const idx_t work = rows + ptr[rows];
        if (!exec || work * w < 65536 || rows < 2 || work * w < 16384 * exec.threads())
            return multiply_rows(x, y, w, subtract, 0, rows);
        // Partition the combined row and nonzero counts at whole-row boundaries.
        exec.ranges(work, std::max<idx_t>(1, 32768 / w), [&](idx_t a, idx_t b) {
            multiply_rows(x, y, w, subtract, a ? boundary(a) : 0, b == work ? rows : boundary(b));
        });
    }
};

// The conjugate transpose of a square matrix, built on first use. It is kept only once
// complete, so the next call starts over if an allocation fails.
template <class T> class Adjoint {
    std::mutex mutex;
    std::unique_ptr<const CsrBuilder<T>> built;

public:
    const CsrBuilder<T> &of(const Csr<T> &L) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!built) built = std::make_unique<const CsrBuilder<T>>(transpose(L));
        return *built;
    }

private:
    static CsrBuilder<T> transpose(const Csr<T> &L) {
        const idx_t n = L.rows;
        CsrBuilder<T> H(n);
        for (idx_t j = 0; j < L.ptr[n]; ++j) ++H.ptr[L.col[j] + 1];
        std::partial_sum(H.ptr.begin(), H.ptr.end(), H.ptr.begin());
        H.idx.resize(L.ptr[n]);
        H.val.resize(L.ptr[n]);
        auto offset = H.ptr;
        for (idx_t i = 0; i < n; ++i) {
            for (idx_t j = L.ptr[i]; j < L.ptr[i + 1]; ++j) {
                const idx_t dst = offset[L.col[j]]++;
                H.idx[dst] = i;
                H.val[dst] = conjv(L.val[j]);
            }
        }
        return H;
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

    template <bool Forward> void solve(T *y, idx_t w) const {
        idx_t threads = schedule ? L.exec.threads() : 1;
        const Schedule *s = threads > 1 ? &plan() : nullptr;
        const auto *wave = s ? (Forward ? s->lower : s->upper).get() : nullptr;
        const auto *domains = s ? s->domains.get() : nullptr;
        if (!domains && !wave) threads = 1;
        if (threads == 1) {
            if constexpr (Forward) lower_solve(k, k < n, L.ptr, L.col, L.val, y, w);
            else upper_solve(k, k < n, U.ptr, U.col, U.val, D, y, w);
            return;
        }
        // One vector takes the scalar row kernels, so the schedule loops stay as tight.
        if (w == 1)
            return sweep<Forward>(threads, domains, wave, [&](idx_t i) {
                if constexpr (Forward) lower_row(i, k, k < n, L.ptr, L.col, L.val, y);
                else upper_row(i, k, k < n, U.ptr, U.col, U.val, D, y);
            });
        sweep<Forward>(threads, domains, wave, [&](idx_t i) {
            if constexpr (Forward) lower_row(i, k, k < n, L.ptr, L.col, L.val, y, w);
            else upper_row(i, k, k < n, U.ptr, U.col, U.val, D, y, w);
        });
    }

    template <bool Forward, class Row>
    void sweep(idx_t threads, const Subdomains *domains, const Sweep *wave, const Row &row) const {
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

    void forward(T *y, idx_t w = 1) const { solve<true>(y, w); }
    void backward(T *y, idx_t w = 1) const { solve<false>(y, w); }

    void operator()(const T *x, T *y, idx_t w = 1) const {
        std::copy_n(x, n * w, y);
        forward(y, w);
        backward(y, w);
    }
};

template <class T> struct Stage;
// The ARMS steps are in arms_solve.hpp (LGPL-2.1-only).
template <class T> void arms_down(Stage<T> &s, const T *x, T *y, idx_t w);
template <class T> void arms_up(Stage<T> &s, T *y, idx_t w);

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
    void down(const T *x, T *y, const T *&ix, T *&iy, idx_t w) {
        const idx_t k = f.k * w;
        switch (kind) {
        case Schur:
            rhs.resize(E.rows * w);
            std::copy_n(x, k, y);
            f.forward(y, w);
            std::copy_n(x + k, E.rows * w, rhs.data());
            E.subtract(y, rhs.data(), w);
            ix = rhs.data(), iy = y + k;
            break;
        case Arms:
            rhs.resize(E.rows * w);
            z.resize(k);
            arms_down(*this, x, y, w);
            ix = rhs.data(), iy = y + k;
            break;
        case Permute:
            if (p) {
                rhs.resize(n * w);
                exec.rows(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t i) {
                    std::copy_n(x + p[i] * w, w, &rhs[i * w]);
                });
            }
            if (q) z.resize(n * w);
            ix = p ? rhs.data() : x, iy = q ? z.data() : y;
            break;
        case Scale:
            rhs.resize(n * w);
            z.resize(n * w);
            exec.rows(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t i) {
                T *r = &rhs[(p ? p[i] : i) * w];
                for (idx_t j = 0; j < w; ++j)
                    r[j] = d1 ? x[i * w + j] * real_t<T>(d1[i]) : x[i * w + j];
            });
            ix = rhs.data(), iy = z.data();
            break;
        }
    }

    void up(T *y, idx_t w) {
        const idx_t k = f.k * w;
        switch (kind) {
        case Schur:
            F.subtract(y + k, y, w);
            f.backward(y, w);
            break;
        case Arms:
            arms_up(*this, y, w);
            break;
        case Permute:
            if (q)
                exec.rows(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t i) {
                    std::copy_n(&z[i * w], w, y + q[i] * w);
                });
            break;
        case Scale:
            exec.rows(n, std::max<idx_t>(1, Executor::vector_grain / w), [&](idx_t i) {
                const T *v = &z[(q ? q[i] : i) * w];
                for (idx_t j = 0; j < w; ++j)
                    y[i * w + j] = d2 ? v[j] * real_t<T>(d2[i]) : v[j];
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
            ys = std::move(ys)](const T *x, T *y, idx_t w) mutable {
        for (size_t i = 0; i < stages.size(); ++i) {
            ys[i] = y;
            stages[i].down(x, y, x, y, w);
        }
        inner(x, y, w);
        for (size_t i = stages.size(); i-- > 0;) stages[i].up(ys[i], w);
    };
}

} // namespace schurilu
