#pragma once

#include "block.hpp"
#include <functional>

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

template <class T> struct Csr {
    idx_t rows;
    const idx_t *ptr, *col;
    const T *val;

    void operator()(const T *x, T *y, idx_t w = 1) const { multiply(x, y, w, false); }
    void subtract(const T *x, T *y, idx_t w = 1) const { multiply(x, y, w, true); }

private:
    void multiply(const T *x, T *y, idx_t w, bool subtract) const {
        if (w != 1) return csr_multiply(rows, ptr, col, val, x, y, w, subtract);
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

    void forward(T *y, idx_t w) const { lower_solve(k, k < n, L.ptr, L.col, L.val, y, w); }
    void backward(T *y, idx_t w) const { upper_solve(k, k < n, U.ptr, U.col, U.val, D, y, w); }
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
    Triangles<T> f{};
    Csr<T> E{}, F{};
    const idx_t *p = nullptr, *q = nullptr;
    const double *d1 = nullptr, *d2 = nullptr;
    std::vector<T> rhs, z;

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
                for (idx_t i = 0; i < n; ++i) std::copy_n(x + p[i] * w, w, &rhs[i * w]);
            }
            if (q) z.resize(n * w);
            ix = p ? rhs.data() : x, iy = q ? z.data() : y;
            break;
        case Scale:
            rhs.resize(n * w);
            z.resize(n * w);
            for (idx_t i = 0; i < n; ++i) {
                T *r = &rhs[(p ? p[i] : i) * w];
                for (idx_t j = 0; j < w; ++j)
                    r[j] = d1 ? x[i * w + j] * real_t<T>(d1[i]) : x[i * w + j];
            }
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
                for (idx_t i = 0; i < n; ++i) std::copy_n(&z[i * w], w, y + q[i] * w);
            break;
        case Scale:
            for (idx_t i = 0; i < n; ++i) {
                const T *v = &z[(q ? q[i] : i) * w];
                for (idx_t j = 0; j < w; ++j)
                    y[i * w + j] = d2 ? v[j] * real_t<T>(d2[i]) : v[j];
            }
            break;
        }
    }
};

template <class T> Stage<T> schur_stage(Triangles<T> f, Csr<T> E, Csr<T> F, bool arms) {
    Stage<T> s{arms ? Stage<T>::Arms : Stage<T>::Schur, f.n};
    s.f = f, s.E = E, s.F = F;
    return s;
}

template <class T> Stage<T> order_stage(idx_t n, const idx_t *p, const idx_t *q) {
    Stage<T> s{Stage<T>::Permute, n};
    s.p = p, s.q = q;
    return s;
}

template <class T>
Stage<T> scale_stage(idx_t n, const idx_t *p, const idx_t *q, const double *d1, const double *d2) {
    Stage<T> s{Stage<T>::Scale, n};
    s.p = p, s.q = q, s.d1 = d1, s.d2 = d2;
    return s;
}

template <class T> Action<T> chain(std::vector<Stage<T>> stages, Action<T> inner) {
    if (stages.empty()) return inner;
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
