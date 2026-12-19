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
            std::copy_n(x, k, y);
            f.forward(y);
            std::copy_n(y, k, z.data());
            f.backward(z.data());
            std::copy_n(x + k, E.rows, rhs.data());
            E(z.data(), rhs.data(), true);
            ix = rhs.data(), iy = y + k;
            break;
        case Permute:
            if (p)
                for (idx_t i = 0; i < n; ++i) rhs[i] = x[p[i]];
            ix = p ? rhs.data() : x, iy = q ? z.data() : y;
            break;
        case Scale:
            for (idx_t i = 0; i < n; ++i)
                rhs[p ? p[i] : i] = d1 ? x[i] * real_t<T>(d1[i]) : x[i];
            ix = rhs.data(), iy = z.data();
            break;
        }
    }

    void up(T *y) {
        const idx_t k = f.k;
        switch (kind) {
        case Schur:
            F(y + k, y, true);
            f.backward(y);
            break;
        case Arms:
            F(y + k, z.data());
            f.forward(z.data());
            for (idx_t i = 0; i < k; ++i) y[i] -= z[i];
            f.backward(y);
            break;
        case Permute:
            if (q)
                for (idx_t i = 0; i < n; ++i) y[q[i]] = z[i];
            break;
        case Scale:
            for (idx_t i = 0; i < n; ++i) {
                T v = z[q ? q[i] : i];
                y[i] = d2 ? v * real_t<T>(d2[i]) : v;
            }
            break;
        }
    }
};

template <class T> Stage<T> schur_stage(Triangles<T> f, Csr<T> E, Csr<T> F, bool arms) {
    Stage<T> s{arms ? Stage<T>::Arms : Stage<T>::Schur, f.n};
    s.f = f, s.E = E, s.F = F;
    s.rhs.resize(E.rows);
    if (arms) s.z.resize(f.k);
    return s;
}

template <class T> Stage<T> order_stage(idx_t n, const idx_t *p, const idx_t *q) {
    Stage<T> s{Stage<T>::Permute, n};
    s.p = p, s.q = q;
    s.rhs.resize(p ? n : 0);
    s.z.resize(q ? n : 0);
    return s;
}

template <class T>
Stage<T> scale_stage(idx_t n, const idx_t *p, const idx_t *q, const double *d1, const double *d2) {
    Stage<T> s{Stage<T>::Scale, n};
    s.p = p, s.q = q, s.d1 = d1, s.d2 = d2;
    s.rhs.resize(n);
    s.z.resize(n);
    return s;
}

template <class T> Action<T> chain(std::vector<Stage<T>> stages, Action<T> inner) {
    if (stages.empty()) return inner;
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
