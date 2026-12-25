#pragma once

// Kernels for w right-hand sides stored by rows: column j of row i is X[i * w + j].
// Every column gets the operations of the one-vector kernels in the same order.

#include "simd.hpp"

namespace schurilu {

template <idx_t P> using width_t = std::integral_constant<idx_t, P>;

// Call f(offset, width) on groups of at most 8 columns, the width being a constant.
template <class F> inline void for_groups(idx_t w, F f) {
    idx_t j = 0;
    for (; j + 8 <= w; j += 8) f(j, width_t<8>{});
    switch (w - j) {
    case 1: f(j, width_t<1>{}); break;
    case 2: f(j, width_t<2>{}); break;
    case 3: f(j, width_t<3>{}); break;
    case 4: f(j, width_t<4>{}); break;
    case 5: f(j, width_t<5>{}); break;
    case 6: f(j, width_t<6>{}); break;
    case 7: f(j, width_t<7>{}); break;
    }
}

// P entries of one row, held in registers while the row accumulates.
template <class T, idx_t P> struct Lanes {
    T a[P];

    static Lanes zero() {
        Lanes s;
        for (idx_t j = 0; j < P; ++j) s.a[j] = T(0);
        return s;
    }
    static Lanes load(const T *x) {
        Lanes s;
        for (idx_t j = 0; j < P; ++j) s.a[j] = x[j];
        return s;
    }
    void store(T *y) const {
        for (idx_t j = 0; j < P; ++j) y[j] = a[j];
    }
    void add(T v, const T *x) {
        for (idx_t j = 0; j < P; ++j) a[j] += v * x[j];
    }
    template <Contraction M> void subtract(T v, const T *x) {
        for (idx_t j = 0; j < P; ++j) a[j] -= v * x[j];
    }
};

template <class R, idx_t P> struct Lanes<std::complex<R>, P> {
    using T = std::complex<R>;
    using V = simd::Pair<R>;
    static constexpr idx_t full = P / V::size, count = (P + V::size - 1) / V::size;
    V a[count];

    static V get(const T *x, idx_t k) {
        return k < full ? V::load(x + k * V::size) : V::load_one(x + k * V::size);
    }
    static Lanes zero() {
        Lanes s;
        for (idx_t k = 0; k < count; ++k) s.a[k] = V::splat(R(0));
        return s;
    }
    static Lanes load(const T *x) {
        Lanes s;
        for (idx_t k = 0; k < count; ++k) s.a[k] = get(x, k);
        return s;
    }
    void store(T *y) const {
        for (idx_t k = 0; k < full; ++k) a[k].store(y + k * V::size);
        if constexpr (count > full) a[full].store_one(y + full * V::size);
    }
    void add(T v, const T *x) {
        const V re = V::splat(v.real()), im = V::alternate(v.imag());
        for (idx_t k = 0; k < count; ++k) {
            const V t = get(x, k);
            a[k] = a[k] + (re * t + im * t.swap());
        }
    }
    // The product is scalar_mul(v, x[j]).
    template <Contraction M> void subtract(T v, const T *x) {
        const V re = V::splat(v.real()), im = V::alternate(v.imag());
        for (idx_t k = 0; k < count; ++k) {
            const V t = get(x, k);
            if constexpr (M == Contraction::none)
                a[k] = a[k] - (re * t + im * t.swap());
            else if constexpr (M == Contraction::first)
                a[k] = a[k] - V::fma(re, t, im * t.swap());
            else
                a[k] = a[k] - V::fma(im, t.swap(), re * t);
        }
    }
};

template <Contraction M> using contraction_t = std::integral_constant<Contraction, M>;

template <class T, class F> inline void with_contraction(F f) {
    if constexpr (is_complex<T>::value) {
        const auto mode = scalar_fma<real_t<T>>;
        if (mode == Contraction::first) return f(contraction_t<Contraction::first>{});
        if (mode == Contraction::second) return f(contraction_t<Contraction::second>{});
    }
    f(contraction_t<Contraction::none>{});
}

// Call f(offset, width, contraction) on groups of columns, for the triangular solves.
template <class T, class F> inline void for_solve_groups(idx_t w, F f) {
    with_contraction<T>([&](auto mode) {
        for_groups(w, [&](idx_t offset, auto width) { f(offset, width, mode); });
    });
}

// Rows [begin, end) of Y = A X, or Y -= A X.
template <class T, class I>
void csr_multiply_rows(idx_t begin, idx_t end, const I *ptr, const I *col, const T *val,
                       const T *X, T *Y, idx_t w, bool subtract = false) {
    for_groups(w, [&](idx_t offset, auto width) {
        constexpr idx_t P = width();
        const T *x = X + offset;
        T *y = Y + offset;
        for (idx_t i = begin; i < end; ++i) {
            auto sum = Lanes<T, P>::zero();
            for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]); ++k) sum.add(val[k], x + col[k] * w);
            if (subtract) {
                T s[P];
                sum.store(s);
                for (idx_t j = 0; j < P; ++j) y[i * w + j] -= s[j];
            } else {
                sum.store(y + i * w);
            }
        }
    });
}

// Y = A X, or Y -= A X.
template <class T, class I>
void csr_multiply(idx_t rows, const I *ptr, const I *col, const T *val, const T *X, T *Y,
                  idx_t w, bool subtract = false) {
    csr_multiply_rows(idx_t(0), rows, ptr, col, val, X, Y, w, subtract);
}

// Y = A X for a dense n x n matrix stored by rows.
template <class T> void dense_multiply(const T *A, idx_t n, const T *X, T *Y, idx_t w) {
    for_groups(w, [&](idx_t offset, auto width) {
        const T *x = X + offset;
        for (idx_t i = 0; i < n; ++i) {
            auto sum = Lanes<T, width()>::zero();
            for (idx_t j = 0; j < n; ++j) sum.add(A[i * n + j], x + j * w);
            sum.store(Y + i * w + offset);
        }
    });
}

// Y = L^H (L X).
template <class T, class I>
void normal_multiply(idx_t n, const I *ptr, const I *col, const T *val, const T *X, T *Y,
                     idx_t w) {
    std::fill_n(Y, n * w, T(0));
    for_groups(w, [&](idx_t offset, auto width) {
        using Row = Lanes<T, width()>;
        const T *x = X + offset;
        T *y = Y + offset;
        for (idx_t i = 0; i < n; ++i) {
            auto sum = Row::zero();
            for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]); ++k) sum.add(val[k], x + col[k] * w);
            T s[width()];
            sum.store(s);
            for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]); ++k) {
                auto row = Row::load(y + col[k] * w);
                row.add(conjv(val[k]), s);
                row.store(y + col[k] * w);
            }
        }
    });
}

template <class T, class I>
void lower_solve(idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La, T *X,
                 idx_t w) {
    if (w == 1) return lower_solve(m, restrict_cols, Lp, Lj, La, X);
    for_solve_groups<T>(w, [&](idx_t offset, auto width, auto mode) {
        constexpr Contraction M = decltype(mode)::value;
        T *x = X + offset;
        for (idx_t i = 0; i < m; ++i) {
            auto y = Lanes<T, width()>::load(x + i * w);
            for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
                const idx_t j = Lj[k];
                if (restrict_cols && j >= m) continue;
                y.template subtract<M>(La[k], x + j * w);
            }
            y.store(x + i * w);
        }
    });
}

template <class T, class I>
void upper_solve(idx_t m, bool restrict_cols, const I *Up, const I *Uj, const T *Ua,
                 const T *D, T *X, idx_t w) {
    if (w == 1) return upper_solve(m, restrict_cols, Up, Uj, Ua, D, X);
    for_solve_groups<T>(w, [&](idx_t offset, auto width, auto mode) {
        constexpr idx_t P = width();
        constexpr Contraction M = decltype(mode)::value;
        T *x = X + offset;
        for (idx_t i = m - 1; i >= 0; --i) {
            auto y = Lanes<T, P>::load(x + i * w);
            for (idx_t k = Up[i]; k < idx_t(Up[i + 1]); ++k) {
                const idx_t j = Uj[k];
                if (restrict_cols && j >= m) continue;
                y.template subtract<M>(Ua[k], x + j * w);
            }
            T s[P];
            y.store(s);
            for (idx_t j = 0; j < P; ++j) x[i * w + j] = scalar_mul(s[j], D[i]);
        }
    });
}

// Row i of the block sweeps above, for the parallel level schedules. Each entry
// gets the same operations as in lower_solve / upper_solve with w columns.
template <class T, class I>
inline void lower_row(idx_t i, idx_t m, bool restrict_cols, const I *Lp, const I *Lj,
                      const T *La, T *X, idx_t w) {
    if (w == 1) return lower_row(i, m, restrict_cols, Lp, Lj, La, X);
    for_solve_groups<T>(w, [&](idx_t offset, auto width, auto mode) {
        constexpr Contraction M = decltype(mode)::value;
        T *x = X + offset;
        auto y = Lanes<T, width()>::load(x + i * w);
        for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
            const idx_t j = Lj[k];
            if (restrict_cols && j >= m) continue;
            y.template subtract<M>(La[k], x + j * w);
        }
        y.store(x + i * w);
    });
}

template <class T, class I>
inline void upper_row(idx_t i, idx_t m, bool restrict_cols, const I *Up, const I *Uj,
                      const T *Ua, const T *D, T *X, idx_t w) {
    if (w == 1) return upper_row(i, m, restrict_cols, Up, Uj, Ua, D, X);
    for_solve_groups<T>(w, [&](idx_t offset, auto width, auto mode) {
        constexpr idx_t P = width();
        constexpr Contraction M = decltype(mode)::value;
        T *x = X + offset;
        auto y = Lanes<T, P>::load(x + i * w);
        for (idx_t k = Up[i]; k < idx_t(Up[i + 1]); ++k) {
            const idx_t j = Uj[k];
            if (restrict_cols && j >= m) continue;
            y.template subtract<M>(Ua[k], x + j * w);
        }
        T s[P];
        y.store(s);
        for (idx_t j = 0; j < P; ++j) x[i * w + j] = scalar_mul(s[j], D[i]);
    });
}

template <class T, class I>
void lu_solve(idx_t n, idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La,
              const I *Up, const I *Uj, const T *Ua, const T *D, const T *B, T *X, idx_t w) {
    std::copy_n(B, n * w, X);
    lower_solve(m, restrict_cols, Lp, Lj, La, X, w);
    upper_solve(m, restrict_cols, Up, Uj, Ua, D, X, w);
}

} // namespace schurilu
