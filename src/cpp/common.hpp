#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace schurilu {

using idx_t = std::int64_t;

template <class T> struct real_of { using type = T; };
template <class R> struct real_of<std::complex<R>> { using type = R; };
template <class T> using real_t = typename real_of<T>::type;

template <class T> struct is_complex : std::false_type {};
template <class R> struct is_complex<std::complex<R>> : std::true_type {};

template <class T> inline T conjv(T x) {
    if constexpr (is_complex<T>::value) return std::conj(x);
    return x;
}

template <class T> inline bool finite(T x) {
    return std::isfinite(std::real(x)) && std::isfinite(std::imag(x));
}

inline float absval(float x) { return std::fabs(x); }
inline double absval(double x) { return std::fabs(x); }
template <class R> inline R absval(const std::complex<R> &z) {
    return std::hypot(z.real(), z.imag());
}

inline float mul(float a, float b) { return a * b; }
inline double mul(double a, double b) { return a * b; }
template <class R>
inline std::complex<R> mul(const std::complex<R> &a, const std::complex<R> &b) {
    return std::complex<R>(a.real() * b.real() - a.imag() * b.imag(),
                           a.real() * b.imag() + a.imag() * b.real());
}

enum class Contraction { none, first, second };
template <class R> inline Contraction scalar_fma = Contraction::none;

template <class T> inline T scalar_mul(T a, T b) {
    if constexpr (is_complex<T>::value) {
        const auto mode = scalar_fma<real_t<T>>;
        if (mode == Contraction::first)
            return {std::fma(a.real(), b.real(), -a.imag() * b.imag()),
                    std::fma(a.real(), b.imag(), a.imag() * b.real())};
        if (mode == Contraction::second)
            return {std::fma(-a.imag(), b.imag(), a.real() * b.real()),
                    std::fma(a.imag(), b.real(), a.real() * b.imag())};
    }
    return mul(a, b);
}

inline float div(float a, float b) { return a / b; }
inline double div(double a, double b) { return a / b; }
template <class R>
inline std::complex<R> div(const std::complex<R> &a, const std::complex<R> &b,
                           bool fused = false) {
    const R ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    const R abs_br = std::fabs(br), abs_bi = std::fabs(bi);
    if (abs_br >= abs_bi) {
        if (abs_br == R(0) && abs_bi == R(0)) {
            return std::complex<R>(ar / abs_br, ai / abs_br);
        }
        const R rat = bi / br;
        const R scl = R(1) / (fused ? std::fma(bi, rat, br) : br + bi * rat);
        return std::complex<R>((ar + ai * rat) * scl, (ai - ar * rat) * scl);
    }
    const R rat = br / bi;
    const R scl = R(1) / (fused ? std::fma(br, rat, bi) : bi + br * rat);
    return std::complex<R>((ar * rat + ai) * scl, (ai * rat - ar) * scl);
}

template <class T> inline T reciprocal(T pivot) {
    if constexpr (is_complex<T>::value) {
        using R = real_t<T>;
        const bool fused = scalar_fma<R> != Contraction::none;
        if (std::max(std::abs(pivot.real()), std::abs(pivot.imag())) >
            std::numeric_limits<R>::max() / 2)
            return div(T(.5), pivot * R(.5), fused);
        return div(T(1), pivot, fused);
    }
    return T(1) / pivot;
}

template <class T> inline real_t<T> row_mean_abs(const T *row, idx_t len) {
    using R = real_t<T>;
    R sum = R(0);
    for (idx_t k = 0; k < len; ++k) sum += absval(row[k]);
    if (std::isinf(sum)) {
        const R tiny = std::numeric_limits<R>::min();
        sum = R(0);
        for (idx_t k = 0; k < len; ++k) sum += absval(row[k] * tiny);
        return (sum / R(len)) / tiny;
    }
    return len ? sum / R(len) : R(0);
}

// The mean magnitude of the entries of A, or 1 if they are all zero.
// Only zero rows and pivots ask for it.
template <class T> class TypicalSize {
    const T *val;
    idx_t nnz;
    double mean = 0, scale = 1;

    double scaled_mean() const {
        double sum = 0;
        for (idx_t k = 0; k < nnz; ++k) {
            if constexpr (is_complex<T>::value)
                sum += absval(std::complex<double>(val[k]) * scale);
            else
                sum += absval(double(val[k]) * scale);
        }
        return nnz ? sum / double(nnz) : 0.;
    }

  public:
    TypicalSize(const T *val, idx_t nnz) : val(val), nnz(nnz) {}

    // factor times the mean, which can itself exceed the largest number.
    real_t<T> times(double factor) {
        if (mean == 0) {
            mean = scaled_mean();
            if (std::isinf(mean)) {
                scale = std::numeric_limits<double>::min();
                mean = scaled_mean();
            }
            if (!(mean > 0)) mean = 1;
        }
        return real_t<T>(factor * mean / scale);
    }
};

template <class T>
inline real_t<T> pivot_floor(const T *row, idx_t len, TypicalSize<T> &typical) {
    using R = real_t<T>;
    R scale = R(0);
    for (idx_t k = 0; k < len; ++k) {
        const R a = absval(row[k]);
        if (a > scale || std::isnan(a)) scale = a;
        if (std::isnan(scale)) break;
    }
    const R tiny = std::numeric_limits<R>::min();
    const R eps = std::numeric_limits<R>::epsilon();
    if (std::isinf(scale)) {
        R floor = tiny;
        for (idx_t k = 0; k < len; ++k) floor = std::max(floor, absval(row[k] * eps));
        return floor;
    }
    const R scaled = scale != R(0) ? eps * scale : typical.times(eps);
    return (scaled > tiny) ? scaled : tiny;
}

template <class T> inline real_t<T> drop_weight(real_t<T> mean, idx_t count) {
    using R = real_t<T>;
    if constexpr (is_complex<T>::value) {
        if (count && mean >= std::numeric_limits<R>::max() / R(count)) return R(.5);
    }
    return R(1);
}

// The pivot of an all-zero row, relative to the mean magnitude of the entries of A.
constexpr double zero_row_pivot = 0.03;

// Give a nonzero pivot a new magnitude and keep its phase; an exact zero becomes positive.
template <class T> inline T resize_pivot(T pivot, real_t<T> size) {
    const auto magnitude = absval(pivot);
    if (magnitude == 0) return T(size);
    if constexpr (is_complex<T>::value)
        return mul(T(pivot.real() / magnitude, pivot.imag() / magnitude), T(size));
    return (pivot / magnitude) * size;
}

// The factorizations with their own pivot rules (ILUC, ILUTP, ARMS) replace only pivots
// that are zero or so small that the reciprocal would exceed `largest`.
template <class T>
inline bool vanishing(T pivot, real_t<T> largest = std::numeric_limits<real_t<T>>::max()) {
    return absval(pivot) <= real_t<T>(1) / largest;
}

template <class T>
inline T replacement_pivot(T pivot, real_t<T> size,
                           real_t<T> largest = std::numeric_limits<real_t<T>>::max()) {
    using R = real_t<T>;
    if (size == R(0) && pivot == T(0)) return T(1);
    return resize_pivot(pivot, std::max(size, R(4) / largest));
}

template <class T>
inline T inverse_pivot(T pivot, const T *row, idx_t len, double droptol,
                       bool &replaced, TypicalSize<T> &typical, bool floor_only = false) {
    using R = real_t<T>;
    const R floor = pivot_floor(row, len, typical);
    const R magnitude = absval(pivot);
    replaced = magnitude < floor;
    if (replaced) {
        R size = floor;
        if (!floor_only) {
            const R mean = row_mean_abs(row, len);
            size = mean > R(0) ? R(1e-4 + droptol) * mean
                               : std::max(typical.times(zero_row_pivot), floor);
            if (!(size > R(0) && std::isfinite(size))) size = R(1);
            if (size < floor) size = floor;
        }
        pivot = resize_pivot(pivot, size);
    }
    return reciprocal(pivot);
}

template <class T> inline real_t<T> row_norm2(const T *a, idx_t len, real_t<T> factor = 1) {
    using R = real_t<T>;
    R scale = R(0), ssq = R(1);
    for (idx_t k = 0; k < len; ++k) {
        R parts[2];
        int np = 1;
        if constexpr (is_complex<T>::value) {
            parts[0] = a[k].real();
            parts[1] = a[k].imag();
            np = 2;
        } else {
            parts[0] = a[k];
        }
        for (int p = 0; p < np; ++p) {
            if (parts[p] != R(0)) {
                const R ax = std::fabs(parts[p]);
                if (scale < ax) {
                    const R r = scale / ax;
                    ssq = R(1) + ssq * r * r;
                    scale = ax;
                } else {
                    const R r = ax / scale;
                    ssq += r * r;
                }
            }
        }
    }
    const R root = std::sqrt(ssq), length = scale * root;
    return std::isinf(length) ? (scale * factor) * root : factor * length;
}

inline idx_t slice_len(idx_t size, idx_t limit) {
    if (limit >= 0) return std::min(size, limit);
    return std::max<idx_t>(0, size + limit);
}

template <class T> struct CsrBuilder {
    std::vector<idx_t> ptr;
    std::vector<idx_t> idx;
    std::vector<T> val;
    explicit CsrBuilder(idx_t nrows, idx_t reserve = 0) : ptr(nrows + 1, 0) {
        if (reserve > 0) {
            idx.reserve(reserve);
            val.reserve(reserve);
        }
    }
    inline void push(idx_t c, const T &v) {
        idx.push_back(c);
        val.push_back(v);
    }
};

template <class T> struct Factor {
    CsrBuilder<T> L, U, S;
    std::vector<T> D;
    idx_t npiv = 0;
    idx_t first = -1;
    const idx_t *order = nullptr; // the numbers of the rows for `first`

    void note_pivot(bool replaced, idx_t i) {
        if (!replaced) return;
        if (order) i = order[i];
        if (npiv == 0 || i < first) first = i;
        ++npiv;
    }

    Factor(idx_t n, idx_t nB, idx_t reserve)
        : L(n, reserve), U(n, reserve), S(n - nB, n > nB ? (n - nB) : 0),
          D(n, T(0)) {}
};

} // namespace schurilu
