// Shared helpers for the schurilu C++ kernels.
//
// The arithmetic helpers below reproduce NumPy's scalar semantics exactly
// (complex multiply, Smith-style complex division, hypot-based abs) so that
// the compiled kernels give the same results as the pure-Python reference
// implementation, bit for bit on IEEE hardware when FP contraction is off.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

namespace schurilu {

using idx_t = std::int64_t;

template <class T> struct real_of { using type = T; };
template <class R> struct real_of<std::complex<R>> { using type = R; };
template <class T> using real_t = typename real_of<T>::type;

template <class T> struct is_complex : std::false_type {};
template <class R> struct is_complex<std::complex<R>> : std::true_type {};

// ---------------------------------------------------------------- abs
inline float absval(float x) { return std::fabs(x); }
inline double absval(double x) { return std::fabs(x); }
template <class R> inline R absval(const std::complex<R> &z) {
    return std::hypot(z.real(), z.imag());
}

// ---------------------------------------------------------------- multiply
inline float mul(float a, float b) { return a * b; }
inline double mul(double a, double b) { return a * b; }
template <class R>
inline std::complex<R> mul(const std::complex<R> &a, const std::complex<R> &b) {
    // NumPy: (ar*br - ai*bi) + (ar*bi + ai*br)j, no NaN recovery path.
    return std::complex<R>(a.real() * b.real() - a.imag() * b.imag(),
                           a.real() * b.imag() + a.imag() * b.real());
}

// ---------------------------------------------------------------- divide
inline float div(float a, float b) { return a / b; }
inline double div(double a, double b) { return a / b; }
template <class R>
inline std::complex<R> div(const std::complex<R> &a, const std::complex<R> &b) {
    // Same algorithm as NumPy's complex true_divide (Smith's method).
    const R ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    const R abs_br = std::fabs(br), abs_bi = std::fabs(bi);
    if (abs_br >= abs_bi) {
        if (abs_br == R(0) && abs_bi == R(0)) {
            return std::complex<R>(ar / abs_br, ai / abs_br);
        }
        const R rat = bi / br;
        const R scl = R(1) / (br + bi * rat);
        return std::complex<R>((ar + ai * rat) * scl, (ai - ar * rat) * scl);
    }
    const R rat = br / bi;
    const R scl = R(1) / (bi + br * rat);
    return std::complex<R>((ar * rat + ai) * scl, (ai * rat - ar) * scl);
}

// ---------------------------------------------------------------- pivots
// Mirrors schurilu.preconditioners._base._pivot_floor.
template <class T>
inline real_t<T> pivot_floor(const T *row, idx_t len) {
    using R = real_t<T>;
    R scale = R(0);
    for (idx_t k = 0; k < len; ++k) {
        const R a = absval(row[k]);
        // np.max propagates NaN.
        if (a > scale || std::isnan(a)) scale = a;
        if (std::isnan(scale)) break;
    }
    const R tiny = std::numeric_limits<R>::min();
    const R eps = std::numeric_limits<R>::epsilon();
    // Python: max(tiny, eps * (scale or 1)); `scale or 1` keeps NaN.
    const R scaled = eps * ((scale != R(0)) ? scale : R(1));
    return (scaled > tiny) ? scaled : tiny;
}

// Original CSR row, including explicit zeros. Match the Python cumsum order.
template <class T> inline real_t<T> row_mean_abs(const T *row, idx_t len) {
    using R = real_t<T>;
    R sum = R(0);
    for (idx_t k = 0; k < len; ++k) sum += absval(row[k]);
    return len ? sum / R(len) : R(0);
}

// Mirror _base._inverse_pivot. MILU(0) uses only the numerical floor to
// preserve compensated row sums. Other levels use the ITSOL row scale.
template <class T>
inline T inverse_pivot(T pivot, const T *row, idx_t len, double droptol,
                       bool &replaced, bool floor_only = false) {
    using R = real_t<T>;
    const R floor = pivot_floor(row, len);
    const R magnitude = absval(pivot);
    replaced = magnitude < floor;
    if (replaced) {
        R size = floor;
        if (!floor_only) {
            size = R(1e-4 + droptol) * row_mean_abs(row, len);
            // Empty/zero row or overflow in the sum.
            if (!(size > R(0) && std::isfinite(size))) size = R(1);
            if (size < floor) size = floor;
        }
        if (magnitude == R(0)) {
            pivot = T(size);
        } else if constexpr (is_complex<T>::value) {
            const T phase(pivot.real() / magnitude, pivot.imag() / magnitude);
            pivot = mul(phase, T(size));
        } else {
            pivot = (pivot / magnitude) * size;
        }
    }
    return div(T(1), pivot);
}

// Keep the floor-only interface for kernels with their own pivot policy.
template <class T>
inline T inverse_pivot(T pivot, const T *row, idx_t len) {
    bool replaced;
    return inverse_pivot(pivot, row, len, 0.0, replaced, true);
}

// Euclidean norm of a row (stands in for scipy.linalg.norm on a 1-D array).
template <class T> inline real_t<T> row_norm2(const T *a, idx_t len) {
    using R = real_t<T>;
    // Scaled accumulation as in the reference BLAS nrm2, to avoid overflow.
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
    return scale * std::sqrt(ssq);
}

// Python slice semantics for entries[:limit].
inline idx_t slice_len(idx_t size, idx_t limit) {
    if (limit >= 0) return std::min(size, limit);
    return std::max<idx_t>(0, size + limit);
}

// Growable CSR row storage.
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

// Result of an ILU factorization, in the layout ILUResult expects.
template <class T> struct Factor {
    CsrBuilder<T> L, U, S;
    std::vector<T> D;
    idx_t npiv = 0;
    idx_t first = -1;

    void note_pivot(bool replaced, idx_t i) {
        if (!replaced) return;
        if (npiv == 0) first = i;
        ++npiv;
    }

    Factor(idx_t n, idx_t nB, idx_t reserve)
        : L(n, reserve), U(n, reserve), S(n - nB, n > nB ? (n - nB) : 0),
          D(n, T(0)) {}
};

} // namespace schurilu
