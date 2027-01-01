#pragma once

// A register of complex numbers: one complex<double> or two complex<float>.

#include "ilu.hpp"

#if defined(__SSE2__) || defined(_M_X64)
#define SCHURILU_SSE2
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SCHURILU_NEON
#include <arm_neon.h>
#endif

namespace schurilu::simd {

template <class R> struct Pair;

#if defined(SCHURILU_SSE2)

template <> struct Pair<double> {
    using C = std::complex<double>;
    static constexpr idx_t size = 1;
    __m128d v;

    static Pair load(const C *x) { return {_mm_loadu_pd(reinterpret_cast<const double *>(x))}; }
    static Pair load_one(const C *x) { return load(x); }
    void store(C *y) const { _mm_storeu_pd(reinterpret_cast<double *>(y), v); }
    void store_one(C *y) const { store(y); }
    static Pair splat(double a) { return {_mm_set1_pd(a)}; }
    static Pair alternate(double a) { return {_mm_set_pd(a, -a)}; }
    Pair swap() const { return {_mm_shuffle_pd(v, v, 1)}; }
    friend Pair operator+(Pair a, Pair b) { return {_mm_add_pd(a.v, b.v)}; }
    friend Pair operator-(Pair a, Pair b) { return {_mm_sub_pd(a.v, b.v)}; }
    friend Pair operator*(Pair a, Pair b) { return {_mm_mul_pd(a.v, b.v)}; }
    static Pair fma(Pair a, Pair b, Pair c) {
        double x[2], y[2], z[2];
        _mm_storeu_pd(x, a.v), _mm_storeu_pd(y, b.v), _mm_storeu_pd(z, c.v);
        return {_mm_set_pd(std::fma(x[1], y[1], z[1]), std::fma(x[0], y[0], z[0]))};
    }
};

template <> struct Pair<float> {
    using C = std::complex<float>;
    static constexpr idx_t size = 2;
    __m128 v;

    static Pair load(const C *x) { return {_mm_loadu_ps(reinterpret_cast<const float *>(x))}; }
    static Pair load_one(const C *x) {
        return {_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64 *>(x))};
    }
    void store(C *y) const { _mm_storeu_ps(reinterpret_cast<float *>(y), v); }
    void store_one(C *y) const { _mm_storel_pi(reinterpret_cast<__m64 *>(y), v); }
    static Pair splat(float a) { return {_mm_set1_ps(a)}; }
    static Pair alternate(float a) { return {_mm_set_ps(a, -a, a, -a)}; }
    Pair swap() const { return {_mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1))}; }
    friend Pair operator+(Pair a, Pair b) { return {_mm_add_ps(a.v, b.v)}; }
    friend Pair operator-(Pair a, Pair b) { return {_mm_sub_ps(a.v, b.v)}; }
    friend Pair operator*(Pair a, Pair b) { return {_mm_mul_ps(a.v, b.v)}; }
    static Pair fma(Pair a, Pair b, Pair c) {
        float x[4], y[4], z[4];
        _mm_storeu_ps(x, a.v), _mm_storeu_ps(y, b.v), _mm_storeu_ps(z, c.v);
        for (int i = 0; i < 4; ++i) z[i] = std::fma(x[i], y[i], z[i]);
        return {_mm_loadu_ps(z)};
    }
};

#elif defined(SCHURILU_NEON)

template <> struct Pair<double> {
    using C = std::complex<double>;
    static constexpr idx_t size = 1;
    float64x2_t v;

    static Pair load(const C *x) { return {vld1q_f64(reinterpret_cast<const double *>(x))}; }
    static Pair load_one(const C *x) { return load(x); }
    void store(C *y) const { vst1q_f64(reinterpret_cast<double *>(y), v); }
    void store_one(C *y) const { store(y); }
    static Pair splat(double a) { return {vdupq_n_f64(a)}; }
    static Pair alternate(double a) { return {vsetq_lane_f64(-a, vdupq_n_f64(a), 0)}; }
    Pair swap() const { return {vextq_f64(v, v, 1)}; }
    friend Pair operator+(Pair a, Pair b) { return {vaddq_f64(a.v, b.v)}; }
    friend Pair operator-(Pair a, Pair b) { return {vsubq_f64(a.v, b.v)}; }
    friend Pair operator*(Pair a, Pair b) { return {vmulq_f64(a.v, b.v)}; }
    static Pair fma(Pair a, Pair b, Pair c) { return {vfmaq_f64(c.v, a.v, b.v)}; }
};

template <> struct Pair<float> {
    using C = std::complex<float>;
    static constexpr idx_t size = 2;
    float32x4_t v;

    static Pair load(const C *x) { return {vld1q_f32(reinterpret_cast<const float *>(x))}; }
    static Pair load_one(const C *x) {
        return {vcombine_f32(vld1_f32(reinterpret_cast<const float *>(x)), vdup_n_f32(0))};
    }
    void store(C *y) const { vst1q_f32(reinterpret_cast<float *>(y), v); }
    void store_one(C *y) const { vst1_f32(reinterpret_cast<float *>(y), vget_low_f32(v)); }
    static Pair splat(float a) { return {vdupq_n_f32(a)}; }
    static Pair alternate(float a) {
        const float s[4] = {-a, a, -a, a};
        return {vld1q_f32(s)};
    }
    Pair swap() const { return {vrev64q_f32(v)}; }
    friend Pair operator+(Pair a, Pair b) { return {vaddq_f32(a.v, b.v)}; }
    friend Pair operator-(Pair a, Pair b) { return {vsubq_f32(a.v, b.v)}; }
    friend Pair operator*(Pair a, Pair b) { return {vmulq_f32(a.v, b.v)}; }
    static Pair fma(Pair a, Pair b, Pair c) { return {vfmaq_f32(c.v, a.v, b.v)}; }
};

#else

template <class R> struct Pair {
    using C = std::complex<R>;
    static constexpr idx_t size = 1;
    R re, im;

    static Pair load(const C *x) { return {x->real(), x->imag()}; }
    static Pair load_one(const C *x) { return load(x); }
    void store(C *y) const { *y = C(re, im); }
    void store_one(C *y) const { store(y); }
    static Pair splat(R a) { return {a, a}; }
    static Pair alternate(R a) { return {-a, a}; }
    Pair swap() const { return {im, re}; }
    friend Pair operator+(Pair a, Pair b) { return {a.re + b.re, a.im + b.im}; }
    friend Pair operator-(Pair a, Pair b) { return {a.re - b.re, a.im - b.im}; }
    friend Pair operator*(Pair a, Pair b) { return {a.re * b.re, a.im * b.im}; }
    static Pair fma(Pair a, Pair b, Pair c) {
        return {std::fma(a.re, b.re, c.re), std::fma(a.im, b.im, c.im)};
    }
};

#endif

} // namespace schurilu::simd
