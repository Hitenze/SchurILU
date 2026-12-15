#pragma once

#include "operators.hpp"
#include <stdexcept>

namespace schurilu::krylov {

template <class T> using Wide = std::conditional_t<is_complex<T>::value, std::complex<double>, double>;

template <class T> inline T scale(T x, int e) {
    if constexpr (is_complex<T>::value)
        return T(std::ldexp(x.real(), e), std::ldexp(x.imag(), e));
    else
        return std::ldexp(x, e);
}

template <class T> inline void check(const T *x, idx_t n, const char *message) {
    for (idx_t i = 0; i < n; ++i)
        if (!finite(x[i])) throw std::invalid_argument(message);
}

// Independent accumulators shorten the reduction chain without fast-math.
template <class W, class Term> inline W sum_terms(idx_t n, Term term) {
    W sums[4] = {};
    idx_t i = 0;
    for (; i + 3 < n; i += 4)
        for (int j = 0; j < 4; ++j) sums[j] += term(i + j);
    W sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    for (; i < n; ++i) sum += term(i);
    return sum;
}

template <class T> inline T dot(const T *x, const T *y, idx_t n) {
    using W = Wide<T>;
    return T(sum_terms<W>(n, [&](idx_t i) { return mul(conjv(W(x[i])), W(y[i])); }));
}

template <class T> inline double length(const T *x, idx_t n) {
    double sum = sum_terms<double>(n, [&](idx_t i) {
        double a = std::real(x[i]), b = std::imag(x[i]);
        return a * a + b * b;
    });
    if (std::isnan(sum)) return sum;
    if (sum >= std::numeric_limits<double>::min() && std::isfinite(sum))
        return std::sqrt(sum);
    return row_norm2(x, n);
}

template <class T> inline void axpy(T *y, T a, const T *x, idx_t n) {
    for (idx_t i = 0; i < n; ++i) y[i] += mul(a, x[i]);
}

template <class T>
inline void precondition(const Action<T> &M, const T *x, T *y, idx_t n) {
    M(x, y);
    check(y, n, "preconditioner returned NaN or Inf");
}

struct Tolerance {
    double absolute, relative;
    int exponent;

    double operator()(int e) const {
        return std::max(std::ldexp(absolute, -e), std::ldexp(relative, exponent - e));
    }
};

template <class T> struct System {
    using W = Wide<T>;
    idx_t n;
    const T *b;
    Action<T> A, M;
    Action<W> wide_A;
    Tolerance tolerance;
    std::function<void(double)> callback;

    void report(double norm, int exponent) const {
        if (callback) callback(std::ldexp(norm, exponent));
    }

    // Scale by an exact power of two before computing the norm. A float
    // matrix is multiplied in double precision for the convergence check.
    double residual(const T *x, T *r, int &exponent) const {
        std::vector<W> work(n);
        if constexpr (std::is_same_v<T, W>) {
            A(x, work.data());
        } else if (wide_A) {
            std::vector<W> wx(x, x + n);
            wide_A(wx.data(), work.data());
        } else {
            A(x, r);
            std::copy_n(r, n, work.data());
        }
        double largest = 0;
        for (idx_t i = 0; i < n; ++i) {
            W v = work[i] = W(b[i]) - work[i];
            if (!finite(v)) throw std::invalid_argument("residual contains NaN or Inf");
            largest = std::max({largest, std::abs(std::real(v)), std::abs(std::imag(v))});
        }
        std::frexp(largest, &exponent);
        for (idx_t i = 0; i < n; ++i) {
            work[i] = scale(work[i], -exponent);
            r[i] = T(work[i]);
        }
        return length(work.data(), n);
    }
};

template <class T>
idx_t pcg(const System<T> &sys, T *x, idx_t limit) {
    const idx_t n = sys.n;
    std::vector<T> r(n), p(n), z(n), Ap(n);
    int e;
    const double initial = sys.residual(x, r.data(), e);
    if (initial <= sys.tolerance(e)) return 0;
    T prev = 0;
    int shift = 0;
    for (idx_t k = 1; k <= limit; ++k) {
        precondition(sys.M, r.data(), z.data(), n);
        // A constant positive scaling of M cancels from PCG. Protect p*Ap
        // from overflow or underflow when the inverse has extreme magnitude.
        if (prev == T(0)) {
            real_t<T> largest = 0;
            for (T v : z)
                largest = std::max({largest, std::abs(std::real(v)), std::abs(std::imag(v))});
            std::frexp(largest, &shift);
            if (std::abs(shift) <= std::numeric_limits<real_t<T>>::max_exponent / 4)
                shift = 0;
        }
        if (shift)
            for (T &v : z) v = scale(v, -shift);
        T rho = dot(r.data(), z.data(), n);
        if (prev != T(0)) axpy(z.data(), div(rho, prev), p.data(), n);
        p.swap(z);
        sys.A(p.data(), Ap.data());
        T curvature = dot(p.data(), Ap.data(), n);
        if (!finite(rho) || !finite(curvature) || std::real(rho) <= 0 || std::real(curvature) <= 0) {
            if (sys.callback) {
                double verified = sys.residual(x, r.data(), e);
                sys.report(verified, e);
            }
            return -k;
        }
        T alpha = div(rho, curvature);
        real_t<T> factor = std::ldexp(real_t<T>(1), e);
        if (std::isnormal(factor)) {
            for (idx_t i = 0; i < n; ++i) {
                x[i] += mul(alpha, p[i]) * factor;
                r[i] -= mul(alpha, Ap[i]);
            }
        } else {
            for (idx_t i = 0; i < n; ++i) {
                x[i] += scale(mul(alpha, p[i]), e);
                r[i] -= mul(alpha, Ap[i]);
            }
        }
        prev = rho;
        double norm = length(r.data(), n);
        if (norm <= sys.tolerance(e) || k == limit) {
            norm = sys.residual(x, r.data(), e);
            prev = 0;
        }
        sys.report(norm, e);
        if (norm <= sys.tolerance(e)) return 0;
    }
    return std::max<idx_t>(1, limit);
}


template <class T> struct Rotation {
    using R = real_t<T>;
    R c;
    T s;

    T make(T a, R b) {
        const R mag = absval(a);
        const R h = std::hypot(mag, b);
        const T phase = mag == 0 ? T(1) : a / mag;
        c = h == 0 ? R(1) : mag / h;
        s = h == 0 ? T(0) : phase * (b / h);
        return phase * h;
    }

    void apply(T &x, T &y) const {
        T z = x * c + mul(s, y);
        y = y * c - mul(conjv(s), x);
        x = z;
    }
};

template <class T>
void coefficients(const T *R, idx_t ld, T *g, idx_t k, bool breakdown) {
    auto solve = [&](T *rhs, idx_t count) {
        for (idx_t j = count - 1; j >= 0; --j) {
            const T *col = R + j * ld;
            rhs[j] = div(rhs[j], col[j]);
            axpy(rhs, -rhs[j], col, j);
        }
    };
    if (breakdown) {
        real_t<T> largest = 0;
        for (idx_t j = 0; j < k; ++j)
            largest = std::max(largest, absval(R[j * ld + j]));
        const T *last = R + (k - 1) * ld;
        if (absval(last[k - 1]) <= k * std::numeric_limits<real_t<T>>::epsilon() * largest) {
            // At rank loss the final column is dependent. Project the basic
            // solution off the null vector [-R11^{-1} r12; 1].
            std::vector<T> u(last, last + k - 1);
            solve(u.data(), k - 1);
            solve(g, k - 1);
            T t = div(dot(u.data(), g, k - 1), T(1) + dot(u.data(), u.data(), k - 1));
            axpy(g, -t, u.data(), k - 1);
            g[k - 1] = t;
            return;
        }
    }
    solve(g, k);
}

template <class T>
idx_t fgmres(const System<T> &sys, T *x, idx_t restart, idx_t limit) {
    using R = real_t<T>;
    idx_t n = sys.n, m = std::min({n, restart, limit});
    int e;
    std::vector<T> r(n);
    double beta = sys.residual(x, r.data(), e);
    if (beta <= sys.tolerance(e)) return 0;
    if (!m) return 1;
    std::vector<T> V((m + 1) * n), Z(m * n), H(m * m), g(m + 1), dx(n);
    std::vector<Rotation<T>> rotations(m);
    idx_t used = 0;
    while (used < limit) {
        for (idx_t i = 0; i < n; ++i) V[i] = r[i] / R(beta);
        std::fill(g.begin(), g.end(), T(0));
        g[0] = T(1);
        for (idx_t j = 0; j < m; ++j) {
            T *z = Z.data() + j * n, *w = V.data() + (j + 1) * n;
            T *h = H.data() + j * m;
            precondition(sys.M, V.data() + j * n, z, n);
            sys.A(z, w);
            check(w, n, "operator returned NaN or Inf");
            double before = length(w, n);
            for (idx_t i = 0; i <= j; ++i) {
                const T *q = V.data() + i * n;
                h[i] = dot(q, w, n);
                axpy(w, -h[i], q, n);
            }
            R sub = R(length(w, n));
            bool breakdown = sub <= std::numeric_limits<R>::epsilon() * before;
            for (idx_t i = 0; i < j; ++i) rotations[i].apply(h[i], h[i + 1]);
            h[j] = rotations[j].make(h[j], sub);
            rotations[j].apply(g[j], g[j + 1]);
            ++used;
            const idx_t k = j + 1;
            double estimate = absval(g[k]) * beta;
            if (breakdown || estimate <= sys.tolerance(e) || k == m || used == limit) {
                coefficients(H.data(), m, g.data(), k, breakdown);
                std::fill(dx.begin(), dx.end(), T(0));
                for (idx_t i = 0; i < k; ++i) axpy(dx.data(), g[i], Z.data() + i * n, n);
                for (idx_t i = 0; i < n; ++i) x[i] += scale(dx[i] * R(beta), e);
                beta = sys.residual(x, r.data(), e);
                sys.report(beta, e);
                if (beta <= sys.tolerance(e)) return 0;
                break;
            }
            for (idx_t i = 0; i < n; ++i) w[i] /= sub;
            sys.report(estimate, e);
        }
    }
    return used;
}

template <class T>
auto planczos(const Action<T> &A, const Action<T> &M, const T *v, idx_t n, idx_t m) {
    using R = real_t<T>;
    std::vector<T> Q(n * m), Z(n * m), w(n);
    std::vector<R> d, off;
    R norm = R(length(v, n));
    if (norm == 0) throw std::invalid_argument("v0 must be nonzero");
    for (idx_t i = 0; i < n; ++i) Q[i] = v[i] / norm;
    precondition(M, Q.data(), Z.data(), n);
    R metric = std::real(dot(Q.data(), Z.data(), n));
    for (idx_t j = 0; j < m; ++j) {
        T *q = Q.data() + j * n, *z = Z.data() + j * n;
        if (!(metric > 0)) throw std::invalid_argument("M must apply a positive definite inverse");
        R beta = std::sqrt(metric);
        for (idx_t i = 0; i < n; ++i) {
            q[i] /= beta;
            z[i] /= beta;
        }
        A(z, w.data());
        check(w.data(), n, "operator returned NaN or Inf");
        if (j) axpy(w.data(), T(-beta), q - n, n);
        R alpha = std::real(dot(z, w.data(), n));
        d.push_back(alpha);
        if (j + 1 == m) break;
        axpy(w.data(), T(-alpha), q, n);
        for (idx_t i = 0; i <= j; ++i)
            axpy(w.data(), -dot(Z.data() + i * n, w.data(), n), Q.data() + i * n, n);
        precondition(M, w.data(), z + n, n);
        metric = std::real(dot(w.data(), z + n, n));
        if (metric < 0) throw std::invalid_argument("M must apply a positive definite inverse");
        R next = std::sqrt(metric);
        if (next <= std::numeric_limits<R>::epsilon() * (std::abs(alpha) + (j ? beta : 0))) break;
        off.push_back(next);
        std::copy(w.begin(), w.end(), q + n);
    }
    return std::make_pair(std::move(d), std::move(off));
}

} // namespace schurilu::krylov
