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

template <class T> inline T add_scaled(T x, T step, int exponent, real_t<T> factor) {
    const T delta = std::isnormal(factor) ? step * factor : scale(step, exponent);
    if (!finite(delta) && finite(step))
        return scale(scale(x, -exponent) + step, exponent);
    return x + delta;
}

template <class W, class Term> inline W sum_terms(idx_t n, Term term) {
    W sums[4] = {};
    idx_t i = 0;
    for (; i + 3 < n; i += 4)
        for (int j = 0; j < 4; ++j) sums[j] += term(i + j);
    W sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    for (; i < n; ++i) sum += term(i);
    return sum;
}

template <class T> inline Wide<T> dot_sum(const T *x, const T *y, idx_t n) {
    using W = Wide<T>;
    return sum_terms<W>(n, [&](idx_t i) { return mul(conjv(W(x[i])), W(y[i])); });
}

template <class T> inline T dot(const T *x, const T *y, idx_t n) {
    return T(dot_sum(x, y, n));
}

template <class T> inline double squares(const T *x, idx_t n) {
    return sum_terms<double>(n, [&](idx_t i) {
        double a = std::real(x[i]), b = std::imag(x[i]);
        return a * a + b * b;
    });
}

template <class T> inline double norm_from_sum(double sum, const T *x, idx_t n) {
    if (std::isnan(sum)) return sum;
    if (sum >= std::numeric_limits<double>::min() && std::isfinite(sum))
        return std::sqrt(sum);
    return row_norm2(x, n);
}

template <class T> inline double length(const T *x, idx_t n) {
    return norm_from_sum(squares(x, n), x, n);
}

template <class T> inline void axpy(T *y, T a, const T *x, idx_t n) {
    for (idx_t i = 0; i < n; ++i) y[i] += mul(a, x[i]);
}

template <class T>
inline void precondition(const Action<T> &M, const T *x, T *y, idx_t n, Executor exec = {}) {
    if (M) M(x, y);
    else if (x != y) std::copy_n(x, n, y);
    check_finite(y, n, "preconditioner returned NaN or Inf", exec);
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
    int matrix_shift;
    Executor exec{};

    void report(double norm, int exponent) const {
        if (callback) callback(std::ldexp(norm, exponent));
    }

    double residual(const T *x, T *r, int &exponent) const {
        std::vector<W> work(n);
        if constexpr (std::is_same_v<T, W>) {
            (wide_A ? wide_A : A)(x, work.data());
        } else if (wide_A) {
            std::vector<W> wx(x, x + n);
            wide_A(wx.data(), work.data());
        } else {
            A(x, r);
            std::copy_n(r, n, work.data());
        }
        double largest = 0;
        bool halved = false;
        for (idx_t i = 0; i < n; ++i) {
            W v = halved ? W(b[i]) * 0.5 - work[i] * 0.5 : W(b[i]) - work[i];
            if (!finite(v)) {
                if (!finite(b[i]) || !finite(work[i]))
                    throw std::invalid_argument("residual contains NaN or Inf");
                halved = true;
                largest *= 0.5;
                for (idx_t j = 0; j < i; ++j) work[j] *= 0.5;
                v = W(b[i]) * 0.5 - work[i] * 0.5;
            }
            work[i] = v;
            largest = std::max({largest, std::abs(std::real(v)), std::abs(std::imag(v))});
        }
        std::frexp(largest, &exponent);
        for (idx_t i = 0; i < n; ++i) {
            work[i] = scale(work[i], -exponent);
            r[i] = T(work[i]);
        }
        if (halved) ++exponent;
        return length(work.data(), n);
    }
};

// Splits a vector into fixed tiles of 8192 entries when n >= 65536, like
// Projection below. Reductions add the tile sums in tile order, so serial and
// parallel runs give the same bits at any thread count.
class Tiles {
    static constexpr idx_t tile = 8192;
    idx_t n, count = 0;
    Executor exec;

public:
    Tiles(idx_t n, Executor runtime) : n(n) {
        if (n >= 65536) {
            count = (n + tile - 1) / tile;
            if (runtime && n >= tile * runtime.threads()) exec = runtime;
        }
    }

    template <class F> void each(const F &f) const {
        if (!count) return f(0, n);
        exec.rows(count, 1, [&](idx_t block) {
            const idx_t first = block * tile;
            f(first, std::min(tile, n - first));
        });
    }

    template <class R, class F, class C> R reduce(const F &f, C combine) const {
        if (!count) return f(0, n);
        std::vector<R> partial(count);
        each([&](idx_t first, idx_t size) { partial[first / tile] = f(first, size); });
        R total = R(0);
        for (const R &v : partial) total = combine(total, v);
        return total;
    }

    template <class R, class F> R sum(const F &f) const {
        return reduce<R>(f, [](R x, R y) { return x + y; });
    }
};

template <class T>
idx_t pcg(const System<T> &sys, T *x, idx_t limit) {
    using W = Wide<T>;
    using R = real_t<T>;
    const idx_t n = sys.n;
    std::vector<T> r(n), p(n), z(n), Ap(n);
    const Tiles tiles(n, sys.exec);
    int e;
    const double initial = sys.residual(x, r.data(), e);
    if (initial <= sys.tolerance(e)) return 0;
    T prev = 0;
    int shift = 0;
    for (idx_t k = 1; k <= limit; ++k) {
        precondition(sys.M, r.data(), z.data(), n, sys.exec);
        if (prev == T(0)) {
            R largest = tiles.reduce<R>([&](idx_t first, idx_t size) {
                R m = 0;
                for (idx_t i = first; i < first + size; ++i)
                    m = std::max({m, std::abs(std::real(z[i])), std::abs(std::imag(z[i]))});
                return m;
            }, [](R a, R b) { return std::max(a, b); });
            std::frexp(largest, &shift);
            if (std::abs(shift) <= std::numeric_limits<R>::max_exponent / 4)
                shift = 0;
        }
        T rho = T(tiles.sum<W>([&](idx_t first, idx_t size) {
            if (shift)
                for (idx_t i = first; i < first + size; ++i) z[i] = scale(z[i], -shift);
            return dot_sum(r.data() + first, z.data() + first, size);
        }));
        if (prev != T(0)) {
            const T step = div(rho, prev);
            tiles.each([&](idx_t first, idx_t size) {
                axpy(z.data() + first, step, p.data() + first, size);
            });
        }
        p.swap(z);
        sys.A(p.data(), Ap.data());
        T curvature = T(tiles.sum<W>([&](idx_t first, idx_t size) {
            return dot_sum(p.data() + first, Ap.data() + first, size);
        }));
        if (!finite(rho) || !finite(curvature) || std::real(rho) <= 0 || std::real(curvature) <= 0) {
            if (sys.callback) {
                double verified = sys.residual(x, r.data(), e);
                sys.report(verified, e);
            }
            return -k;
        }
        T alpha = div(rho, curvature);
        const int step_exp = e - sys.matrix_shift;
        R factor = std::ldexp(R(1), step_exp);
        double sum = tiles.sum<double>([&](idx_t first, idx_t size) {
            for (idx_t i = first; i < first + size; ++i) {
                x[i] = add_scaled(x[i], mul(alpha, p[i]), step_exp, factor);
                r[i] -= mul(alpha, Ap[i]);
            }
            return squares(r.data() + first, size);
        });
        prev = rho;
        double norm = norm_from_sum(sum, r.data(), n);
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

template <class T> class Projection {
    using W = Wide<T>;
    static constexpr idx_t tile = 8192;
    idx_t n;
    Executor exec;
    std::vector<W> partial;

    template <class F> W reduce(F f) {
        if (partial.empty()) return f(0, n);
        exec.rows(partial.size(), 1, [&](idx_t block) {
            const idx_t first = block * tile;
            partial[block] = f(first, std::min(tile, n - first));
        });
        return std::accumulate(partial.begin(), partial.end(), W(0));
    }

public:
    Projection(idx_t n, Executor runtime) : n(n) {
        // Tiled sums for n >= 65536 whether or not a runtime is present, so the
        // serial build and the parallel module agree bitwise.
        if (n >= 65536) {
            partial.resize((n + tile - 1) / tile);
            if (runtime && n >= tile * runtime.threads()) exec = runtime;
        }
    }

    double norm(const T *w) {
        W sum = reduce([&](idx_t first, idx_t size) {
            return squares(w + first, size);
        });
        return norm_from_sum(std::real(sum), w, n);
    }

    double operator()(const T *V, T *w, T *h, idx_t count) {
        // Keep the reduction order fixed while applying the preceding update tile by tile.
        for (idx_t i = 0; i < count; ++i) {
            const T *q = V + i * n;
            h[i] = T(reduce([&](idx_t first, idx_t size) {
                if (i) axpy(w + first, -h[i - 1], q - n + first, size);
                return dot_sum(q + first, w + first, size);
            }));
        }
        W sum = reduce([&](idx_t first, idx_t size) {
            axpy(w + first, -h[count - 1], V + (count - 1) * n + first, size);
            return squares(w + first, size);
        });
        return norm_from_sum(std::real(sum), w, n);
    }
};

template <class T>
idx_t fgmres(const System<T> &sys, T *x, idx_t restart, idx_t limit) {
    using R = real_t<T>;
    idx_t n = sys.n, m = std::min({n, restart, limit});
    int e;
    std::vector<T> work(n);
    T *w = work.data();
    double beta = sys.residual(x, w, e);
    if (beta <= sys.tolerance(e)) return 0;
    if (!m) return 1;
    std::vector<T> V(m * n), H(m * m), g(m + 1);
    std::vector<T> directions(sys.M ? m * n : 0);
    T *Z = sys.M ? directions.data() : V.data();
    std::vector<Rotation<T>> rotations(m);
    Projection<T> project(n, sys.exec);
    idx_t used = 0;
    while (used < limit) {
        for (idx_t i = 0; i < n; ++i) V[i] = w[i] / R(beta);
        std::fill(g.begin(), g.end(), T(0));
        g[0] = T(1);
        for (idx_t j = 0; j < m; ++j) {
            T *z = Z + j * n;
            T *h = H.data() + j * m;
            precondition(sys.M, V.data() + j * n, z, n, sys.exec);
            sys.A(z, w);
            double before = project.norm(w);
            if (!std::isfinite(before)) check_finite(w, n, "operator returned NaN or Inf");
            R sub = R(project(V.data(), w, h, j + 1));
            bool breakdown = sub <= std::numeric_limits<R>::epsilon() * before;
            for (idx_t i = 0; i < j; ++i) rotations[i].apply(h[i], h[i + 1]);
            h[j] = rotations[j].make(h[j], sub);
            rotations[j].apply(g[j], g[j + 1]);
            ++used;
            const idx_t k = j + 1;
            double estimate = absval(g[k]) * beta;
            if (breakdown || estimate <= sys.tolerance(e) || k == m || used == limit) {
                coefficients(H.data(), m, g.data(), k, breakdown);
                const int step_exp = e - sys.matrix_shift;
                const R factor = std::ldexp(R(1), step_exp);
                sys.exec.ranges(n, Executor::vector_grain, [&](idx_t first, idx_t last) {
                    std::fill(w + first, w + last, T(0));
                    for (idx_t i = 0; i < k; ++i)
                        axpy(w + first, g[i], Z + i * n + first, last - first);
                    for (idx_t i = first; i < last; ++i)
                        x[i] = add_scaled(x[i], w[i] * R(beta), step_exp, factor);
                });
                beta = sys.residual(x, w, e);
                sys.report(beta, e);
                if (beta <= sys.tolerance(e)) return 0;
                break;
            }
            T *next = V.data() + k * n;
            sys.exec.ranges(n, 32768, [&](idx_t first, idx_t last) {
                for (idx_t i = first; i < last; ++i) next[i] = w[i] / sub;
            });
            sys.report(estimate, e);
        }
    }
    return used;
}

template <class T> int normalize_exponent(T *x, idx_t n) {
    real_t<T> largest = 0;
    for (idx_t i = 0; i < n; ++i)
        largest = std::max({largest, std::abs(std::real(x[i])), std::abs(std::imag(x[i]))});
    int exponent;
    std::frexp(largest, &exponent);
    for (idx_t i = 0; i < n; ++i) x[i] = scale(x[i], -exponent);
    return exponent;
}

template <class T>
real_t<T> weighted_direction(T *q, T *z, const Action<T> &M, idx_t n) {
    using R = real_t<T>;
    const int qe = normalize_exponent(q, n);
    const R magnitude = R(length(q, n));
    if (magnitude == 0) return 0;
    for (idx_t i = 0; i < n; ++i) q[i] /= magnitude;
    precondition(M, q, z, n);
    const int ze = normalize_exponent(z, n);
    const R metric = std::real(dot(q, z, n));
    if (!(metric > 0)) throw std::invalid_argument("M must apply a positive definite inverse");
    const int half = ze >= 0 ? ze / 2 : (ze - 1) / 2;
    const R norm = std::sqrt(std::ldexp(metric, ze - 2 * half));
    for (idx_t i = 0; i < n; ++i) {
        q[i] = scale(q[i] / norm, -half);
        z[i] = scale(z[i] / norm, ze - half);
    }
    return std::ldexp(magnitude * norm, qe + half);
}

template <class T>
auto planczos(const Action<T> &A, const Action<T> &M, const T *v, idx_t n, idx_t m) {
    using R = real_t<T>;
    std::vector<T> Q(n * m), Z(n * m), scratch(n);
    std::vector<R> d, off;
    std::copy_n(v, n, Q.data());
    if (weighted_direction(Q.data(), Z.data(), M, n) == 0)
        throw std::invalid_argument("v0 must be nonzero");
    const R eps = std::numeric_limits<R>::epsilon();
    for (idx_t j = 0; j < m; ++j) {
        T *q = Q.data() + j * n, *z = Z.data() + j * n;
        T *w = j + 1 < m ? q + n : scratch.data();
        A(z, w);
        check_finite(w, n, "operator returned NaN or Inf");
        if (j) axpy(w, T(-off.back()), q - n, n);
        R alpha = std::real(dot(z, w, n));
        d.push_back(alpha);
        if (j + 1 == m) break;
        axpy(w, T(-alpha), q, n);
        for (idx_t i = 0; i <= j; ++i)
            axpy(w, -dot(Z.data() + i * n, w, n), Q.data() + i * n, n);
        R next = weighted_direction(w, z + n, M, n);
        if (next <= eps * std::abs(alpha) + (j ? eps * off.back() : 0)) break;
        off.push_back(next);
    }
    return std::make_pair(std::move(d), std::move(off));
}

} // namespace schurilu::krylov
