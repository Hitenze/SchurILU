#pragma once

#include "krylov.hpp"

// Block CG for several right-hand sides. Blocks are n x s and stored by rows.
namespace schurilu::krylov {

// Small dense matrix, stored by rows in double precision.
template <class W> struct Dense {
    idx_t rows = 0, cols = 0;
    std::vector<W> a;

    Dense() = default;
    Dense(idx_t r, idx_t c) : rows(r), cols(c), a(r * c) {}
    W *operator[](idx_t i) { return a.data() + i * cols; }
    const W *operator[](idx_t i) const { return a.data() + i * cols; }
};

template <class W> Dense<W> multiply(const Dense<W> &A, const Dense<W> &B) {
    Dense<W> C(A.rows, B.cols);
    for (idx_t i = 0; i < A.rows; ++i)
        for (idx_t k = 0; k < A.cols; ++k)
            for (idx_t j = 0; j < B.cols; ++j) C[i][j] += mul(A[i][k], B[k][j]);
    return C;
}

template <class W> Dense<W> adjoint(const Dense<W> &A) {
    Dense<W> C(A.cols, A.rows);
    for (idx_t i = 0; i < A.rows; ++i)
        for (idx_t j = 0; j < A.cols; ++j) C[j][i] = conjv(A[i][j]);
    return C;
}

template <class W> Dense<W> upper_inverse(const Dense<W> &R, idx_t m) {
    Dense<W> X(m, m);
    for (idx_t j = 0; j < m; ++j) {
        X[j][j] = W(1) / R[j][j];
        for (idx_t i = j - 1; i >= 0; --i) {
            W sum = 0;
            for (idx_t k = i + 1; k <= j; ++k) sum += mul(R[i][k], X[k][j]);
            X[i][j] = -sum / R[i][i];
        }
    }
    return X;
}

// G[p][:, p] = C^H C on the leading rank. Stops at a pivot <= cut.
template <class W>
idx_t cholesky(Dense<W> G, double cut, bool pivoting, Dense<W> &C, std::vector<idx_t> &p) {
    const idx_t m = G.rows;
    C = Dense<W>(m, m);
    p.resize(m);
    for (idx_t i = 0; i < m; ++i) p[i] = i;
    for (idx_t i = 0; i < m; ++i) {
        idx_t j = i;
        for (idx_t k = i + 1; pivoting && k < m; ++k)
            if (std::real(G[k][k]) > std::real(G[j][j])) j = k;
        const double pivot = std::real(G[j][j]);
        if (!(pivot > cut)) return i;
        if (j != i) {
            for (idx_t k = 0; k < m; ++k) std::swap(G[i][k], G[j][k]);
            for (idx_t k = 0; k < m; ++k) std::swap(G[k][i], G[k][j]);
            for (idx_t k = 0; k < i; ++k) std::swap(C[k][i], C[k][j]);
            std::swap(p[i], p[j]);
        }
        const double root = std::sqrt(pivot);
        C[i][i] = root;
        for (idx_t k = i + 1; k < m; ++k) C[i][k] = G[i][k] / root;
        for (idx_t r = i + 1; r < m; ++r)
            for (idx_t k = i + 1; k < m; ++k) G[r][k] -= mul(conjv(C[i][r]), C[i][k]);
    }
    return m;
}

namespace dense {

// Complex blocks are handled as real ones with twice the columns, so one real
// kernel serves all four types and vectorizes.
template <class T> constexpr idx_t parts = is_complex<T>::value ? 2 : 1;
template <class T> const real_t<T> *reals(const T *x) { return reinterpret_cast<const real_t<T> *>(x); }
template <class T> real_t<T> *reals(T *x) { return reinterpret_cast<real_t<T> *>(x); }

inline idx_t chunk(idx_t width) { return std::max<idx_t>(8, 1024 / std::max<idx_t>(1, width)); }

// J entries of a row, held in registers.
template <class R, int J> struct Row {
    R a[J];

    static Row load(const R *x) {
        Row s;
        for (int j = 0; j < J; ++j) s.a[j] = x[j];
        return s;
    }
    static Row zero() {
        Row s;
        for (int j = 0; j < J; ++j) s.a[j] = 0;
        return s;
    }
    void store(R *y) const {
        for (int j = 0; j < J; ++j) y[j] = a[j];
    }
    void add(R v, const Row &x) {
        for (int j = 0; j < J; ++j) a[j] += v * x.a[j];
    }
};

template <class R, int J> struct Registers {
    using V = simd::Pair<R>;
    static constexpr int lanes = 2 * V::size, count = J / lanes;
    V a[count];

    static Registers load(const R *x) {
        Registers s;
        for (int j = 0; j < count; ++j)
            s.a[j] = V::load(reinterpret_cast<const std::complex<R> *>(x + lanes * j));
        return s;
    }
    static Registers zero() {
        Registers s;
        for (int j = 0; j < count; ++j) s.a[j] = V::splat(0);
        return s;
    }
    void store(R *y) const {
        for (int j = 0; j < count; ++j) a[j].store(reinterpret_cast<std::complex<R> *>(y + lanes * j));
    }
    void add(R v, const Registers &x) {
        const V t = V::splat(v);
        for (int j = 0; j < count; ++j) a[j] = a[j] + t * x.a[j];
    }
};

template <class R, int J>
using Entries = std::conditional_t<J % (2 * simd::Pair<R>::size) == 0, Registers<R, J>, Row<R, J>>;

// Two columns of X times J columns of Y.
template <int J>
void product_pair(idx_t rows, const double *x, idx_t ldx, const double *y, idx_t s, double *out) {
    using E = Entries<double, J>;
    E a = E::zero(), b = E::zero();
    for (idx_t r = 0; r < rows; ++r, x += ldx, y += s) {
        const E v = E::load(y);
        a.add(x[0], v);
        b.add(x[1], v);
    }
    double sum[2][J];
    a.store(sum[0]), b.store(sum[1]);
    for (int j = 0; j < J; ++j) out[j] += sum[0][j], out[s + j] += sum[1][j];
}

// X^T Y for real blocks of widths m and s, or its upper triangle in 2 x 2 blocks.
inline void product(idx_t rows, const double *x, idx_t m, const double *y, idx_t s, bool upper,
                    double *out) {
    idx_t i = 0;
    for (; i + 2 <= m; i += 2) {
        double *row = out + i * s;
        idx_t j = upper ? i : 0;
        for (; j + 8 <= s; j += 8) product_pair<8>(rows, x + i, m, y + j, s, row + j);
        if (j + 4 <= s) product_pair<4>(rows, x + i, m, y + j, s, row + j), j += 4;
        if (j + 2 <= s) product_pair<2>(rows, x + i, m, y + j, s, row + j), j += 2;
        if (j < s) product_pair<1>(rows, x + i, m, y + j, s, row + j);
    }
    if (i < m)
        for (idx_t j = upper ? i : 0; j < s; ++j) {
            double sum = 0;
            for (idx_t r = 0; r < rows; ++r) sum += x[r * m + i] * y[r * s + j];
            out[i * s + j] += sum;
        }
}

inline std::vector<double> widen(const float *x, idx_t count) {
    std::vector<double> v(count);
    double *out = v.data();
    for (idx_t i = 0; i < count; ++i) out[i] = x[i];
    return v;
}

// Single precision is accumulated in double precision.
inline void product(idx_t rows, const float *x, idx_t m, const float *y, idx_t s, bool upper,
                    double *out) {
    const auto a = widen(x, rows * m), b = widen(y, rows * s);
    product(rows, a.data(), m, b.data(), s, upper, out);
}

// Hermitian X^H Y from the upper triangle of the real products.
template <class T> Dense<Wide<T>> hermitian(const std::vector<double> &p, idx_t s) {
    Dense<Wide<T>> G(s, s);
    for (idx_t i = 0; i < s; ++i)
        for (idx_t j = i; j < s; ++j) {
            if constexpr (is_complex<T>::value) {
                const double *a = p.data() + 4 * i * s + 2 * j, *b = a + 2 * s;
                G[i][j] = {a[0] + b[1], i == j ? 0. : a[1] - b[0]};
            } else {
                G[i][j] = p[i * s + j];
            }
            G[j][i] = conjv(G[i][j]);
        }
    return G;
}

// Coefficients C of the update Y = Y0 + X C as a real matrix in working precision, cut
// into panels of a few columns. Panels skip the zero rows of triangular factors.
template <class R> struct Panels {
    struct Panel {
        idx_t column, first, rows, offset;
        int width;
    };
    idx_t rows, cols;
    std::vector<Panel> list;
    std::vector<R> data;

    Panels(idx_t r, idx_t s, const std::vector<R> &c) : rows(r), cols(s) {
        auto zero = [&](idx_t i, idx_t j, int width) {
            const R *row = c.data() + i * s + j;
            return std::all_of(row, row + width, [](R v) { return v == 0; });
        };
        auto trim = [&](idx_t j, int width) {
            idx_t first = 0, last = r;
            while (last > 0 && zero(last - 1, j, width)) --last;
            while (first < last && zero(first, j, width)) ++first;
            return std::make_pair(first, last);
        };
        int width = 16;
        for (idx_t j = 0; j < s; j += width) {
            width = 16;
            while (width > s - j) width /= 2;
            if (width == 16 && trim(j, 8) != trim(j + 8, 8)) width = 8;
            const auto [first, last] = trim(j, width);
            list.push_back({j, first, last - first, idx_t(data.size()), width});
            for (idx_t i = first; i < last; ++i)
                data.insert(data.end(), c.data() + i * s + j, c.data() + i * s + j + width);
        }
    }
};

template <int J, class R>
void update_panel(idx_t n, const R *x, idx_t ldx, idx_t r, const R *c, const R *y0, R *y, idx_t s) {
    using E = Entries<R, J>;
    for (idx_t k = 0; k < n; ++k, x += ldx, y += s) {
        E sum = y0 ? E::load(y0 + k * s) : E::zero();
        for (idx_t i = 0; i < r; ++i) sum.add(x[i], E::load(c + i * J));
        sum.store(y);
    }
}

// Y = Y0 + X C on n rows. Y0 may be null or Y.
template <class R>
void update(idx_t n, const R *x, const Panels<R> &C, const R *y0, R *y) {
    for (const auto &p : C.list) {
        const auto run = [&](auto width) {
            update_panel<decltype(width)::value>(n, x + p.first, C.rows, p.rows,
                                                 C.data.data() + p.offset,
                                                 y0 ? y0 + p.column : nullptr, y + p.column, C.cols);
        };
        switch (p.width) {
        case 16: run(std::integral_constant<int, 16>{}); break;
        case 8: run(std::integral_constant<int, 8>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        default: run(std::integral_constant<int, 1>{});
        }
    }
}

template <class T> Panels<real_t<T>> coefficients(const Dense<Wide<T>> &C, double sign = 1) {
    using R = real_t<T>;
    constexpr idx_t w = parts<T>;
    const idx_t width = w * C.cols;
    std::vector<R> c(w * C.rows * width);
    for (idx_t i = 0; i < C.rows; ++i)
        for (idx_t j = 0; j < C.cols; ++j) {
            R *row = c.data() + w * i * width + w * j;
            row[0] = R(sign * std::real(C[i][j]));
            if constexpr (w == 2) {
                row[1] = R(sign * std::imag(C[i][j]));
                row[width] = -row[1];
                row[width + 1] = row[0];
            }
        }
    return {w * C.rows, width, c};
}

} // namespace dense

// Sums over rows are taken chunk by chunk, each chunk's sum added to the total in
// chunk order. With an executor the chunk sums are computed in parallel and then added
// in that order, which gives the serial bits at any thread count.
template <class F>
void chunked_sum(idx_t n, idx_t step, idx_t size, Executor exec, double *total, const F &chunk) {
    const idx_t count = (n + step - 1) / step;
    if (!exec || count < 2 || n * size < 4 * Executor::vector_grain) {
        for (idx_t c = 0; c < count; ++c) chunk(c * step, std::min(step, n - c * step), total);
        return;
    }
    // Chunks of zero-started sums, added below as the serial loop adds them.
    std::vector<double> parts(count * size);
    exec.rows(count, std::max<idx_t>(1, Executor::vector_grain / (step * size)), [&](idx_t c) {
        chunk(c * step, std::min(step, n - c * step), parts.data() + c * size);
    });
    for (idx_t c = 0; c < count; ++c) {
        const double *part = parts.data() + c * size;
        for (idx_t j = 0; j < size; ++j) total[j] += part[j];
    }
}

template <class T>
std::vector<double> real_product(const T *X, idx_t m, const T *Y, idx_t s, idx_t n, bool upper,
                                 Executor exec = {}) {
    constexpr idx_t w = dense::parts<T>;
    std::vector<double> p(w * m * w * s);
    const idx_t step = dense::chunk(w * std::max(m, s));
    chunked_sum(n, step, idx_t(p.size()), exec, p.data(), [&](idx_t i, idx_t rows, double *out) {
        dense::product(rows, dense::reals(X + i * m), w * m, dense::reals(Y + i * s), w * s, upper,
                       out);
    });
    return p;
}

// X^H Y if it is Hermitian.
template <class T> Dense<Wide<T>> gram(const T *X, const T *Y, idx_t n, idx_t s, Executor exec = {}) {
    return dense::hermitian<T>(real_product(X, s, Y, s, n, true, exec), s);
}

// X^H Y for blocks of widths m and s.
template <class T>
Dense<Wide<T>> product(const T *X, idx_t m, const T *Y, idx_t s, idx_t n, Executor exec = {}) {
    const auto p = real_product(X, m, Y, s, n, false, exec);
    Dense<Wide<T>> G(m, s);
    for (idx_t i = 0; i < m; ++i)
        for (idx_t j = 0; j < s; ++j) {
            if constexpr (is_complex<T>::value) {
                const double *a = p.data() + 4 * i * s + 2 * j, *b = a + 2 * s;
                G[i][j] = {a[0] + b[1], a[1] - b[0]};
            } else {
                G[i][j] = p[i * s + j];
            }
        }
    return G;
}

// Y = Y0 + X C. Y0 may be null or Y. Rows are independent, so they may be split.
template <class T>
void update(idx_t n, const T *X, const Dense<Wide<T>> &C, const T *Y0, T *Y, double sign = 1,
            Executor exec = {}) {
    const auto c = dense::coefficients<T>(C, sign);
    const idx_t in = C.rows, out = C.cols;
    exec.ranges(n, Executor::grain(dense::parts<T> * (in + out)), [&](idx_t a, idx_t b) {
        dense::update(b - a, dense::reals(X + a * in), c, Y0 ? dense::reals(Y0 + a * out) : nullptr,
                      dense::reals(Y + a * out));
    });
}

template <class T> std::vector<double> column_norms(const T *X, idx_t n, idx_t s) {
    std::vector<double> sum(s);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t j = 0; j < s; ++j) {
            const double a = std::real(X[i * s + j]), b = std::imag(X[i * s + j]);
            sum[j] += a * a + b * b;
        }
    for (idx_t j = 0; j < s; ++j) {
        // Scale a column whose squares may have over- or underflowed.
        if (sum[j] > 1e-280 && sum[j] < 1e300) {
            sum[j] = std::sqrt(sum[j]);
            continue;
        }
        double largest = 0;
        for (idx_t i = 0; i < n; ++i) {
            const double a = std::abs(std::real(X[i * s + j])), b = std::abs(std::imag(X[i * s + j]));
            if (!std::isfinite(a) || !std::isfinite(b)) largest = std::numeric_limits<double>::infinity();
            largest = std::max({largest, a, b});
        }
        if (largest == 0 || !std::isfinite(largest)) {
            sum[j] = largest;
            continue;
        }
        int e = 0;
        std::frexp(largest, &e);
        double scaled = 0;
        for (idx_t i = 0; i < n; ++i) {
            const double a = std::ldexp(double(std::real(X[i * s + j])), -e);
            const double b = std::ldexp(double(std::imag(X[i * s + j])), -e);
            scaled += a * a + b * b;
        }
        sum[j] = std::ldexp(std::sqrt(scaled), e);
    }
    return sum;
}

template <class T>
std::vector<T> take(const std::vector<T> &X, idx_t n, idx_t s, const std::vector<idx_t> &columns) {
    const idx_t m = columns.size();
    std::vector<T> Y(n * m);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t j = 0; j < m; ++j) Y[i * m + j] = X[i * s + columns[j]];
    return Y;
}

struct Breakdown {};

// Dubrulle's block CG (DR-BCG) for one group of columns. R = Q sigma with
// Q^H M^-1 Q = I replaces the residual block. Each iteration applies A and M^-1 once.
//
// S^H Q = I and the short recurrence of S need a Hermitian M. If M is not Hermitian,
// both are replaced by explicit projections as in flexible CG.
template <class T> struct BlockCG {
    using W = Wide<T>;
    using R = real_t<T>;
    using Columns = std::vector<idx_t>;

    idx_t n, k;
    const T *b;
    T *x;
    const double *limits;
    Action<T> A, M;
    Action<W> wide_A;
    std::function<void(const std::vector<double> &)> callback;
    Executor exec{};  // splits rows; every result keeps the serial bits

    std::vector<double> norms;
    int inverse_shift = 0;
    bool shift_known = false, flexible = false;
    std::vector<T> Q, S, V, Y;  // V holds the new residual factor, Y holds A S or M^-1 V

    // Y = op(X) is not finite. A diverging iteration is a breakdown, anything else an error.
    void check_block(const T *X, const T *Y, idx_t s, const char *message) const {
        for (idx_t i = 0; i < n * s; ++i)
            if (!within(X[i], std::numeric_limits<R>::max_exponent / 2)) throw Breakdown{};
        check(Y, n * s, message);
        throw Breakdown{};
    }

    static bool within(const T &v, int e) {
        const R bound = std::ldexp(R(1), e);
        return std::abs(std::real(v)) <= bound && std::abs(std::imag(v)) <= bound;
    }

    void apply_inverse(const T *X, T *Z, idx_t s) {
        M(X, Z, s);
        if (!shift_known) {
            int ex = exponent(X, n * s), ez = exponent(Z, n * s);
            inverse_shift = ez - ex;
            if (std::abs(inverse_shift) <= std::numeric_limits<R>::max_exponent / 4) inverse_shift = 0;
            shift_known = true;
        }
        if (inverse_shift)
            for (idx_t i = 0; i < n * s; ++i) Z[i] = scale(Z[i], -inverse_shift);
    }

    template <class U> static int exponent(const U *v, idx_t count, idx_t stride = 1) {
        real_t<U> largest = 0;
        for (idx_t i = 0; i < count; ++i)
            largest = std::max({largest, std::abs(std::real(v[i * stride])),
                                std::abs(std::imag(v[i * stride]))});
        int e = 0;
        std::frexp(largest, &e);
        return e;
    }

    std::vector<T> start(const Columns &c) const {
        const idx_t m = c.size();
        std::vector<T> v(n * m);
        for (idx_t i = 0; i < n; ++i)
            for (idx_t j = 0; j < m; ++j) v[i * m + j] = x[i * k + c[j]];
        return v;
    }

    // b - A v for the columns c.
    std::vector<W> residual(const std::vector<T> &v, const Columns &c) const {
        const idx_t m = c.size();
        std::vector<W> r(n * m);
        if (wide_A) {
            const std::vector<W> w(v.begin(), v.end());
            wide_A(w.data(), r.data(), m);
        } else {
            std::vector<T> y(n * m);
            A(v.data(), y.data(), m);
            std::copy(y.begin(), y.end(), r.begin());
        }
        for (idx_t i = 0; i < n; ++i)
            for (idx_t j = 0; j < m; ++j) r[i * m + j] = W(b[i * k + c[j]]) - r[i * m + j];
        return r;
    }

    // Corrections to the columns of a group, times 2^-e.
    struct Correction {
        std::vector<T> last, met;  // met holds a column when its estimate was below its bound
        std::vector<double> size;  // estimate of the column in met
    };

    struct Trial {
        std::vector<T> x;
        std::vector<double> norm;  // infinite if x or its residual overflows
    };

    // x + D for the columns pick of the group, with recomputed residual norms.
    Trial evaluate(const std::vector<T> &D, const Columns &columns, const std::vector<int> &e,
                   const Columns &pick) const {
        const idx_t m = columns.size(), p = pick.size();
        Columns c(p);
        for (idx_t j = 0; j < p; ++j) c[j] = columns[pick[j]];
        Trial t{start(c), std::vector<double>(p)};
        std::vector<R> largest(p);
        std::vector<char> lost(p);
        for (idx_t i = 0; i < n; ++i)
            for (idx_t j = 0; j < p; ++j) {
                T &v = t.x[i * p + j];
                v += scale(D[i * m + pick[j]], e[pick[j]]);
                largest[j] = std::max({largest[j],
                                       std::abs(std::real(v)), std::abs(std::imag(v))});
                if (!finite(v)) lost[j] = 1;
            }
        const R huge = std::ldexp(R(1), std::numeric_limits<R>::max_exponent - 16);
        for (idx_t j = 0; j < p; ++j)
            if (largest[j] > huge) lost[j] = 1;
        for (idx_t j = 0; j < p; ++j)
            for (idx_t i = 0; lost[j] && i < n; ++i) t.x[i * p + j] = 0;
        t.norm = column_norms(residual(t.x, c).data(), n, p);
        for (idx_t j = 0; j < p; ++j)
            if (lost[j]) t.norm[j] = std::numeric_limits<double>::infinity();
        return t;
    }

    void accept(const Trial &t, idx_t j, idx_t column) {
        const idx_t p = t.norm.size();
        for (idx_t i = 0; i < n; ++i) x[i * k + column] = t.x[i * p + j];
        norms[column] = t.norm[j];
    }

    // Accept the columns in met that pass the residual check.
    void recover(const Correction &D, const Columns &columns, const std::vector<int> &e, Columns pick) {
        const auto missing = [&](idx_t j) { return !std::isfinite(D.size[j]); };
        pick.erase(std::remove_if(pick.begin(), pick.end(), missing), pick.end());
        if (pick.empty()) return;
        const Trial t = evaluate(D.met, columns, e, pick);
        for (size_t j = 0; j < pick.size(); ++j)
            if (t.norm[j] <= limits[columns[pick[j]]]) accept(t, j, columns[pick[j]]);
    }

    // Factor V = Q C with Q^H M^-1 Q = I, without columns that are roundoff, and set
    // S = M^-1 Q + S C^H when follow is set, S = M^-1 Q otherwise. V, Y are overwritten.
    //
    // Pivoted Cholesky QR in the M^-1 inner product. Columns left over by one pass are
    // orthogonalized again and enter the next pass with a new M^-1 product.
    Dense<W> basis(idx_t s, const std::vector<double> &size, std::vector<double> noise, bool follow) {
        const double cut = std::sqrt(double(std::numeric_limits<R>::epsilon()));
        for (idx_t j = 0; j < s; ++j)
            noise[j] = 100 * double(std::numeric_limits<R>::epsilon()) * std::max(noise[j], size[j]);
        Columns rest;
        for (idx_t j = 0; j < s; ++j)
            if (size[j] > noise[j]) rest.push_back(j);
        std::vector<T> v;
        if (idx_t(rest.size()) < s) v = take(V, n, s, rest);
        else v.swap(V);
        struct Part {
            std::vector<T> q, z;
            Dense<W> row;
        };
        std::vector<Part> done;
        while (!rest.empty()) {
            idx_t m = rest.size();
            std::vector<T> y;
            y.swap(Y);
            y.resize(n * m);
            apply_inverse(v.data(), y.data(), m);
            auto G = gram(v.data(), y.data(), n, m, exec);
            Columns good;
            for (idx_t j = 0; j < m; ++j) {
                const double d = std::real(G[j][j]);
                if (!std::isfinite(d))
                    check_block(v.data(), y.data(), m, "preconditioner returned NaN or Inf");
                if (done.empty() && !(d > 0)) throw Breakdown{};
                if (d > 0) good.push_back(j);
            }
            if (idx_t(good.size()) < m) {
                v = take(v, n, m, good), y = take(y, n, m, good);
                m = good.size();
                for (idx_t j = 0; j < m; ++j) rest[j] = rest[good[j]];
                rest.resize(m);
                if (!m) break;
                G = gram(v.data(), y.data(), n, m, exec);
            }
            std::vector<double> d(m);
            for (idx_t j = 0; j < m; ++j) d[j] = std::sqrt(std::real(G[j][j]));
            for (idx_t i = 0; i < m; ++i)
                for (idx_t j = 0; j < m; ++j) G[i][j] /= d[i] * d[j];
            Dense<W> C;
            Columns p;
            idx_t rank = cholesky(G, cut, false, C, p);
            if (rank < m) rank = cholesky(std::move(G), cut, true, C, p);
            const auto inverse = upper_inverse(C, rank);
            Dense<W> select(m, rank), row(rank, s);
            for (idx_t i = 0; i < rank; ++i)
                for (idx_t j = 0; j < rank; ++j) select[p[i]][j] = inverse[i][j] / d[p[i]];
            for (idx_t i = 0; i < rank; ++i)
                for (idx_t j = 0; j < m; ++j) row[i][rest[p[j]]] = C[i][j] * d[p[j]];
            if (rank == m && done.empty()) {
                advance(v.data(), y.data(), m, select, row, follow);
                V.swap(v), Y.swap(y);
                return row;
            }
            Part part{std::vector<T>(n * rank), std::vector<T>(n * rank), std::move(row)};
            krylov::update(n, v.data(), select, static_cast<const T *>(nullptr), part.q.data(), 1, exec);
            krylov::update(n, y.data(), select, static_cast<const T *>(nullptr), part.z.data(), 1, exec);
            Y.swap(y);
            done.push_back(std::move(part));
            Columns trail(p.begin() + rank, p.end()), left;
            for (idx_t j : trail) left.push_back(rest[j]);
            rest = left;
            if (rest.empty()) break;
            v = take(v, n, m, trail);
            m = rest.size();
            const auto &last = done.back().row;
            Dense<W> c(rank, m);
            for (idx_t i = 0; i < rank; ++i)
                for (idx_t j = 0; j < m; ++j) c[i][j] = last[i][rest[j]];
            krylov::update(n, done.back().q.data(), c, v.data(), v.data(), -1, exec);
            for (int pass = 0; pass < 2; ++pass)
                for (Part &o : done) {
                    const idx_t r = o.row.rows;
                    const auto h = product(o.z.data(), r, v.data(), m, n, exec);
                    krylov::update(n, o.q.data(), h, v.data(), v.data(), -1, exec);
                    for (idx_t i = 0; i < r; ++i)
                        for (idx_t j = 0; j < m; ++j) o.row[i][rest[j]] += h[i][j];
                }
            const auto left_size = column_norms(v.data(), n, m);
            Columns keep;
            for (idx_t j = 0; j < m; ++j)
                if (left_size[j] > noise[rest[j]]) keep.push_back(j);
            if (idx_t(keep.size()) < m) {
                v = take(v, n, m, keep);
                for (size_t j = 0; j < keep.size(); ++j) rest[j] = rest[keep[j]];
                rest.resize(keep.size());
            }
        }
        // Join the parts.
        idx_t rank = 0;
        for (const Part &o : done) rank += o.row.rows;
        Dense<W> C(rank, s), identity(rank, rank);
        V.assign(n * rank, T(0)), Y.assign(n * rank, T(0));
        idx_t at = 0;
        for (const Part &o : done) {
            const idx_t r = o.row.rows;
            for (idx_t i = 0; i < r; ++i) std::copy_n(o.row[i], s, C[at + i]);
            for (idx_t l = 0; l < n; ++l) {
                std::copy_n(o.q.data() + l * r, r, V.data() + l * rank + at);
                std::copy_n(o.z.data() + l * r, r, Y.data() + l * rank + at);
            }
            at += r;
        }
        for (idx_t i = 0; i < rank; ++i) identity[i][i] = 1;
        if (rank) advance(V.data(), Y.data(), rank, identity, C, follow);
        return C;
    }

    // Q = v F, S = y F + S C^H.
    void advance(const T *v, const T *y, idx_t m, const Dense<W> &F, const Dense<W> &C, bool follow) {
        constexpr idx_t w = dense::parts<T>;
        const idx_t r = F.cols, s = C.cols;
        const auto f = dense::coefficients<T>(F);
        const auto c = dense::coefficients<T>(adjoint(C));
        Q.resize(n * r);
        if (!follow) S.resize(n * r);
        const idx_t step = dense::chunk(w * std::max(m, s));
        const R *none = nullptr;
        if (exec && n > step) {
            // Rows are independent; a new S keeps threads from reading rows already written.
            std::vector<T> next(n * r);
            exec.ranges(n, std::max(step, Executor::grain(w * (m + s + r))), [&](idx_t a, idx_t b) {
                R *out = dense::reals(next.data() + a * r);
                dense::update(b - a, dense::reals(v + a * m), f, none, dense::reals(Q.data() + a * r));
                dense::update(b - a, dense::reals(y + a * m), f, none, out);
                if (follow) dense::update(b - a, dense::reals(S.data() + a * s), c, out, out);
            });
            S.swap(next);
            return;
        }
        std::vector<T> old(follow ? step * s : 0);
        for (idx_t i = 0; i < n; i += step) {
            const idx_t rows = std::min(step, n - i);
            R *out = dense::reals(S.data() + i * r);
            // r <= s, so the shrinking rows of S never overtake the ones still to be read.
            if (follow) std::copy_n(S.data() + i * s, rows * s, old.data());
            dense::update(rows, dense::reals(v + i * m), f, none, dense::reals(Q.data() + i * r));
            dense::update(rows, dense::reals(y + i * m), f, none, out);
            if (follow) dense::update(rows, dense::reals<T>(old.data()), c, out, out);
        }
        S.resize(n * r);
    }

    // Whether Q^H S with S = M^-1 Q shows that M is not Hermitian.
    bool asymmetric(idx_t s) const {
        const auto G = product(Q.data(), s, S.data(), s, n, exec);
        double largest = 0, gap = 0;
        for (idx_t i = 0; i < s; ++i)
            for (idx_t j = 0; j < s; ++j) {
                largest = std::max(largest, absval(G[i][j]));
                gap = std::max(gap, absval(G[i][j] - conjv(G[j][i])));
            }
        return gap > 1000 * double(std::numeric_limits<R>::epsilon()) * largest;
    }

    // xi = (S^H A S)^-1 by Cholesky factorization.
    static Dense<W> invert(Dense<W> G) {
        const idx_t s = G.rows;
        std::vector<double> d(s);
        for (idx_t j = 0; j < s; ++j) {
            d[j] = std::sqrt(std::real(G[j][j]));
            if (!(d[j] > 0) || !std::isfinite(d[j])) throw Breakdown{};
        }
        for (idx_t i = 0; i < s; ++i)
            for (idx_t j = 0; j < s; ++j) G[i][j] /= d[i] * d[j];
        Dense<W> C;
        Columns p;
        if (cholesky(std::move(G), 0, true, C, p) < s) throw Breakdown{};
        const auto inverse = upper_inverse(C, s);
        const auto product = multiply(inverse, adjoint(inverse));
        Dense<W> xi(s, s);
        for (idx_t i = 0; i < s; ++i)
            for (idx_t j = 0; j < s; ++j) xi[p[i]][p[j]] = product[i][j] / (d[p[i]] * d[p[j]]);
        return xi;
    }

    // Iterate on A D = residual until the estimated norms meet bound. Returns false on breakdown.
    bool cycle(const std::vector<double> &bound, const std::vector<int> &e, const Columns &columns,
               Correction &correction, idx_t &step, idx_t limit) {
        std::vector<T> &D = correction.last;
        constexpr idx_t w = dense::parts<T>;
        // Residuals cannot grow this much if A and M are positive definite.
        const double eps = std::numeric_limits<R>::epsilon();
        const double growth = std::min(std::pow(eps, -4), std::sqrt(double(std::numeric_limits<R>::max())));
        const idx_t m = columns.size();
        idx_t s = m;
        try {
            Dense<W> sigma = basis(m, column_norms(V.data(), n, m), std::vector<double>(m), false);
            flexible = flexible || asymmetric(sigma.rows);
            for (;;) {
                s = sigma.rows;
                Y.resize(n * s);
                A(S.data(), Y.data(), s);
                auto G = gram(S.data(), Y.data(), n, s, exec);
                for (const W &g : G.a)
                    if (!finite(g)) check_block(S.data(), Y.data(), s, "operator returned NaN or Inf");
                const auto xi = invert(std::move(G));
                ++step;
                const auto length =
                    flexible ? multiply(xi, product(S.data(), s, Q.data(), s, n, exec)) : xi;
                const auto to_x = dense::coefficients<T>(multiply(length, sigma));
                const auto to_r = dense::coefficients<T>(length, -1);
                V.resize(n * s);
                std::vector<double> p(w * s * w * s), scale_q(s);
                const idx_t rows = dense::chunk(w * s);
                // D += S to_x and V = Q + Y to_r row by row; V^H V by chunks in chunk order.
                chunked_sum(n, rows, idx_t(p.size()), exec, p.data(),
                            [&](idx_t i, idx_t c, double *out) {
                    R *d = dense::reals(D.data() + i * m), *v = dense::reals(V.data() + i * s);
                    const R *q = dense::reals(Q.data() + i * s);
                    dense::update(c, dense::reals(S.data() + i * s), to_x, static_cast<const R *>(d), d);
                    dense::update(c, dense::reals(Y.data() + i * s), to_r, q, v);
                    dense::product(c, v, w * s, v, w * s, true, out);
                });
                // The squares of Q run over all rows in order, as one sum per column.
                const R *q = dense::reals(Q.data());
                for (idx_t r = 0; r < n * s; r += s)
                    for (idx_t j = 0; j < s; ++j)
                        for (idx_t part = w * j; part < w * j + w; ++part)
                            scale_q[j] += double(q[w * r + part]) * double(q[w * r + part]);
                const auto H = dense::hermitian<T>(p, s);
                const auto Hs = multiply(H, sigma);
                bool converged = true;
                std::vector<double> estimate(m), size(s);
                for (idx_t j = 0; j < m; ++j) {
                    double sum = 0;
                    for (idx_t i = 0; i < s; ++i) sum += std::real(mul(conjv(sigma[i][j]), Hs[i][j]));
                    estimate[j] = std::sqrt(std::max(sum, 0.));
                    if (!(estimate[j] <= growth)) throw Breakdown{};
                    converged = converged && estimate[j] <= bound[j];
                }
                if (converged || step == limit) return true;
                // A column can grow again if A is singular and another one is inconsistent.
                for (idx_t j = 0; j < m; ++j)
                    if (estimate[j] <= bound[j] && estimate[j] < 0.1 * correction.size[j]) {
                        correction.met.resize(n * m);
                        for (idx_t i = 0; i < n; ++i) correction.met[i * m + j] = D[i * m + j];
                        correction.size[j] = estimate[j];
                    }
                for (idx_t j = 0; j < m; ++j) norms[columns[j]] = std::ldexp(estimate[j], e[j]);
                for (idx_t j = 0; j < s; ++j) {
                    size[j] = std::sqrt(std::real(H[j][j]));
                    scale_q[j] = std::sqrt(scale_q[j]);
                }
                std::vector<T> old_s, old_w;
                if (flexible) old_s.swap(S), old_w.swap(Y);
                Dense<W> zeta;
                try {
                    zeta = basis(s, size, scale_q, !flexible);
                } catch (const Breakdown &) {
                    if (callback) callback(norms);
                    throw;
                }
                if (!zeta.rows) return true;  // solve reports this step with recomputed norms
                if (callback) callback(norms);
                if (flexible) {
                    const auto h = product(old_w.data(), s, S.data(), zeta.rows, n, exec);
                    krylov::update(n, old_s.data(), multiply(xi, h), S.data(), S.data(), -1, exec);
                }
                sigma = multiply(zeta, sigma);
            }
        } catch (const Breakdown &) {
            return false;
        }
    }

    // Columns that fail the final residual check start again. If a block breaks down, its
    // unfinished columns start over in two halves from the last checked solution, so that a
    // column with a component where A or M is not positive definite does not spoil the others.
    std::vector<idx_t> solve(idx_t limit) {
        std::vector<idx_t> info(k);
        Columns all(k);
        for (idx_t j = 0; j < k; ++j) all[j] = j;
        {
            const auto r = residual(start(all), all);
            check(r.data(), n * k, "residual contains NaN or Inf");
            norms = column_norms(r.data(), n, k);
        }
        auto failing = [&](const Columns &c) {
            Columns f;
            for (idx_t j : c)
                if (!(norms[j] <= limits[j])) f.push_back(j);
            return f;
        };
        std::vector<std::pair<Columns, idx_t>> stack{{failing(all), 0}};
        while (!stack.empty()) {
            const auto [columns, checked_step] = std::move(stack.back());
            stack.pop_back();
            idx_t step = checked_step;
            const idx_t m = columns.size();
            if (!m) continue;
            std::vector<double> bound(m), checked(m);
            std::vector<int> e(m);
            Columns pick(m);
            for (idx_t j = 0; j < m; ++j) pick[j] = j, checked[j] = norms[columns[j]];
            {
                const auto r = residual(start(columns), columns);
                V.resize(n * m);
                for (idx_t j = 0; j < m; ++j) {
                    e[j] = exponent(r.data() + j, n, m);
                    bound[j] = std::ldexp(limits[columns[j]], -e[j]);
                    for (idx_t i = 0; i < n; ++i) V[i * m + j] = T(scale(r[i * m + j], -e[j]));
                }
            }
            Correction D{std::vector<T>(n * m), {},
                         std::vector<double>(m, std::numeric_limits<double>::infinity())};
            const bool finished = cycle(bound, e, columns, D, step, limit);
            for (idx_t j = 0; j < m; ++j) norms[columns[j]] = checked[j];
            if (!finished && m > 1) {
                recover(D, columns, e, pick);
                const Columns rest = failing(columns);
                const auto middle = rest.begin() + (rest.size() + 1) / 2;
                stack.push_back({{middle, rest.end()}, checked_step});
                stack.push_back({{rest.begin(), middle}, checked_step});
                continue;
            }
            Columns overflow, late;
            {
                const Trial t = evaluate(D.last, columns, e, pick);
                std::vector<T>().swap(D.last);
                for (idx_t j = 0; j < m; ++j)
                    if (!(t.norm[j] <= limits[columns[j]])) late.push_back(j);
                recover(D, columns, e, late);
                for (idx_t j = 0; j < m; ++j) {
                    const idx_t c = columns[j];
                    if (norms[c] <= limits[c]) continue;  // recovered
                    if (std::isfinite(t.norm[j])) accept(t, j, c);
                    else overflow.push_back(c);
                }
            }
            if (callback) callback(norms);
            const Columns failed = failing(columns);
            if (!finished || step == limit) {
                for (idx_t j : failed) info[j] = finished ? limit : -(step + 1);
            } else {
                stack.push_back({failed, step});
            }
            for (idx_t j : overflow)
                if (info[j] > 0) info[j] = -step;
        }
        return info;
    }
};

} // namespace schurilu::krylov
