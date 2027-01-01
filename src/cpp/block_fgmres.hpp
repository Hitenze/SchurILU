#pragma once

// Block flexible GMRES. Blocks here are stored by columns; operators take them by rows.

#include "krylov.hpp"
#include <cstdlib>
#include <memory>

namespace schurilu::krylov {

// BLAS and LAPACK routines, taken from SciPy at run time.
template <class T> struct Lapack {
    using R = real_t<T>;
    using Int = int;
    void (*gemm_)(char *, char *, Int *, Int *, Int *, T *, T *, Int *, T *, Int *, T *, T *,
                  Int *);
    void (*potrf_)(char *, Int *, T *, Int *, Int *);
    void (*trtri_)(char *, char *, Int *, T *, Int *, Int *);
    void (*geqrf_)(Int *, Int *, T *, Int *, T *, T *, Int *, Int *);
    void (*orgqr_)(Int *, Int *, Int *, T *, Int *, T *, T *, Int *, Int *);
    std::conditional_t<is_complex<T>::value,
        void (*)(char *, char *, Int *, Int *, T *, Int *, R *, T *, Int *, T *, Int *, T *, Int *,
                 R *, Int *),
        void (*)(char *, char *, Int *, Int *, T *, Int *, R *, T *, Int *, T *, Int *, T *, Int *,
                 Int *)>
        gesvd_;

    // C = alpha op(A) op(B) + beta C, with op(A) m x k and op(B) k x n.
    void gemm(char ta, char tb, idx_t m, idx_t n, idx_t k, T alpha, const T *A, idx_t lda,
              const T *B, idx_t ldb, T beta, T *C, idx_t ldc) const {
        if (!m || !n) return;
        Int im = Int(m), in = Int(n), ik = Int(k), la = ld(lda), lb = ld(ldb), lc = ld(ldc);
        gemm_(&ta, &tb, &im, &in, &ik, &alpha, const_cast<T *>(A), &la, const_cast<T *>(B), &lb,
              &beta, C, &lc);
    }

    // Upper triangular C with C^H C = G; false if G is not numerically positive definite.
    bool cholesky(T *G, idx_t n) const {
        char uplo = 'U';
        Int in = Int(n), info = 0;
        potrf_(&uplo, &in, G, &in, &info);
        return info == 0;
    }

    bool invert(T *C, idx_t n) const {
        char uplo = 'U', diag = 'N';
        Int in = Int(n), info = 0;
        trtri_(&uplo, &diag, &in, C, &in, &info);
        return info == 0;
    }

    // Householder QR of the m x n matrix A. A receives the first q columns of Q and C, of
    // size min(m, n) x n, the triangular factor.
    void qr(T *A, idx_t m, idx_t n, idx_t q, std::vector<T> &C) const {
        const idx_t k = std::min(m, n);
        std::vector<T> tau(k + 1), work(1);
        Int im = Int(m), in = Int(n), iq = Int(q), ik = Int(k), la = ld(m), info = 0;
        for (Int size = -1;;) {
            geqrf_(&im, &in, A, &la, tau.data(), work.data(), &size, &info);
            if (size >= 0) break;
            size = grow(work);
        }
        C.assign(k * n, T(0));
        for (idx_t j = 0; j < n; ++j) std::copy_n(A + j * m, std::min(j + 1, k), &C[j * k]);
        for (Int size = -1;;) {
            orgqr_(&im, &iq, &ik, A, &la, tau.data(), work.data(), &size, &info);
            if (size >= 0) break;
            size = grow(work);
        }
    }

    // Thin SVD A = U diag(s) Vh of an m x n matrix, which is overwritten.
    void svd(std::vector<T> &A, idx_t m, idx_t n, std::vector<T> &U, std::vector<R> &s,
             std::vector<T> &Vh) const {
        const idx_t k = std::min(m, n);
        U.assign(m * k, T(0)), Vh.assign(k * n, T(0)), s.assign(k, R(0));
        if (!k) return;
        std::vector<T> work(1);
        std::vector<R> rwork(is_complex<T>::value ? 5 * k : 0);
        char job = 'S';
        Int im = Int(m), in = Int(n), ik = Int(k), info = 0;
        for (Int size = -1;;) {
            if constexpr (is_complex<T>::value)
                gesvd_(&job, &job, &im, &in, A.data(), &im, s.data(), U.data(), &im, Vh.data(),
                       &ik, work.data(), &size, rwork.data(), &info);
            else
                gesvd_(&job, &job, &im, &in, A.data(), &im, s.data(), U.data(), &im, Vh.data(),
                       &ik, work.data(), &size, &info);
            if (size >= 0) break;
            size = grow(work);
        }
        if (info) throw std::runtime_error("SVD did not converge");
    }

private:
    static Int ld(idx_t n) { return Int(std::max<idx_t>(1, n)); }
    static Int grow(std::vector<T> &work) {
        const Int size = std::max(Int(1), Int(std::real(work[0])));
        work.resize(size);
        return size;
    }
};

// Memory that is not touched before use, since a solve may need little of its basis.
template <class T> class Buffer {
    std::unique_ptr<T, void (*)(void *)> data{nullptr, std::free};

public:
    explicit Buffer(idx_t rows, idx_t cols) {
        const size_t r = size_t(std::max<idx_t>(rows, 1)), c = size_t(std::max<idx_t>(cols, 1));
        if (c > std::numeric_limits<size_t>::max() / sizeof(T) / r) throw std::bad_alloc();
        data.reset(static_cast<T *>(std::calloc(r * c, sizeof(T))));
        if (!data) throw std::bad_alloc();
    }
    T *get() { return data.get(); }
};

template <class S, class D> void to_rows(const S *X, idx_t n, idx_t w, D *Y) {
    for (idx_t start = 0; start < n; start += 64)
        for (idx_t j = 0; j < w; ++j)
            for (idx_t i = start; i < std::min(n, start + 64); ++i) Y[i * w + j] = D(X[j * n + i]);
}

template <class T> void to_columns(const T *X, idx_t n, idx_t w, T *Y) {
    for (idx_t start = 0; start < n; start += 64)
        for (idx_t j = 0; j < w; ++j)
            for (idx_t i = start; i < std::min(n, start + 64); ++i) Y[j * n + i] = X[i * w + j];
}

struct ColumnLimits {
    Tolerance threshold;
    double norm; // of b, as norm * 2^exponent
    int exponent;
};

struct Deflation {
    double start, step; // fractions of the threshold; step = 0: no deflation inside a cycle
    double rounding;    // relative size of a direction that is only rounding error
};

template <class T> class BlockSolver {
    using R = real_t<T>;
    using W = Wide<T>;
    const Lapack<T> &la;
    Deflation deflation;
    idx_t n, width, size;
    idx_t directions = 0; // in the last cycle
    Buffer<T> V_, Z_, theta_, H_;
    T *V, *Z, *theta, *H;
    std::vector<T> in, out, G, h, tail, corner, U, Vh, work;
    std::vector<R> sigma;
    std::vector<double> scales; // norms of A Z
    std::vector<double> rests, targets; // least residuals and thresholds, for residuals of norm one

public:
    Action<T> A, M;
    Action<W> wide_A; // for true residuals; A when empty
    // Under schurilu.parallel: rows split over the threads. With split = true the dense products
    // are too, in fixed blocks of block_rows rows, one BLAS call per cache-sized piece, and the
    // blocks' sums are added in block order, so repeats with the same thread count give the same
    // bits. The small dense steps still run in that BLAS, so another thread count can change the
    // last bits; results differ from the serial solver at rounding level.
    Executor exec{};
    bool split = false;
    int matrix_shift = 0;
    std::function<void(const std::vector<double> &, const std::vector<idx_t> &)> callback;

    BlockSolver(const Lapack<T> &la, Deflation deflation, idx_t n, idx_t width, idx_t steps)
        : la(la), deflation(deflation), n(n), width(width),
          size(std::min(std::min(steps, n) * width, n)), V_(n, size + width), Z_(n, size),
          theta_(size + width, size + width), H_(size, size), V(V_.get()), Z(Z_.get()),
          theta(theta_.get()), H(H_.get()), in(n * width), out(n * width), scales(size) {}

    // Solve for the columns of B, starting from X. Return the info of each column.
    std::vector<idx_t> solve(const T *B, T *X, const std::vector<ColumnLimits> &limits,
                             idx_t limit) {
        idx_t p = width, used = 0;
        std::vector<idx_t> active(p), info(p), exponents(p);
        std::vector<int> e(p), best_e;
        std::vector<double> beta(p), best, norms(p), noise(p), threshold(p), floor(p);
        std::vector<T> residual(n * p), step(n * p), best_X(X, X + n * p);
        for (idx_t j = 0; j < p; ++j) active[j] = j;
        const auto report = [&](const std::vector<double> &values) {
            if (!callback) return;
            for (idx_t i = 0; i < p; ++i) norms[active[i]] = values[i], exponents[active[i]] = e[i];
            callback(norms, exponents);
        };
        residuals(B, active, X, residual.data(), beta.data(), e.data());
        best = beta, best_e = e;
        for (idx_t j = 0; j < p; ++j)
            noise[j] = std::max(limits[j].norm, std::ldexp(beta[j], e[j] - limits[j].exponent));
        norms = beta;
        exponents.assign(e.begin(), e.end());
        for (;;) {
            idx_t left = 0;
            for (idx_t i = 0; i < p; ++i) {
                const idx_t j = active[i];
                const double t = limits[j].threshold(e[i]);
                info[j] = beta[i] <= t ? 0 : std::max<idx_t>(1, used);
                if (!info[j]) continue;
                active[left] = j, beta[left] = beta[i], e[left] = e[i], threshold[left] = t;
                floor[left] = deflation.rounding * std::ldexp(noise[j], limits[j].exponent - e[i]);
                std::copy_n(residual.data() + i * n, n, residual.data() + left * n);
                ++left;
            }
            p = left;
            if (!p || used >= limit) {
                // Residuals can grow for a while; return the best solution of a column that failed.
                for (idx_t i = 0; i < p; ++i)
                    std::copy_n(best_X.data() + active[i] * n, n, X + active[i] * n);
                return info;
            }
            used += cycle(residual.data(), p, beta, threshold, floor, limit - used, report);

            const auto update = [&](idx_t i, const T *delta, T *dest) {
                const T *x = X + active[i] * n;
                const int shift = e[i] - matrix_shift;
                const R factor = std::ldexp(R(1), shift);
                for (idx_t l = 0; l < n; ++l)
                    dest[l] = add_scaled(x[l], delta[l] * R(beta[i]), shift, factor);
            };
            correct(step.data(), p, [&](idx_t i, const T *delta) {
                // Try the full correction without changing X or reporting an extra step.
                const idx_t j = active[i];
                update(i, delta, out.data());
                for (idx_t l = 0; l < n; ++l)
                    if (!finite(out[l])) return false;
                int exponent;
                try {
                    const double norm = true_residual(n, B + j * n, A, wide_A, out.data(),
                                                      residual.data(), exponent);
                    return norm <= limits[j].threshold(exponent);
                } catch (const std::invalid_argument &) { // the trial product overflowed
                    return false;
                }
            });
            for (idx_t i = 0; i < p; ++i)
                update(i, step.data() + i * n, X + active[i] * n);
            active.resize(p);
            residuals(B, active, X, residual.data(), beta.data(), e.data());
            for (idx_t i = 0; i < p; ++i) {
                const idx_t j = active[i];
                if (std::ldexp(beta[i], e[i] - best_e[j]) >= best[j]) continue;
                best[j] = beta[i], best_e[j] = e[i];
                std::copy_n(X + j * n, n, best_X.data() + j * n);
            }
            report(beta);
        }
    }

private:
    // f(first, last) over row ranges, on the threads when there are any.
    template <class F> void over_rows(idx_t rows, idx_t width, const F &f) const {
        exec.ranges(rows, std::max<idx_t>(64, Executor::grain(width)), f);
    }

    void gather(const T *X, idx_t w, T *Y) const { // columns to rows
        over_rows(n, w, [&](idx_t a, idx_t b) {
            for (idx_t i = a; i < b; ++i)
                for (idx_t j = 0; j < w; ++j) Y[i * w + j] = X[j * n + i];
        });
    }

    void scatter(const T *X, idx_t w, T *Y) const { // rows to columns
        over_rows(n, w, [&](idx_t a, idx_t b) {
            for (idx_t j = 0; j < w; ++j)
                for (idx_t i = a; i < b; ++i) Y[j * n + i] = X[i * w + j];
        });
    }

    // Scaled residuals of the given columns.
    void residuals(const T *B, const std::vector<idx_t> &columns, const T *X, T *r, double *beta,
                   int *e) {
        const idx_t p = columns.size();
        std::vector<W> x(n * p), Ax(n * p);
        for (idx_t i = 0; i < p; ++i)
            for (idx_t l = 0; l < n; ++l) x[l * p + i] = W(X[columns[i] * n + l]);
        if constexpr (std::is_same_v<T, W>)
            (wide_A ? wide_A : A)(x.data(), Ax.data(), p);
        else
            wide_A(x.data(), Ax.data(), p);
        for (idx_t i = 0; i < p; ++i) {
            System<T> column{n, B + columns[i] * n, {}, {},
                             [&](const W *, W *y, idx_t) {
                                 for (idx_t l = 0; l < n; ++l) y[l] = Ax[l * p + i];
                             }, {}, {}, 0};
            beta[i] = column.residual(X + columns[i] * n, r + i * n, e[i]);
        }
    }

    // Fixed row blocks for the split dense products; a multiple of their piece sizes.
    static constexpr idx_t block_rows = 8192;

    // f(block, first, last) for each fixed block of rows, spread over the threads.
    template <class F> void over_blocks(idx_t rows, const F &f) const {
        exec.rows((rows + block_rows - 1) / block_rows, 1, [&](idx_t b) {
            f(b, b * block_rows, std::min(rows, (b + 1) * block_rows));
        });
    }

    // X = X F for an n x k block and a k x r matrix, r <= k.
    void rotate(T *X, idx_t rows, idx_t ld, idx_t k, const T *F, idx_t r) {
        constexpr idx_t chunk = 256;
        const auto apply = [&](idx_t first, idx_t last, std::vector<T> &w) {
            w.resize(chunk * std::max(r, idx_t(1)));
            for (idx_t i = first; i < last; i += chunk) {
                const idx_t m = std::min(chunk, last - i);
                la.gemm('N', 'N', m, r, k, T(1), X + i, ld, F, k, T(0), w.data(), m);
                for (idx_t j = 0; j < r; ++j) std::copy_n(w.data() + j * m, m, X + i + j * ld);
            }
        };
        if (!split) return apply(0, rows, work);
        over_blocks(rows, [&](idx_t, idx_t first, idx_t last) {
            std::vector<T> local;
            apply(first, last, local);
        });
    }

    // Factor W = VP + QC with [V, Q] orthonormal, V the first b basis vectors and the k columns
    // of W of norm one or zero. Q replaces W and has the returned number of columns r, the
    // directions of W above rounding level.
    idx_t orthonormalize(idx_t b, T *Q, idx_t k, std::vector<T> &P, std::vector<T> &C) {
        std::vector<T> c, S, inverse, next;
        P.assign(b * k, T(0));
        C.assign(k * k, T(0));
        for (idx_t j = 0; j < k; ++j) C[j * k + j] = T(1);
        idx_t r = k;
        for (int pass = 0; pass < 5 && r; ++pass) {
            if (b) {
                c.resize(b * r);
                project(V, b, Q, r, c.data());
                const auto update = [&](idx_t, idx_t first, idx_t last) {
                    for (idx_t i = first; i < last; i += 2048)
                        la.gemm('N', 'N', std::min<idx_t>(2048, last - i), r, b, T(-1), V + i, n,
                                c.data(), b, T(1), Q + i, n);
                };
                if (split) over_blocks(n, update);
                else update(0, 0, n);
                la.gemm('N', 'N', b, k, r, T(1), c.data(), b, C.data(), r, T(1), P.data(), b);
            }
            idx_t rank = r;
            double smallest = 0;
            if (r <= n - b) smallest = cholesky_qr(Q, r, S, inverse);
            if (smallest > 0) {
                rotate(Q, n, n, r, inverse.data(), r);
            } else {
                const idx_t q = std::min(n, r);
                la.qr(Q, n, r, q, S);
                std::vector<T> copy = S;
                la.svd(copy, q, r, U, sigma, Vh);
                rank = 0;
                while (rank < std::min(q, n - b) && sigma[rank] > deflation.rounding) ++rank;
                if (rank < r) {
                    rotate(Q, n, n, q, U.data(), rank);
                    S.resize(rank * r);
                    for (idx_t j = 0; j < r; ++j)
                        for (idx_t i = 0; i < rank; ++i) S[j * rank + i] = Vh[j * q + i] * sigma[i];
                }
                smallest = rank ? sigma[rank - 1] : 1;
            }
            next.assign(rank * k, T(0));
            la.gemm('N', 'N', rank, k, r, T(1), S.data(), rank, C.data(), r, T(0), next.data(),
                    rank);
            C.swap(next);
            r = rank;
            if (smallest >= .2) break; // little was cancelled: no second pass
        }
        return r;
    }

    // C = X^H Y for blocks of k and r columns, by pieces of X that fit in cache.
    void project(const T *X, idx_t k, const T *Y, idx_t r, T *C) const {
        std::fill_n(C, k * r, T(0));
        const auto add = [&](idx_t first, idx_t last, T *sum) {
            for (idx_t i = first; i < last; i += 512)
                la.gemm('C', 'N', k, r, std::min<idx_t>(512, last - i), T(1), X + i, n, Y + i, n,
                        T(1), sum, k);
        };
        if (!split) return add(0, n, C);
        // One sum per fixed block, added in block order, so the order of this sum does not depend
        // on the thread count.
        const idx_t size = k * r;
        std::vector<T> parts(((n + block_rows - 1) / block_rows) * size, T(0));
        over_blocks(n, [&](idx_t b, idx_t first, idx_t last) { add(first, last, &parts[b * size]); });
        for (idx_t b = 0; b * size < idx_t(parts.size()); ++b)
            for (idx_t i = 0; i < size; ++i) C[i] += parts[b * size + i];
    }

    // Cholesky factor of Q^H Q and its inverse. Return a lower bound for the smallest singular
    // value of Q, or 0 when Q is too ill conditioned for this factorization.
    double cholesky_qr(const T *Q, idx_t k, std::vector<T> &C, std::vector<T> &inverse) {
        C.resize(k * k);
        project(Q, k, Q, k, C.data());
        for (T v : C)
            if (!finite(v)) throw std::invalid_argument("block contains NaN or Inf");
        if (!la.cholesky(C.data(), k)) return 0;
        for (idx_t j = 0; j < k; ++j) std::fill(&C[j * k] + j + 1, &C[j * k] + k, T(0));
        inverse = C;
        if (!la.invert(inverse.data(), k)) return 0;
        std::vector<double> rows(k);
        double columns = 0;
        for (idx_t j = 0; j < k; ++j) {
            double sum = 0;
            for (idx_t i = 0; i <= j; ++i) {
                const double a = absval(inverse[j * k + i]);
                sum += a, rows[i] += a;
            }
            columns = std::max(columns, sum);
        }
        const double largest = *std::max_element(rows.begin(), rows.end());
        const double smallest = 1 / std::sqrt(columns * largest);
        return smallest > 10 * std::sqrt(double(std::numeric_limits<R>::epsilon())) ? smallest : 0;
    }

    // Singular values and left vectors of the rows x p matrix X diag(beta / limit).
    void weighted_svd(const T *X, idx_t ld, idx_t rows, idx_t p, const std::vector<double> &beta,
                      const std::vector<double> &limit) {
        const double eps = std::numeric_limits<R>::epsilon();
        std::vector<T> S(rows * p);
        for (idx_t j = 0; j < p; ++j) {
            const R weight = R(std::min(beta[j] / limit[j], 1 / (eps * eps)));
            for (idx_t i = 0; i < rows; ++i) S[j * rows + i] = X[j * ld + i] * weight;
        }
        la.svd(S, rows, p, U, sigma, Vh);
    }

    idx_t count_above(double limit) const {
        idx_t count = 0;
        while (count < idx_t(sigma.size()) && sigma[count] > limit) ++count;
        return std::max<idx_t>(1, count);
    }

    // Extend one Krylov space from the p residual columns r of length beta. Return the number
    // of steps, at most limit; narrow blocks run longer.
    template <class Report>
    idx_t cycle(const T *r, idx_t p, const std::vector<double> &beta,
                const std::vector<double> &threshold, const std::vector<double> &floor, idx_t limit,
                Report report) {
        const idx_t ldg = size + width, ldt = ldg;
        std::vector<double> dropped(p), estimate(p);
        std::vector<T> first;
        for (idx_t j = 0; j < p; ++j)
            for (idx_t i = 0; i < n; ++i) V[j * n + i] = r[j * n + i] / R(beta[j]);
        idx_t c = orthonormalize(0, V, p, h, first);

        // Leave out directions at rounding level or below the starting fraction.
        std::vector<double> start(p);
        for (idx_t j = 0; j < p; ++j) start[j] = std::max(floor[j], deflation.start * threshold[j]);
        weighted_svd(first.data(), c, c, p, beta, start);
        const idx_t kept = count_above(1);
        G.assign(ldg * p, T(0));
        if (kept < c) {
            std::vector<T> g(c * p);
            la.gemm('C', 'N', c, p, c, T(1), U.data(), c, first.data(), c, T(0), g.data(), c);
            rotate(V, n, n, c, U.data(), kept);
            for (idx_t j = 0; j < p; ++j) {
                dropped[j] = length(&g[j * c + kept], c - kept);
                std::copy_n(&g[j * c], kept, &G[j * ldg]);
            }
            c = kept;
        } else {
            for (idx_t j = 0; j < p; ++j) std::copy_n(&first[j * c], c, &G[j * ldg]);
        }

        // V holds s used and c candidate directions. theta H = [R; 0] for the block Hessenberg
        // matrix H of A Z = V H, and theta applied to the right-hand side gives G.
        for (idx_t j = 0; j < c; ++j) {
            std::fill_n(theta + j * ldt, c, T(0));
            theta[j * ldt + j] = T(1);
        }
        idx_t s = 0;
        double largest = 0;
        for (idx_t step = 1;; ++step) {
            const idx_t b = s + c;
            idx_t k = c;
            if (deflation.step > 0) {
                weighted_svd(G.data() + s, ldg, c, p, beta, threshold);
                k = std::min(c, count_above(deflation.step));
                if (k < c) select(s, c, k);
            }
            k = std::min(k, size - s);

            gather(V + s * n, k, in.data());
            M(in.data(), out.data(), k);
            check(out.data(), n * k, "preconditioner returned NaN or Inf");
            scatter(out.data(), k, Z + s * n);
            A(out.data(), in.data(), k);
            check(in.data(), n * k, "operator returned NaN or Inf");
            T *Q = V + b * n;
            scatter(in.data(), k, Q);
            for (idx_t j = 0; j < k; ++j) {
                double norm = length(Q + j * n, n);
                int exponent = 0;
                if (!std::isnormal(R(norm)) || !std::isnormal(1 / R(norm))) {
                    exponent = normalize_exponent(Q + j * n, n);
                    norm = length(Q + j * n, n);
                }
                scales[s + j] = norm > 0 ? std::ldexp(norm, exponent) : 1;
                if (norm > 0)
                    over_rows(n, 1, [&](idx_t a, idx_t e) {
                        for (idx_t i = a; i < e; ++i) Q[j * n + i] /= R(norm);
                    });
            }
            const idx_t added = orthonormalize(b, Q, k, h, tail);

            // Update the QR factorization of H.
            const idx_t m = c + added;
            std::vector<T> top(b * k), F(m * m), block(m * std::max(b + added, p));
            la.gemm('N', 'N', b, k, b, T(1), theta, ldt, h.data(), b, T(0), top.data(), b);
            for (idx_t j = 0; j < k; ++j) {
                std::copy_n(top.data() + j * b, s, H + (s + j) * size);
                std::copy_n(top.data() + j * b + s, c, F.data() + j * m);
                std::copy_n(tail.data() + j * added, added, F.data() + j * m + c);
            }
            la.qr(F.data(), m, k, m, corner);
            double smallest = std::numeric_limits<double>::infinity();
            for (idx_t j = 0; j < k; ++j) {
                std::copy_n(corner.data() + j * k, j + 1, H + (s + j) * size + s);
                const double pivot = absval(corner[j * k + j]);
                smallest = std::min(smallest, pivot), largest = std::max(largest, pivot);
            }
            for (idx_t j = 0; j < b; ++j) std::fill_n(theta + j * ldt + b, added, T(0));
            for (idx_t j = b; j < b + added; ++j) {
                std::fill_n(theta + j * ldt, b + added, T(0));
                theta[j * ldt + j] = T(1);
            }
            reflect(F, m, theta + s, ldt, b + added, block);
            reflect(F, m, G.data() + s, ldg, p, block);
            s += k;
            c = m - k;

            // Stop too when only the directions left out of the cycle remain.
            bool done = true;
            for (idx_t j = 0; j < p; ++j) {
                const double rest = length(G.data() + j * ldg + s, c);
                estimate[j] = std::hypot(rest, dropped[j]) * beta[j];
                done = done && (estimate[j] <= threshold[j] || rest <= .1 * dropped[j]);
            }
            const bool singular = smallest <= deflation.rounding * largest;
            if (done || singular || !c || step == limit || s == size) {
                directions = s;
                rests.resize(p), targets.resize(p);
                for (idx_t j = 0; j < p; ++j) {
                    rests[j] = estimate[j] / beta[j];
                    targets[j] = threshold[j] / beta[j];
                }
                return step;
            }
            report(estimate);
        }
    }

    // Rotate the candidates so that the first k carry the k leading left singular vectors U of
    // the residual.
    void select(idx_t s, idx_t c, idx_t k) {
        const idx_t ldt = size + width;
        std::vector<T> F(c * c);
        la.gemm('C', 'N', c, k, c, T(1), theta + s * ldt + s, ldt, U.data(), c, T(0), F.data(), c);
        la.qr(F.data(), c, k, c, corner);
        rotate(V + s * n, n, n, c, F.data(), c);
        rotate(theta + s * ldt, s + c, ldt, c, F.data(), c);
    }

    // X = F^H X for the first m rows of X.
    void reflect(const std::vector<T> &F, idx_t m, T *X, idx_t ld, idx_t cols,
                 std::vector<T> &block) {
        la.gemm('C', 'N', m, cols, m, T(1), F.data(), m, X, ld, T(0), block.data(), m);
        for (idx_t j = 0; j < cols; ++j) std::copy_n(block.data() + j * m, m, X + j * ld);
    }

    // Shorten the columns of Y, the solution of S Y = G, that would spoil later residuals.
    //
    // If A is singular, a residual that it cannot reduce fills the space with directions that A
    // maps to almost nothing, and the minimizers can be huge combinations of them. They would
    // stay in the solutions, and with them rounding errors above the tolerance. For such a
    // column, weigh these errors against the residual over the truncated solutions that reach
    // a quarter of the digits that can be gained.
    template <class Accept>
    void truncate(idx_t s, idx_t p, std::vector<T> &Y, Accept accepts) {
        // With room for the errors of several cycles.
        const double eps = 8. * std::numeric_limits<R>::epsilon();
        const double infinity = std::numeric_limits<double>::infinity();
        const idx_t ldg = size + width;
        std::vector<double> relative(s), g(s), left(s + 1), error(s + 1);
        for (idx_t i = 0; i < s; ++i) { // the norms of A z / ||z||, over the largest of them
            const T *column = H + i * size;
            const double before = length(Z + i * n, n);
            if (std::any_of(column, column + i + 1, [](T h) { return h != T(0); }))
                relative[i] = scales[i] / (before > 0 ? before : 1);
        }
        const double largest = *std::max_element(relative.begin(), relative.end());
        for (double &r : relative) r = r > 0 ? r / largest : 1;
        std::vector<T> S, c(s);
        const auto value = [&](idx_t i) {
            return std::max(double(sigma[i]), std::numeric_limits<double>::min());
        };
        for (idx_t l = 0; l < p; ++l) {
            double sum = 0;
            for (idx_t i = 0; i < s; ++i) {
                const double y = absval(Y[l * s + i]) / relative[i];
                sum += y * y;
            }
            const double limit = targets[l];
            if (!(limit > 0) || eps * std::sqrt(sum) <= limit) continue;
            if (S.empty()) {
                S.assign(s * s, T(0));
                for (idx_t j = 0; j < s; ++j)
                    for (idx_t i = 0; i <= j; ++i) S[j * s + i] = H[j * size + i] * R(relative[j]);
                la.svd(S, s, s, U, sigma, Vh);
            }
            la.gemm('C', 'N', s, 1, s, T(1), U.data(), s, &G[l * ldg], ldg, T(0), c.data(), s);
            left[s] = rests[l] * rests[l];
            for (idx_t i = s - 1; i >= 0; --i) {
                g[i] = absval(c[i]);
                left[i] = left[i + 1] + g[i] * g[i];
            }
            double least = infinity, lowest = infinity;
            sum = 0;
            for (idx_t r = 0; r <= s; ++r) {
                if (r) sum += (g[r - 1] / value(r - 1)) * (g[r - 1] / value(r - 1));
                error[r] = eps * value(0) * std::sqrt(sum);
                left[r] = std::max(std::sqrt(left[r]), error[r]);
                least = std::min(least, left[r]);
            }
            least = std::max(least, limit);
            idx_t rank = s;
            for (idx_t r = 0; r <= s; ++r) {
                const double cost = left[r] / least + error[r] / limit;
                if (left[r] <= std::pow(least, .25) && cost < lowest) lowest = cost, rank = r;
            }
            // Prefer the smaller solution if it can reach the tolerance. Otherwise
            // check a predicted full solution before discarding a large correction.
            if (rests[l] <= limit && limit < left[rank]) {
                work.assign(Y.begin() + l * s, Y.begin() + (l + 1) * s);
                combine(work.data(), 1, in.data());
                if (accepts(l, in.data())) continue;
            }
            for (idx_t i = 0; i < s; ++i) {
                W y = 0;
                for (idx_t r = 0; r < rank; ++r)
                    y += mul(conjv(W(Vh[i * s + r])), W(c[r]) / value(r));
                Y[l * s + i] = T(y * relative[i]);
            }
        }
    }

    // X = Z Y with Y the least-squares solution of the last cycle.
    template <class Accept>
    void correct(T *X, idx_t p, Accept accepts) {
        const idx_t ldg = size + width, s = directions;
        const double eps = s * double(std::numeric_limits<R>::epsilon());
        std::vector<T> S(s * s), Y(s * p);
        for (idx_t j = 0; j < s; ++j) std::copy_n(H + j * size, j + 1, &S[j * s]);
        for (idx_t j = 0; j < p; ++j) std::copy_n(&G[j * ldg], s, &Y[j * s]);
        double smallest = std::numeric_limits<double>::infinity(), largest = 0;
        for (idx_t j = 0; j < s; ++j) {
            const double pivot = absval(S[j * s + j]);
            smallest = std::min(smallest, pivot), largest = std::max(largest, pivot);
        }
        if (smallest > eps * largest) {
            for (idx_t l = 0; l < p; ++l) coefficients(S.data(), s, &Y[l * s], s, false);
        } else {
            // Truncated solution when a pivot is at rounding level.
            la.svd(S, s, s, U, sigma, Vh);
            std::vector<T> c(s * p);
            la.gemm('C', 'N', s, p, s, T(1), U.data(), s, Y.data(), s, T(0), c.data(), s);
            for (idx_t l = 0; l < p; ++l)
                for (idx_t i = 0; i < s; ++i)
                    c[l * s + i] = sigma[i] > eps * sigma[0] ? c[l * s + i] / sigma[i] : T(0);
            la.gemm('C', 'N', s, p, s, T(1), Vh.data(), s, c.data(), s, T(0), Y.data(), s);
        }
        // Normalizing A z can hide a near-null direction. Also check for a
        // coefficient whose roundoff alone could erase the entire unit residual.
        const double precision = std::numeric_limits<R>::epsilon();
        const double largest_scale = *std::max_element(scales.begin(), scales.begin() + s);
        bool risky = smallest <= std::pow(precision, .75) * largest;
        for (idx_t l = 0; l < p && !risky; ++l) {
            risky = rests[l] > .5;
            for (idx_t i = 0; i < s && !risky; ++i)
                risky = absval(Y[l * s + i]) * precision > scales[i] / largest_scale;
        }
        if (risky) truncate(s, p, Y, accepts);
        combine(Y.data(), p, X);
    }

    void combine(T *Y, idx_t p, T *X) {
        const idx_t s = directions;
        for (idx_t l = 0; l < p; ++l)
            for (idx_t i = 0; i < s; ++i) Y[l * s + i] = T(W(Y[l * s + i]) / scales[i]);
        la.gemm('N', 'N', n, p, s, T(1), Z, n, Y, s, T(0), X, n);
    }
};

} // namespace schurilu::krylov
