// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "ddpq.hpp"
#include "ilutp.hpp"
#include "operators.hpp"
#include <array>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>

namespace schurilu::arms {

struct Options {
    std::array<double, 7> drop;
    std::array<idx_t, 7> fill;
    idx_t levels, block_size;
    double tol, permtol;
    bool scale, order_last, pivot, scan_c;
    Executor exec{};
};


// Keeps the smallest code reported from rows checked in parallel, so an
// error names the same row whatever the thread count.
struct FirstFailure {
    std::atomic<idx_t> code{std::numeric_limits<idx_t>::max()};
    void note(idx_t value) {
        idx_t current = code.load(std::memory_order_relaxed);
        while (value < current && !code.compare_exchange_weak(current, value)) {}
    }
    bool failed() const { return code.load() != std::numeric_limits<idx_t>::max(); }
};

template <class T> using Scaled = std::conditional_t<is_complex<T>::value, std::complex<double>, double>;

struct Ordering {
    std::vector<double> d1, d2;
    std::vector<idx_t> p, q;
};

template <class T> struct Level {
    Ordering order;
    PivotedLU<T> factors;
    CsrBuilder<Scaled<T>> E, F;

    Level(Ordering &&order, idx_t n, idx_t k)
        : order(std::move(order)), factors(k, true), E(n - k), F(k) {}
};

template <class T> struct Hierarchy {
    std::vector<Level<T>> levels;
    Ordering last;
    PivotedLU<T> factors{0};
};

template <class T>
auto prepare(Csr<T> A, const Options &opt, bool last) {
    using W = Scaled<T>;
    idx_t n = A.rows;
    std::vector<W> values(A.val, A.val + A.ptr[n]);
    Ordering order;
    if (opt.scale) {
        order.d1.resize(n);
        order.d2.resize(n);
        opt.exec.rows(n, 128, [&](idx_t i) {
            double sum = 0;
            for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) sum += absval(A.val[j]);
            double scale = 1;
            if (std::isinf(sum)) {
                scale = std::numeric_limits<real_t<T>>::min();
                sum = 0;
                for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j)
                    sum += absval(A.val[j] * real_t<T>(scale));
            }
            order.d1[i] = sum ? std::min(scale / sum, std::numeric_limits<double>::max()) : 1;
            for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) values[j] *= order.d1[i];
        });
        for (idx_t j = 0; j < A.ptr[n]; ++j) order.d2[A.col[j]] += absval(values[j]);
        for (auto &d : order.d2) d = d ? std::min(1 / d, std::numeric_limits<double>::max()) : 1;
        opt.exec.rows(A.ptr[n], 2048, [&](idx_t j) { values[j] *= order.d2[A.col[j]]; });
    }
    idx_t k = 0;
    if (!last || opt.order_last) {
        std::vector<double> mag(values.size());
        enum { empty_row, nonfinite, zero_row };
        FirstFailure failure;
        opt.exec.rows(n, 128, [&](idx_t i) {
            if (A.ptr[i] == A.ptr[i + 1]) return failure.note(3 * i + empty_row);
            bool nonzero = false;
            for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) {
                if (!finite(values[j])) return failure.note(3 * i + nonfinite);
                mag[j] = absval(values[j]);
                nonzero |= mag[j] > 0;
            }
            if (!opt.scale && nonzero) {
                const double bound = std::numeric_limits<double>::max() / (2. * n);
                for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) {
                    if (mag[j] <= bound) continue;
                    for (idx_t m = A.ptr[i]; m < A.ptr[i + 1]; ++m)
                        mag[m] = absval(values[m] * std::numeric_limits<double>::min());
                    break;
                }
            }
            if (!nonzero) failure.note(3 * i + zero_row);
        });
        if (failure.failed()) {
            switch (failure.code.load() % 3) {
            case empty_row: throw std::invalid_argument("ddpq_ordering: matrix has an empty row");
            case nonfinite: throw std::invalid_argument("array must not contain infs or NaNs");
            default: throw std::invalid_argument("ddpq_ordering: matrix has a zero row");
            }
        }
        std::tie(order.p, order.q, k) = ddpq(n, A.ptr, A.col, mag.data(),
                                               last ? 0. : opt.tol, opt.scan_c);
    }
    return std::make_tuple(std::move(order), k, std::move(values));
}

template <class T>
CsrBuilder<Scaled<T>> ordered(Csr<T> A, const std::vector<Scaled<T>> &values,
                              const Ordering &o, Executor exec) {
    using W = Scaled<T>;
    CsrBuilder<W> P(A.rows, A.ptr[A.rows]);
    std::vector<idx_t> rows(A.rows);
    for (idx_t i = 0; i < A.rows; ++i) rows[o.p.empty() ? i : o.p[i]] = i;
    for (idx_t i = 0; i < A.rows; ++i)
        P.ptr[i + 1] = P.ptr[i] + A.ptr[rows[i] + 1] - A.ptr[rows[i]];
    P.idx.resize(P.ptr.back());
    P.val.resize(P.ptr.back());
    exec.ranges(A.rows, 128, [&](idx_t first, idx_t last) {
        std::vector<std::pair<idx_t, W>> row;
        for (idx_t i = first; i < last; ++i) {
            row.clear();
            for (idx_t j = A.ptr[rows[i]]; j < A.ptr[rows[i] + 1]; ++j) {
                idx_t c = A.col[j];
                row.emplace_back(o.q.empty() ? c : o.q[c], values[j]);
            }
            std::sort(row.begin(), row.end(), [](const auto &a, const auto &b) {
                return a.first < b.first;
            });
            idx_t j = P.ptr[i];
            for (const auto &e : row) {
                P.idx[j] = e.first;
                P.val[j++] = e.second;
            }
        }
    });
    return P;
}

template <class T> struct BlockRows {
    CsrBuilder<T> &matrix;
    std::vector<std::vector<RowEntry<T>>> rows;

    BlockRows(CsrBuilder<T> &matrix, bool parallel)
        : matrix(matrix), rows(parallel ? matrix.ptr.size() - 1 : 0) {}

    // Returns the sum of the magnitudes.
    real_t<T> store(idx_t i, std::vector<RowEntry<T>> &row, idx_t cap) {
        keep_largest(row, cap);
        return put(i, row);
    }

    real_t<T> put(idx_t i, std::vector<RowEntry<T>> &row) {
        real_t<T> sum = 0;
        for (const auto &e : row) sum += e.magnitude;
        if (rows.empty()) {
            for (const auto &e : row) matrix.push(e.col, e.value);
            matrix.ptr[i + 1] = idx_t(matrix.idx.size());
        } else {
            rows[i] = row;
        }
        row.clear();
        return sum;
    }

    bool empty(idx_t i) const {
        return rows.empty() ? matrix.ptr[i] == matrix.ptr[i + 1] : rows[i].empty();
    }

    template <class F> void visit(idx_t i, const F &apply) const {
        if (rows.empty()) {
            for (idx_t j = matrix.ptr[i]; j < matrix.ptr[i + 1]; ++j)
                apply(matrix.idx[j], matrix.val[j]);
        } else {
            for (const auto &e : rows[i]) apply(e.col, e.value);
        }
    }

    void pack(Executor exec) {
        if (rows.empty()) return;
        for (size_t i = 0; i < rows.size(); ++i)
            matrix.ptr[i + 1] = matrix.ptr[i] + rows[i].size();
        matrix.idx.resize(matrix.ptr.back());
        matrix.val.resize(matrix.ptr.back());
        exec.rows(rows.size(), 256, [&](idx_t i) {
            idx_t j = matrix.ptr[i];
            for (const auto &e : rows[i]) {
                matrix.idx[j] = e.col;
                matrix.val[j++] = e.value;
            }
        });
    }
};

// A sum of products in twice the working precision.
template <class T> struct ExactSum {
    T high = T(0), low = T(0);

    void subtract(T a, T b) {
        if constexpr (is_complex<T>::value) {
            real_t<T> h[2] = {high.real(), high.imag()}, l[2] = {low.real(), low.imag()};
            subtract(h[0], l[0], a.real(), b.real());
            subtract(h[0], l[0], -a.imag(), b.imag());
            subtract(h[1], l[1], a.real(), b.imag());
            subtract(h[1], l[1], a.imag(), b.real());
            high = T(h[0], h[1]);
            low = T(l[0], l[1]);
        } else {
            subtract(high, low, a, b);
        }
    }

    template <class R> static void subtract(R &high, R &low, R a, R b) {
        const R p = a * b, s = high - p, t = s - high;
        low += (high - (s - t)) - (p + t) - std::fma(a, b, -p);
        high = s;
    }
};

template <class T>
CsrBuilder<T> reduce(const CsrBuilder<Scaled<T>> &A, Level<T> &level, const Options &opt) {
    using R = real_t<T>;
    using Entry = RowEntry<T>;
    auto &f = level.factors;
    const auto &drop = opt.drop;
    const auto &fill = opt.fill;
    const idx_t k = f.D.size(), n = idx_t(A.ptr.size()) - 1;
    CsrBuilder<T> coupling(k), schur(n - k);
    const bool parallel = n >= 256 && opt.exec.threads() > 1;
    BlockRows<T> L(f.L, parallel), U(f.U, parallel), W(coupling, parallel), S(schur, parallel);
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) {
            const idx_t c = A.idx[j];
            if (i < k && c >= k) level.F.push(c - k, A.val[j]);
            if (i >= k && c < k) level.E.push(c, A.val[j]);
        }
        if (i < k) level.F.ptr[i + 1] = idx_t(level.F.idx.size());
        else level.E.ptr[i - k + 1] = idx_t(level.E.idx.size());
    }

    struct Work {
        std::vector<T> values;
        std::vector<idx_t> mark, above, interface_cols;
        std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>> pending;
        std::vector<Entry> entries, multipliers;
        std::vector<ExactSum<T>> exact;
        std::vector<R> errors;
        explicit Work(idx_t n) : values(n), mark(n, -1) {}
    };

    const R eps = std::numeric_limits<R>::epsilon();
    std::vector<R> coupling_noise(k);  // eps times the sums of the rows of W
    FirstFailure zero_b_row;
    std::vector<unsigned char> replaced(n, 0);
    // Scaled rows have size about one; other rows need the mean of |a_ij|.
    auto row_size = [&](idx_t i) {
        if (opt.scale) return R(1);
        const std::vector<T> a(A.val.begin() + A.ptr[i], A.val.begin() + A.ptr[i + 1]);
        return row_mean_abs(a.data(), idx_t(a.size()));
    };
    // Whether rounding errors explain each entry of a row of S. If no operation was rounded, a small
    // entry is exact and stays. An elimination or scaled rows can have rounded the terms before.
    auto cancelled = [&](idx_t i, Work &work) {
        const auto &w = work.values;
        auto &exact = work.exact;
        auto &errors = work.errors;
        exact.resize(n);
        errors.resize(n);
        bool rounded = opt.scale;
        for (idx_t c : work.interface_cols) {
            exact[c] = {};
            errors[c] = 0;
        }
        for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) {
            const idx_t c = A.idx[j];
            if (c < k) continue;
            exact[c].high = T(A.val[j]);
            errors[c] += absval(T(A.val[j]) * (eps / 2));
        }
        for (const auto &e : work.multipliers) {
            ExactSum<T> left{w[e.col], T(0)};
            left.subtract(e.value, f.pivots[e.col]);
            if (!L.empty(e.col) || !U.empty(e.col) || left.high != T(0) || left.low != T(0))
                rounded = true;
            W.visit(e.col, [&](idx_t column, T value) {
                exact[k + column].subtract(e.value, value);
                errors[k + column] += absval(mul(e.value, value) * (eps / 2));
            });
        }
        bool explained = true;
        for (idx_t c : work.interface_cols) {
            const T left = (exact[c].high - w[c]) + exact[c].low;
            if (left != T(0)) rounded = true;
            if (!(absval(w[c]) <= 2 * (errors[c] + absval(left)))) explained = false;
        }
        return rounded && explained;
    };
    auto eliminate = [&](idx_t i, Work &work) {
        auto &w = work.values;
        auto &stamp = work.mark;
        auto &upper = work.above;
        auto &border = work.interface_cols;
        auto &lower = work.pending;
        auto &row = work.entries;
        const bool interior = i < k;
        upper.clear();
        border.clear();
        auto touch = [&](idx_t c) {
            if (stamp[c] == i) return;
            stamp[c] = i;
            w[c] = 0;
            if (c >= k) border.push_back(c);
            else if (c < i) lower.push(c);
            else if (c > i) upper.push_back(c);
        };
        auto subtract = [&](const BlockRows<T> &matrix, idx_t r, T a, idx_t offset) {
            matrix.visit(r, [&](idx_t column, T value) {
                idx_t c = offset + column;
                touch(c);
                w[c] -= mul(a, value);
            });
        };
        if (interior) touch(i);
        bool has_b = false;
        for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j) {
            idx_t c = A.idx[j];
            touch(c);
            w[c] = T(A.val[j]);
            if (c < k && w[c] != T(0)) has_b = true;
        }
        if (interior && !has_b) zero_b_row.note(i);

        while (!lower.empty()) {
            idx_t j = lower.top();
            lower.pop();
            T a = scalar_mul(w[j], f.D[j]);
            R mag = absval(a);
            if (!(mag > R(drop[interior ? 0 : 3]))) continue;
            subtract(U, j, a, 0);
            if (interior) subtract(W, j, a, k);
            row.push_back({j, a, mag});
        }
        if (interior) {
            L.store(i, row, fill[0]);
            T pivot = w[i];
            R size = absval(pivot);
            for (idx_t c : upper) {
                R mag = absval(w[c]);
                if (mag > R(drop[1]) * size) row.push_back({c, w[c], mag});
            }
            U.store(i, row, fill[1] - 1);
            if (vanishing(pivot)) {
                pivot = replacement_pivot(pivot, R(1e-4 + drop[1]) * row_size(i));
                replaced[i] = 1;
            }
            f.pivots[i] = pivot;
            f.D[i] = reciprocal(pivot);
            for (idx_t c : border) {
                R mag = absval(w[c]);
                if (mag > R(drop[2]) * size) row.push_back({c - k, w[c], mag});
            }
            coupling_noise[i] = W.store(i, row, fill[2]) * eps;
            return;
        }

        keep_largest(row, fill[3]);
        R noise = 0;  // eps times the sum of the magnitudes of all terms
        for (const auto &e : row) {
            subtract(W, e.col, e.value, k);
            noise += e.magnitude * coupling_noise[e.col];
        }
        work.multipliers.swap(row);
        row.clear();
        std::sort(border.begin(), border.end());
        R sum = 0, peak = 0, weight = 1;
        auto measure = [&]() {
            sum = peak = 0;
            for (idx_t c : border) {
                const R mag = absval(w[c] * weight);
                sum += mag;
                peak = std::max(peak, mag);
            }
        };
        measure();
        if (std::isinf(sum)) {
            weight = std::numeric_limits<R>::min();
            measure();
        }
        if (sum != 0) {
            for (idx_t j = A.ptr[i]; j < A.ptr[i + 1]; ++j)
                if (A.idx[j] >= k) noise += absval(T(A.val[j]) * eps);
            if (weight == 1 && sum <= 2 * R(1 + work.multipliers.size()) * noise && cancelled(i, work))
                sum = 0;
        }
        if (sum != 0) {
            R threshold = R(drop[4] * (double(peak) / sum) * peak / border.size());
            for (idx_t c : border) {
                R mag = absval(w[c] * weight);
                if (mag > threshold) row.push_back({c - k, w[c], mag});
            }
        }
        keep_largest(row, fill[4]);
        if (row.empty()) {
            const R size = row_size(i);
            row.push_back({i - k, T(size), size});
            replaced[i] = 1;
        }
        S.put(i - k, row);
    };
    if (parallel) {
        auto schedule = factor_levels(n, k, A.ptr.data(), A.idx.data(), true);
        factor_by_level(opt.exec, schedule, 16, [n] { return Work(n); }, eliminate);
        L.pack(opt.exec);
        U.pack(opt.exec);
        S.pack(opt.exec);
    } else {
        Work work(n);
        for (idx_t i = 0; i < n; ++i) eliminate(i, work);
    }
    if (zero_b_row.failed())
        throw std::invalid_argument("arms: zero row " + std::to_string(zero_b_row.code.load()) +
                                    " in a B block");
    for (idx_t i = 0; i < n; ++i)
        if (replaced[i]) f.note_zero(i);
    return schur;
}

template <class T> Hierarchy<T> setup(Csr<T> A, const Options &opt) {
    Hierarchy<T> result;
    CsrBuilder<T> S(0);
    for (idx_t l = 0; l < opt.levels && A.rows > opt.block_size; ++l) {
        auto [order, k, values] = prepare(A, opt, false);
        if (k == 0 || k == A.rows) break;
        auto P = ordered(A, values, order, opt.exec);
        auto &level = result.levels.emplace_back(std::move(order), A.rows, k);
        S = reduce(P, level, opt);
        A = {A.rows - k, S.ptr.data(), S.idx.data(), S.val.data()};
    }
    auto [last, k, values] = prepare(A, opt, true);
    auto P = ordered(A, values, last, opt.exec);
    const idx_t n = A.rows;
    std::vector<double> means(n);
    std::vector<T> a(P.val.size());
    FirstFailure zero_row;
    opt.exec.rows(n, 128, [&](idx_t i) {
        double sum = 0;
        for (idx_t j = P.ptr[i]; j < P.ptr[i + 1]; ++j) {
            a[j] = T(P.val[j]);
            sum = opt.scale ? sum + absval(P.val[j]) : real_t<T>(sum + absval(a[j]));
        }
        if (!sum) return zero_row.note(i);
        means[i] = sum / double(P.ptr[i + 1] - P.ptr[i]);
    });
    if (zero_row.failed())
        throw std::invalid_argument("arms: zero row " + std::to_string(zero_row.code.load()) +
                                    " in the last Schur complement");
    result.last = std::move(last);
    result.factors = ilutp(n, P.ptr.data(), P.idx.data(), a.data(), opt.drop[5], opt.drop[6],
                           opt.fill[5], opt.fill[6] - 1, opt.pivot ? opt.permtol : 0, n,
                           means.data());
    return result;
}

} // namespace schurilu::arms
