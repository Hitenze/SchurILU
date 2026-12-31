// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "common.hpp"
#include <numeric>
#include <queue>

namespace schurilu {

template <class T> struct PivotedLU {
    CsrBuilder<T> L, U;
    std::vector<T> D, pivots;
    std::vector<idx_t> perm;
    idx_t swaps = 0, zeros = 0, first_zero = -1;

    explicit PivotedLU(idx_t n, bool save_pivots = false)
        : L(n), U(n), D(n), pivots(save_pivots ? n : 0), perm(n) {
        std::iota(perm.begin(), perm.end(), 0);
    }

    void note_zero(idx_t i) {
        if (zeros++ == 0) first_zero = i;
    }
};

template <class T> struct RowEntry {
    idx_t col;
    T value;
    real_t<T> magnitude;

    static bool by_col(const RowEntry &x, const RowEntry &y) { return x.col < y.col; }
    static bool by_size(const RowEntry &x, const RowEntry &y) {
        if (std::isnan(x.magnitude) != std::isnan(y.magnitude)) return std::isnan(y.magnitude);
        if (x.magnitude > y.magnitude) return true;
        if (x.magnitude < y.magnitude) return false;
        return x.col < y.col;
    }
};

template <class T>
void keep_largest(std::vector<RowEntry<T>> &row, idx_t limit) {
    if (idx_t(row.size()) > limit) {
        std::nth_element(row.begin(), row.begin() + limit, row.end(), RowEntry<T>::by_size);
        row.resize(limit);
    }
    std::sort(row.begin(), row.end(), RowEntry<T>::by_col);
}

template <class T, class I>
PivotedLU<T> ilutp(idx_t n, const I *p, const I *a, const T *v,
                   double tol_l, double tol_u, idx_t max_l, idx_t max_u,
                   double permtol, idx_t band, const double *arms_means = nullptr) {
    using R = real_t<T>;
    using Entry = RowEntry<T>;
    PivotedLU<T> f(n, arms_means != nullptr);
    auto &L = f.L;
    auto &U = f.U;
    auto pos = f.perm;
    std::vector<T> w(n);
    std::vector<idx_t> stamp(n, -1), upper;
    std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>> lower;
    std::vector<Entry> row;
    TypicalSize<T> typical(v, idx_t(p[n]));
    for (idx_t i = 0; i < n; ++i) {
        auto touch = [&](idx_t j) {
            if (stamp[j] == i) return;
            stamp[j] = i;
            w[j] = 0;
            if (j < i) lower.push(j);
            if (j > i) upper.push_back(j);
        };
        upper.clear();
        touch(i);
        double mean = 0;
        for (idx_t k = p[i]; k < p[i + 1]; ++k) {
            idx_t j = pos[a[k]];
            touch(j);
            w[j] = v[k];
            if (!arms_means) mean += absval(v[k]);
        }
        double divisor = 1;
        if (arms_means) mean = arms_means[i];
        if ((!arms_means || std::isinf(mean)) && p[i + 1] > p[i]) {
            if (std::isinf(mean)) {
                divisor = std::numeric_limits<R>::min();
                mean = 0;
                for (idx_t k = p[i]; k < p[i + 1]; ++k) mean += absval(v[k] * R(divisor));
            }
            mean /= double(p[i + 1] - p[i]);
        }

        row.clear();
        while (!lower.empty()) {
            idx_t j = lower.top();
            lower.pop();
            T mult = scalar_mul(w[j], f.D[j]);
            R mag = absval(mult);
            if (mag <= R(tol_l)) continue;
            for (idx_t k = U.ptr[j]; k < U.ptr[j + 1]; ++k) {
                idx_t c = pos[U.idx[k]];
                touch(c);
                w[c] -= mul(mult, U.val[k]);
            }
            row.push_back({j, mult, mag});
        }
        if (idx_t(row.size()) > max_l) keep_largest(row, max_l);
        for (const auto &e : row) L.push(e.col, e.value);
        L.ptr[i + 1] = idx_t(L.idx.size());

        row.clear();
        const R weight = divisor == 1 ? drop_weight<T>(R(mean), p[i + 1] - p[i])
                                      : (is_complex<T>::value ? R(.5) : R(1));
        const double threshold = arms_means && !permtol ? R(tol_u) * absval(w[i] * weight)
                                                        : tol_u * (mean * weight) / divisor;
        for (idx_t j : upper) {
            R mag = absval(w[j] * weight);
            if (mag > threshold || (weight < 1 && threshold == 0 && mag == 0 && w[j] != T(0)))
                row.push_back({j, w[j], mag});
        }
        idx_t keep = std::min(max_u, idx_t(row.size()));
        std::partial_sort(row.begin(), row.begin() + keep, row.end(), Entry::by_size);
        row.resize(keep);
        T d = w[i];
        if (permtol > 0 && band > 0) {
            for (auto &e : row) {
                if (e.col - i >= band) continue;
                R big = e.magnitude, small = absval(d * weight);
                if (std::isinf(big)) {
                    big = absval(e.value * R(.5));
                    small = absval(d * R(.5));
                }
                if (big > small && big * R(permtol) > small) {
                    std::swap(e.value, d);
                    std::swap(f.perm[i], f.perm[e.col]);
                    pos[f.perm[i]] = i;
                    pos[f.perm[e.col]] = e.col;
                    ++f.swaps;
                }
                break;
            }
        }
        if (vanishing(d)) {
            const R size = mean > 0 ? R((1e-4 + tol_u) * mean / divisor)
                                    : typical.times(zero_row_pivot);
            d = replacement_pivot(d, size);
            f.note_zero(i);
        }
        if (arms_means) f.pivots[i] = d;
        f.D[i] = reciprocal(d);
        for (const auto &e : row) U.push(f.perm[e.col], e.value);
        U.ptr[i + 1] = idx_t(U.idx.size());
    }
    for (idx_t i = 0; i < n; ++i) {
        row.clear();
        for (idx_t k = U.ptr[i]; k < U.ptr[i + 1]; ++k)
            row.push_back({pos[U.idx[k]], U.val[k], R(0)});
        std::sort(row.begin(), row.end(), Entry::by_col);
        idx_t k = U.ptr[i];
        for (const auto &e : row) {
            U.idx[k] = e.col;
            U.val[k++] = e.value;
        }
    }
    return f;
}

} // namespace schurilu
