#pragma once

#include "common.hpp"
#include <numeric>
#include <queue>

namespace schurilu {

template <class T> struct PivotedLU {
    CsrBuilder<T> L, U;
    std::vector<T> D;
    std::vector<idx_t> perm;
    idx_t swaps = 0, zeros = 0;

    explicit PivotedLU(idx_t n) : L(n), U(n), D(n), perm(n) {
        std::iota(perm.begin(), perm.end(), 0);
    }
};

template <class T, class I>
PivotedLU<T> ilutp(idx_t n, const I *p, const I *a, const T *v,
                   double tol_l, double tol_u, idx_t max_l, idx_t max_u,
                   double permtol, idx_t band) {
    using R = real_t<T>;
    struct Entry {
        idx_t col;
        T value;
        R magnitude;
    };
    auto by_col = [](const Entry &x, const Entry &y) { return x.col < y.col; };
    auto by_size = [](const Entry &x, const Entry &y) {
        if (std::isnan(x.magnitude) != std::isnan(y.magnitude))
            return std::isnan(y.magnitude);
        if (x.magnitude > y.magnitude) return true;
        if (x.magnitude < y.magnitude) return false;
        return x.col < y.col;
    };

    PivotedLU<T> f(n);
    auto &L = f.L;
    auto &U = f.U;
    auto pos = f.perm;
    std::vector<T> w(n);
    std::vector<idx_t> stamp(n, -1), upper;
    std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>> lower;
    std::vector<Entry> row;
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
            mean += absval(v[k]);
        }
        if (p[i + 1] > p[i]) mean /= double(p[i + 1] - p[i]);

        row.clear();
        while (!lower.empty()) {
            idx_t j = lower.top();
            lower.pop();
            T mult = mul(w[j], f.D[j]);
            R mag = absval(mult);
            if (mag <= R(tol_l)) continue;
            for (idx_t k = U.ptr[j]; k < U.ptr[j + 1]; ++k) {
                idx_t c = pos[U.idx[k]];
                touch(c);
                w[c] -= mul(mult, U.val[k]);
            }
            row.push_back({j, mult, mag});
        }
        if (idx_t(row.size()) > max_l) {
            std::nth_element(row.begin(), row.begin() + max_l, row.end(), by_size);
            row.resize(max_l);
            std::sort(row.begin(), row.end(), by_col);
        }
        for (const auto &e : row) L.push(e.col, e.value);
        L.ptr[i + 1] = idx_t(L.idx.size());

        row.clear();
        for (idx_t j : upper) {
            R mag = absval(w[j]);
            if (mag > tol_u * mean) row.push_back({j, w[j], mag});
        }
        idx_t keep = std::min(max_u, idx_t(row.size()));
        std::partial_sort(row.begin(), row.begin() + keep, row.end(), by_size);
        row.resize(keep);
        T d = w[i];
        if (permtol > 0 && band > 0) {
            for (auto &e : row) {
                if (e.col - i >= band) continue;
                if (e.magnitude > absval(d) && e.magnitude * R(permtol) > absval(d)) {
                    std::swap(e.value, d);
                    std::swap(f.perm[i], f.perm[e.col]);
                    pos[f.perm[i]] = i;
                    pos[f.perm[e.col]] = e.col;
                    ++f.swaps;
                }
                break;
            }
        }
        if (d == T(0)) {
            d = T(R((1e-4 + tol_u) * mean));
            if (d == T(0)) d = T(1);
            ++f.zeros;
        }
        f.D[i] = div(T(1), d);
        // U uses original column numbers until the last pivot is known.
        for (const auto &e : row) U.push(f.perm[e.col], e.value);
        U.ptr[i + 1] = idx_t(U.idx.size());
    }
    for (idx_t i = 0; i < n; ++i) {
        row.clear();
        for (idx_t k = U.ptr[i]; k < U.ptr[i + 1]; ++k)
            row.push_back({pos[U.idx[k]], U.val[k], R(0)});
        std::sort(row.begin(), row.end(), by_col);
        idx_t k = U.ptr[i];
        for (const auto &e : row) {
            U.idx[k] = e.col;
            U.val[k++] = e.value;
        }
    }
    return f;
}

} // namespace schurilu
