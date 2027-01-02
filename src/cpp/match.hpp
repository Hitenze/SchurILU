// Row order for a large diagonal, by shortest augmenting paths:
//   I. Duff, J. Koster, "On algorithms for permuting large entries to the
//   diagonal of a sparse matrix", SIAM J. Matrix Anal. Appl. 22(4), 2001.
#pragma once

#include "common.hpp"
#include <cmath>
#include <functional>
#include <limits>

namespace schurilu {

/// Maximize the product of the diagonal of a matrix with the magnitudes mag. Row result[j] goes to
/// position j. exp(u[i]) |a_ij| exp(v[j]) is 1 on this diagonal and at most 1 elsewhere. The result
/// is empty if every order leaves a zero on the diagonal.
template <class I>
std::vector<idx_t> match_rows(idx_t n, const I *ptr, const I *col, const double *mag,
                              std::vector<double> &u, std::vector<double> &v) {
    const double inf = std::numeric_limits<double>::infinity();
    // Costs log(max_i |a_ij|) - log|a_ij| >= 0, and duals u, v with cost - u - v >= 0, 0 if matched.
    std::vector<double> cost(ptr[n]), top(n, -inf);
    u.assign(n, inf), v.assign(n, 0.0);
    for (idx_t k = 0; k < idx_t(ptr[n]); ++k) {
        cost[k] = mag[k] > 0 ? std::log(mag[k]) : -inf;
        top[col[k]] = std::max(top[col[k]], cost[k]);
    }
    std::vector<idx_t> row_of(n, -1), col_of(n, -1);
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]); ++k) {
            cost[k] = cost[k] == -inf ? inf : top[col[k]] - cost[k];
            u[i] = std::min(u[i], cost[k]);
        }
        if (u[i] == inf) return {};
    }
    auto tight_free = [&](idx_t i, idx_t from) {
        for (idx_t k = from; k < idx_t(ptr[i + 1]); ++k)
            if (cost[k] == u[i] && row_of[col[k]] < 0) return k;
        return idx_t(ptr[i + 1]);
    };
    auto assign = [&](idx_t i, idx_t j) { row_of[j] = i, col_of[i] = j; };
    for (idx_t i = 0; i < n; ++i) {
        idx_t k = tight_free(i, ptr[i]);
        if (k < idx_t(ptr[i + 1])) assign(i, col[k]);
    }
    // Paths with one exchange. Columns stay matched, so each row is searched once.
    std::vector<idx_t> next(ptr, ptr + n);
    for (idx_t i = 0; i < n; ++i) {
        if (col_of[i] >= 0) continue;
        for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]) && col_of[i] < 0; ++k) {
            if (cost[k] != u[i]) continue;
            idx_t j = col[k], other = row_of[j];
            idx_t free = next[other] = tight_free(other, next[other]);
            if (free == idx_t(ptr[other + 1])) continue;
            assign(other, col[free]);
            assign(i, j);
        }
    }
    using Entry = std::pair<double, idx_t>;
    std::vector<Entry> heap;
    std::vector<double> dist(n, inf);
    std::vector<idx_t> from(n), near, touched, done;
    std::vector<char> closed(n, 0);
    for (idx_t root = 0; root < n; ++root) {
        if (col_of[root] >= 0) continue;
        double base = 0, best = inf;
        idx_t end = -1, i = root;
        heap.clear(), near.clear(), touched.clear(), done.clear();
        while (true) {
            for (idx_t k = ptr[i]; k < idx_t(ptr[i + 1]); ++k) {
                idx_t j = col[k];
                if (closed[j]) continue;
                double d = base + std::max(0.0, cost[k] - u[i] - v[j]);
                if (!(d < best && d < dist[j])) continue;
                from[j] = i;
                if (row_of[j] < 0) {
                    best = d, end = j;
                } else {
                    if (dist[j] == inf) touched.push_back(j);
                    dist[j] = d;
                    if (d == base) {  // depth first among ties, without the heap
                        near.push_back(j);
                        continue;
                    }
                    heap.emplace_back(d, j);
                    std::push_heap(heap.begin(), heap.end(), std::greater<Entry>());
                }
            }
            if (best <= base) break;
            while (near.empty() && !heap.empty() && heap.front().first < best) {
                idx_t j = heap.front().second;
                if (!closed[j]) near.push_back(j);
                std::pop_heap(heap.begin(), heap.end(), std::greater<Entry>());
                heap.pop_back();
            }
            if (near.empty()) break;
            idx_t j = near.back();
            near.pop_back();
            base = dist[j], closed[j] = 1, i = row_of[j];
            done.push_back(j);
        }
        if (end < 0) return {};
        u[root] += best;
        for (idx_t j : done) {
            u[row_of[j]] += best - dist[j];
            v[j] -= best - dist[j];
            closed[j] = 0;
        }
        for (idx_t j : touched) dist[j] = inf;
        for (idx_t j = end; j >= 0;) {
            idx_t previous = col_of[from[j]];
            assign(from[j], j);
            j = previous;
        }
    }
    for (idx_t j = 0; j < n; ++j) v[j] -= top[j];
    return row_of;
}

} // namespace schurilu
