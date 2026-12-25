#pragma once

#include "execution.hpp"
#include <stdexcept>
#include <string>

namespace schurilu {

template <class T>
CsrBuilder<T> fsai0(idx_t n, const idx_t *p, const idx_t *col, const T *a,
                    Executor exec = {}) {
    using R = real_t<T>;
    CsrBuilder<T> G(n);
    for (idx_t i = 0; i < n; ++i) {
        idx_t end = p[i];
        while (end < p[i + 1] && col[end] <= i) ++end;
        if (end == p[i] || col[end - 1] != i)
            throw std::invalid_argument("fsai0 missing diagonal");
        G.ptr[i + 1] = G.ptr[i] + end - p[i];
    }
    G.idx.resize(G.ptr[n]);
    G.val.resize(G.ptr[n]);
    exec.ranges(n, 64, [&](idx_t first, idx_t last) {
        std::vector<T> C;
        for (idx_t i = first; i < last; ++i) {
            const idx_t *P = col + p[i];
            const idx_t m = G.ptr[i + 1] - G.ptr[i];
            C.assign(m * m, T(0));
            for (idx_t j = 0; j < m; ++j) {
                T *row = C.data() + j * m;
                idx_t pos = 0;
                for (idx_t k = p[P[j]]; k < p[P[j] + 1] && col[k] <= P[j]; ++k) {
                    while (P[pos] < col[k]) ++pos;
                    if (P[pos] == col[k]) row[pos] = a[k];
                }
                for (idx_t r = 0; r <= j; ++r) {
                    T v = row[r];
                    for (idx_t k = 0; k < r; ++k) v -= mul(row[k], conjv(C[r * m + k]));
                    if (j == r) {
                        if (!(std::real(v) > 0) || !finite(v))
                            throw std::domain_error("fsai0 failed to factor the local block for row " +
                                                    std::to_string(i));
                        row[j] = T(std::sqrt(std::real(v)));
                    } else {
                        row[r] = v / std::real(C[r * m + r]);
                    }
                }
            }
            T *g = G.val.data() + G.ptr[i];
            for (idx_t j = m - 1; j >= 0; --j) {
                T v = j == m - 1 ? R(1) : R(0);
                for (idx_t k = j + 1; k < m; ++k) v -= mul(g[k], C[k * m + j]);
                g[j] = v / std::real(C[j * m + j]);
                if (!finite(g[j])) throw std::domain_error("fsai0 obtained a non-finite factor");
            }
            std::copy_n(P, m, G.idx.data() + G.ptr[i]);
        }
    });
    return G;
}

} // namespace schurilu
