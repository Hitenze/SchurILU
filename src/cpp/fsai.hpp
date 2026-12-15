#pragma once

#include "common.hpp"
#include <stdexcept>
#include <string>

namespace schurilu {

// For each prescribed pattern P, solve g C = e_last^T with A[P,P] = C C^H.
template <class T>
CsrBuilder<T> fsai0(idx_t n, const idx_t *p, const idx_t *col, const T *a) {
    using R = real_t<T>;
    CsrBuilder<T> G(n, (p[n] + n) / 2);
    std::vector<idx_t> local(n, -1);
    std::vector<T> C, g;
    for (idx_t i = 0; i < n; ++i) {
        const idx_t *P = col + p[i];
        idx_t m = 0;
        for (idx_t k = p[i]; k < p[i + 1] && col[k] <= i; ++k) {
            if (k > p[i] && col[k] <= col[k - 1])
                throw std::invalid_argument("fsai0 requires canonical CSR rows");
            local[col[k]] = m++;
        }
        if (m == 0 || P[m - 1] != i) throw std::invalid_argument("fsai0 missing diagonal");
        C.assign(m * m, T(0));
        for (idx_t j = 0; j < m; ++j) {
            T *row = C.data() + j * m;
            for (idx_t k = p[P[j]]; k < p[P[j] + 1] && col[k] <= P[j]; ++k) {
                idx_t r = local[col[k]];
                if (r >= 0) row[r] = a[k];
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
        g.resize(m);
        for (idx_t j = m - 1; j >= 0; --j) {
            T v = j == m - 1 ? R(1) : R(0);
            for (idx_t k = j + 1; k < m; ++k) v -= mul(g[k], C[k * m + j]);
            g[j] = v / std::real(C[j * m + j]);
            if (!finite(g[j])) throw std::domain_error("fsai0 obtained a non-finite factor");
        }
        for (idx_t j = 0; j < m; ++j) {
            if (g[j] != T(0)) G.push(P[j], g[j]);
            local[P[j]] = -1;
        }
        G.ptr[i + 1] = idx_t(G.idx.size());
    }
    return G;
}

} // namespace schurilu
