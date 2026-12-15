// ddPQ ordering. Same steps as reordering/ddpq.py (PQ.m of Saad's ARMS code).
#pragma once

#include <algorithm>
#include <numeric>
#include <tuple>
#include <vector>

#include "common.hpp"

namespace schurilu {

// mag holds |a_ij| of a CSR matrix with sorted rows and no stored zeros.
// Returns old-to-new row and column positions and the size of the B block.
inline std::tuple<std::vector<idx_t>, std::vector<idx_t>, idx_t>
ddpq(idx_t n, const idx_t *Ap, const idx_t *Aj, const double *mag, double tol, bool scan_c = false) {
    std::vector<double> weight(n, 0.0);
    std::vector<idx_t> jbest(n, -1);
    double wmax = 0.0;
    for (idx_t i = 0; i < n; ++i) {
        if (Ap[i] == Ap[i + 1]) continue;
        double tmax = 0.0, rsum = 0.0;
        idx_t jmax = -1;
        for (idx_t k = Ap[i]; k < Ap[i + 1]; ++k) {
            rsum += mag[k];
            if (mag[k] > tmax) {
                tmax = mag[k];
                jmax = Aj[k];
            }
        }
        const double t = tmax / rsum;
        weight[i] = t;
        jbest[i] = jmax;
        if (t > wmax) wmax = t;
    }
    std::vector<idx_t> cand;
    std::vector<double> score;
    for (idx_t i = 0; i < n; ++i) {
        if (jbest[i] >= 0 && weight[i] >= wmax * tol) {
            cand.push_back(i);
            score.push_back(weight[i] / double(Ap[i + 1] - Ap[i]));
        }
    }
    std::vector<idx_t> order(cand.size());
    std::iota(order.begin(), order.end(), idx_t(0));
    // np.argsort(-score, kind="stable")
    std::stable_sort(order.begin(), order.end(),
                     [&](idx_t a, idx_t b) { return -score[a] < -score[b]; });

    std::vector<idx_t> P(n, -1), Q(n, -1);
    idx_t nB = 0;
    for (idx_t c : order) {
        const idx_t ii = cand[c], jj = jbest[ii];
        if (Q[jj] != -1) continue;
        const idx_t s = Ap[ii], e = Ap[ii + 1];
        double rn = 0.0;
        idx_t pivot_pos = s;
        for (idx_t k = s; k < e; ++k) {
            if (mag[k] > rn) {
                rn = mag[k];
                pivot_pos = k;
            }
        }
        const auto position = [&](idx_t pos) {
            if (!scan_c) return pos;
            return pos == s ? pivot_pos : (pos == pivot_pos ? s : pos);
        };
        idx_t rnz = e - s - 1;
        for (idx_t pos = s; pos < e; ++pos) {
            const idx_t k = position(pos);
            const idx_t col = Aj[k];
            if (Q[col] >= 0) {
                rn -= mag[k];
                --rnz;
            } else if (Q[col] == -2) {
                --rnz;
            }
        }
        if (rn < 0.0) continue;
        P[ii] = nB;
        Q[jj] = nB;
        ++nB;
        for (idx_t pos = s; pos < e; ++pos) {
            const idx_t k = position(pos);
            const idx_t col = Aj[k];
            if (Q[col] == -1) {
                if (double(rnz) * mag[k] > rn)
                    Q[col] = -2;
                else
                    rn -= mag[k];
                --rnz;
            }
        }
    }
    idx_t m = nB;
    for (idx_t i = 0; i < n; ++i)
        if (P[i] < 0) P[i] = m++;
    m = nB;
    for (idx_t j = 0; j < n; ++j)
        if (Q[j] < 0) Q[j] = m++;
    return {std::move(P), std::move(Q), nB};
}

} // namespace schurilu
