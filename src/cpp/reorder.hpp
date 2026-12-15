#pragma once

#include "common.hpp"
#include <stdexcept>

namespace schurilu {

inline std::vector<idx_t> inverse_order(const idx_t *p, idx_t n) {
    std::vector<idx_t> inverse(n, -1);
    for (idx_t i = 0; i < n; ++i) {
        if (p[i] < 0 || p[i] >= n || inverse[p[i]] != -1)
            throw std::invalid_argument("invalid permutation");
        inverse[p[i]] = i;
    }
    return inverse;
}

// Store source positions so a permutation also works for integer and boolean data.
template <class I>
std::vector<CsrBuilder<idx_t>> reorder_blocks(idx_t n, const I *ptr, const I *col,
                                              const idx_t *p, const idx_t *q,
                                              const idx_t *levels, idx_t count) {
    if (count && (count < 2 || levels[0] != 0 || levels[count - 1] != n ||
                  !std::is_sorted(levels, levels + count)))
        throw std::invalid_argument("invalid level pointers");
    if (p != q) inverse_order(p, n);
    auto inverse = inverse_order(q, n);
    std::vector<CsrBuilder<idx_t>> blocks;
    blocks.reserve(1 + 4 * std::max<idx_t>(0, count - 2));
    auto &A = blocks.emplace_back(n, ptr[n]);
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t k = ptr[p[i]]; k < ptr[p[i] + 1]; ++k)
            A.push(inverse[col[k]], k);
        A.ptr[i + 1] = idx_t(A.idx.size());
    }
    for (idx_t l = 0; l + 2 < count; ++l) {
        idx_t start = levels[l], mid = levels[l + 1];
        for (int part = 0; part < 2; ++part) {
            idx_t lo = part ? mid : start, hi = part ? n : mid;
            auto &left = blocks.emplace_back(hi - lo);
            auto &right = blocks.emplace_back(hi - lo);
            for (idx_t i = lo; i < hi; ++i) {
                for (idx_t k = A.ptr[i]; k < A.ptr[i + 1]; ++k) {
                    idx_t j = A.idx[k];
                    if (j < start) continue;
                    if (j < mid) left.push(j - start, A.val[k]);
                    else right.push(j - mid, A.val[k]);
                }
                left.ptr[i + 1 - lo] = idx_t(left.idx.size());
                right.ptr[i + 1 - lo] = idx_t(right.idx.size());
            }
        }
    }
    return blocks;
}

} // namespace schurilu
