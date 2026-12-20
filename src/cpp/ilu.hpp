#pragma once

#include <functional>
#include <queue>

#include "common.hpp"

namespace schurilu {

using PivotQueue = std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>>;

template <bool Levels, class T, class I>
Factor<T> fixed_pattern(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
                        idx_t fillB, idx_t fillEF, idx_t fillS, bool modified) {
    Factor<T> f(n, nB, nB + ptr[n] / 2);
    auto &U = f.U;
    std::vector<T> row(n);
    std::vector<idx_t> level(n, -1), upper_level, lower, upper;
    // Row sums of U (for the modified variant) and the smallest level in each U row
    // (for skipping rows that cannot add fill within the level limit).
    std::vector<T> row_sum(modified ? nB : 0);
    std::vector<idx_t> min_level(Levels ? nB : 0);
    std::vector<std::pair<idx_t, T>> kept_entries;
    PivotQueue pending;
    if constexpr (Levels) upper_level.reserve(U.idx.capacity());

    for (idx_t i = 0; i < n; ++i) {
        const idx_t start = ptr[i], end = ptr[i + 1], split = std::min(i, nB);
        lower.clear();
        upper.clear();
        row[i] = T(0);
        level[i] = 0;
        for (idx_t k = start; k < end; ++k) {
            const idx_t j = col[k];
            row[j] = val[k];
            level[j] = 0;
            if (j < split) {
                if constexpr (Levels) pending.push(j);
                else lower.push_back(j);
            } else if (j != i) {
                upper.push_back(j);
            }
        }

        if constexpr (Levels) {
            const idx_t left = i < nB ? fillB : fillEF;
            const idx_t right = i < nB ? fillEF : fillS;
            while (!pending.empty()) {
                const idx_t j = pending.top();
                pending.pop();
                lower.push_back(j);
                if (level[j] + min_level[j] + 1 > std::max(left, right)) continue;
                for (idx_t k = U.ptr[j]; k < U.ptr[j + 1]; ++k) {
                    const idx_t c = U.idx[k], next = level[j] + upper_level[k] + 1;
                    if (next > (c < nB ? left : right)) continue;
                    if (level[c] < 0) {
                        level[c] = next;
                        row[c] = T(0);
                        if (c < split) pending.push(c);
                        else upper.push_back(c);
                    } else {
                        level[c] = std::min(level[c], next);
                    }
                }
            }
            if (i < nB) std::sort(upper.begin(), upper.end());
        }

        T dropped = 0;
        for (auto it = lower.begin(); it != lower.end(); ++it) {
            const idx_t j = *it, begin = U.ptr[j], stop = U.ptr[j + 1];
            const T multiplier = scalar_mul(row[j], f.D[j]);
            f.L.push(j, multiplier);
            level[j] = -1;

            if (stop - begin > 8 * (lower.end() - it + idx_t(upper.size()))) {
                // Long pivot row: look up the columns of row i instead of scanning row j.
                // The modified variant gets the dropped sum as the row sum minus the kept
                // entries, added in ascending column order (as the Python backend does).
                kept_entries.clear();
                auto update = [&](idx_t c) {
                    auto p = std::lower_bound(U.idx.begin() + begin, U.idx.begin() + stop, c);
                    if (p != U.idx.begin() + stop && *p == c) {
                        const T u = U.val[p - U.idx.begin()];
                        row[c] += scalar_mul(-u, multiplier);
                        if (modified) kept_entries.emplace_back(c, u);
                    }
                };
                for (auto p = it + 1; p != lower.end(); ++p) update(*p);
                update(i);
                for (idx_t c : upper) update(c);
                if (modified) {
                    if (i >= nB)
                        std::sort(kept_entries.begin(), kept_entries.end(),
                                  [](const auto &a, const auto &b) { return a.first < b.first; });
                    T kept = 0;
                    for (const auto &entry : kept_entries) kept += entry.second;
                    dropped -= scalar_mul(row_sum[j] - kept, multiplier);
                }
            } else {
                for (idx_t k = begin; k < stop; ++k) {
                    const idx_t c = U.idx[k];
                    if (level[c] >= 0) row[c] += scalar_mul(-U.val[k], multiplier);
                    else if (modified) dropped -= scalar_mul(U.val[k], multiplier);
                }
            }
        }
        f.L.ptr[i + 1] = idx_t(f.L.idx.size());
        if (modified) row[i] += dropped;
        if (i < nB) {
            bool replaced;
            f.D[i] = inverse_pivot(row[i], val + start, end - start, 0., replaced,
                                   modified && !Levels);
            f.note_pivot(replaced, i);
            T sum = 0;
            idx_t smallest = std::numeric_limits<idx_t>::max() / 4;
            for (idx_t c : upper) {
                U.push(c, row[c]);
                if (modified) sum += row[c];
                if constexpr (Levels) {
                    upper_level.push_back(level[c]);
                    smallest = std::min(smallest, level[c]);
                }
            }
            if (modified) row_sum[i] = sum;
            if constexpr (Levels) min_level[i] = smallest;
        } else {
            f.S.push(i - nB, row[i]);
            for (idx_t c : upper) f.S.push(c - nB, row[c]);
            f.S.ptr[i - nB + 1] = idx_t(f.S.idx.size());
        }
        U.ptr[i + 1] = idx_t(U.idx.size());
        level[i] = -1;
        for (idx_t c : upper) level[c] = -1;
    }
    return f;
}

template <class T, class I>
Factor<T> ilu0(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val, bool modified) {
    return fixed_pattern<false>(n, nB, ptr, col, val, 0, 0, 0, modified);
}

template <class T, class I>
Factor<T> iluk(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
               idx_t fillB, idx_t fillEF, idx_t fillS, bool modified) {
    return fixed_pattern<true>(n, nB, ptr, col, val, fillB, fillEF, fillS, modified);
}

template <class T> struct KeepEntry {
    real_t<T> mag;
    idx_t pos;
    idx_t col;
};

template <class T>
void keep_entries(const idx_t *cols, idx_t ncols, const std::vector<T> &w,
                  real_t<T> threshold, idx_t limit,
                  std::vector<KeepEntry<T>> &out, bool strict = false,
                  const real_t<T> *coefficients = nullptr, real_t<T> weight = 1) {
    out.clear();
    for (idx_t p = 0; p < ncols; ++p) {
        const idx_t c = cols[p];
        const real_t<T> a = absval(w[c] * weight);
        const real_t<T> test = coefficients ? coefficients[c] : a;
        if (strict ? test > threshold : test >= threshold) out.push_back({a, p, c});
    }
    const idx_t m = slice_len(idx_t(out.size()), limit);
    if (m < idx_t(out.size())) {
        auto by_size = [](const KeepEntry<T> &a, const KeepEntry<T> &b) {
            if (a.mag != b.mag) return a.mag > b.mag;
            return a.pos < b.pos;
        };
        if (m > 0) std::nth_element(out.begin(), out.begin() + (m - 1), out.end(), by_size);
        out.resize(m);
    }
    std::sort(out.begin(), out.end(),
              [](const KeepEntry<T> &a, const KeepEntry<T> &b) { return a.col < b.col; });
}

template <class T, class I>
Factor<T> ilut(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
               double tolB, double tolEF, double tolS, idx_t fillB,
               idx_t fillEF, idx_t fillS, bool modified, bool drop_fill = true,
               bool drop_row = true, bool l2 = false, bool coefficient = false) {
    using R = real_t<T>;
    const idx_t nnz = ptr[n];
    const idx_t estimate = nB * fillB + (n - nB) * fillEF;
    Factor<T> f(n, nB, std::clamp(estimate, nnz, 4 * nnz + n));
    auto &U = f.U;
    std::vector<T> row(n), upper_sum(modified ? nB : 0);
    std::vector<R> lower_magnitude(drop_row && coefficient ? nB : 0);
    std::vector<idx_t> mark(n, -1), lower, upper, interior, coupling;
    std::vector<KeepEntry<T>> kept_l, kept_u, kept_f;
    PivotQueue pending;

    for (idx_t i = 0; i < n; ++i) {
        const idx_t start = ptr[i], end = ptr[i + 1], split = std::min(i, nB);
        auto norm = [&](const T *v) {
            return l2 ? row_norm2(v, end - start) : row_mean_abs(v, end - start);
        };
        R scale = norm(val + start);
        const R weight = drop_weight<T>(scale, end - start);
        R left = R(i < nB ? tolB : tolEF), right = R(i < nB ? tolEF : tolS);
        if (std::isinf(scale)) {
            const R divisor = std::numeric_limits<R>::min();
            std::vector<T> scaled(end - start);
            for (idx_t k = start; k < end; ++k) scaled[k - start] = val[k] * divisor;
            scale = norm(scaled.data()) * weight;
            left = left * scale / divisor;
            right = right * scale / divisor;
        } else {
            scale *= weight;
            left *= scale;
            right *= scale;
        }
        lower.clear();
        upper.clear();
        auto insert = [&](idx_t j, T v) {
            row[j] = v;
            mark[j] = i;
            if (j < split) {
                lower.push_back(j);
                pending.push(j);
            } else if (j != i) {
                upper.push_back(j);
            }
        };
        row[i] = T(0);
        mark[i] = i;
        for (idx_t k = start; k < end; ++k) insert(col[k], val[k]);

        while (!pending.empty()) {
            const idx_t j = pending.top();
            pending.pop();
            if (!lower_magnitude.empty()) lower_magnitude[j] = absval(row[j] * weight);
            const T multiplier = scalar_mul(row[j], f.D[j]);
            row[j] = multiplier;
            for (idx_t k = U.ptr[j]; k < U.ptr[j + 1]; ++k) {
                const idx_t c = U.idx[k];
                const T update = scalar_mul(U.val[k], multiplier);
                if (mark[c] == i) {
                    row[c] -= update;
                } else if (drop_fill && absval(update * weight) < (c < nB ? left : right)) {
                    if (modified) row[i] -= update;
                } else {
                    insert(c, scalar_mul(-U.val[k], multiplier));
                }
            }
        }

        auto select = [&](const auto &cols, R threshold, idx_t limit, auto &kept) {
            keep_entries(cols.data(), idx_t(cols.size()), row, drop_row ? threshold : R(0),
                         limit, kept, false, nullptr, weight);
        };
        keep_entries(lower.data(), idx_t(lower.size()), row, drop_row ? left : R(0),
                     i < nB ? fillB : fillEF, kept_l, false,
                     lower_magnitude.empty() ? nullptr : lower_magnitude.data(), weight);
        if (i >= nB) {
            select(upper, right, fillS, kept_u);
        } else if (nB == n) {
            select(upper, left, fillB, kept_u);
        } else {
            interior.clear();
            coupling.clear();
            for (idx_t j : upper) (j < nB ? interior : coupling).push_back(j);
            select(interior, left, fillB, kept_u);
            select(coupling, right, fillEF, kept_f);
            kept_u.insert(kept_u.end(), kept_f.begin(), kept_f.end());
        }

        if (modified) {
            for (const auto &e : kept_l) mark[e.col] = -1;
            for (const auto &e : kept_u) mark[e.col] = -1;
            T dl = 0, du = 0;
            for (idx_t j : lower)
                if (mark[j] == i) dl += scalar_mul(row[j], upper_sum[j]);
            for (idx_t j : upper)
                if (mark[j] == i) du += row[j];
            row[i] += dl;
            row[i] += du;
        }
        for (const auto &e : kept_l) f.L.push(e.col, row[e.col]);
        f.L.ptr[i + 1] = idx_t(f.L.idx.size());
        if (i < nB) {
            bool replaced;
            f.D[i] = inverse_pivot(row[i], val + start, end - start, tolB, replaced);
            f.note_pivot(replaced, i);
            for (const auto &e : kept_u) U.push(e.col, row[e.col]);
            if (modified) {
                T sum = 0;
                for (const auto &e : kept_u) sum += row[e.col];
                upper_sum[i] = reciprocal(f.D[i]) + sum;
            }
        } else {
            f.S.push(i - nB, row[i]);
            for (const auto &e : kept_u) f.S.push(e.col - nB, row[e.col]);
            f.S.ptr[i - nB + 1] = idx_t(f.S.idx.size());
        }
        U.ptr[i + 1] = idx_t(U.idx.size());
    }
    return f;
}

template <class T, class I>
void lower_solve(idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La, T *x) {
    for (idx_t i = 0; i < m; ++i) {
        T yi = x[i];
        for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
            const idx_t j = Lj[k];
            if (restrict_cols && j >= m) continue;
            yi = yi - scalar_mul(La[k], x[j]);
        }
        x[i] = yi;
    }
}

template <class T, class I>
void upper_solve(idx_t m, bool restrict_cols, const I *Up, const I *Uj, const T *Ua,
                 const T *D, T *x) {
    for (idx_t i = m - 1; i >= 0; --i) {
        T xi = x[i];
        for (idx_t k = Up[i]; k < idx_t(Up[i + 1]); ++k) {
            const idx_t j = Uj[k];
            if (restrict_cols && j >= m) continue;
            xi = xi - scalar_mul(Ua[k], x[j]);
        }
        x[i] = scalar_mul(xi, D[i]);
    }
}

template <class T, class I>
void lu_solve(idx_t n, idx_t m, bool restrict_cols, const I *Lp, const I *Lj,
              const T *La, const I *Up, const I *Uj, const T *Ua, const T *D,
              const T *b, T *x) {
    for (idx_t i = 0; i < n; ++i) x[i] = b[i];
    lower_solve(m, restrict_cols, Lp, Lj, La, x);
    upper_solve(m, restrict_cols, Up, Uj, Ua, D, x);
}

} // namespace schurilu
