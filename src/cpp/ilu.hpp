#pragma once

#include <functional>
#include <queue>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "common.hpp"

namespace schurilu {

using PivotQueue = std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>>;

template <class T> struct UpperRow {
    const idx_t *idx;
    const T *val;
    const idx_t *level;
    idx_t size;
};

// Per-row data kept by the fixed-pattern factorizations: the sum of the stored U row
// (modified variant) and the smallest level in each U row (ILU(k)). Row i writes its own
// entry once; later rows read it only after row i is done.
template <class T> struct RowSummary {
    std::vector<T> row_sum;
    std::vector<idx_t> min_level;

    void size_for(idx_t nB, bool modified, bool levels) {
        row_sum.assign(modified ? nB : 0, T(0));
        min_level.assign(levels ? nB : 0, 0);
    }
};

template <class T> struct SerialRows : RowSummary<T> {
    Factor<T> &f;
    std::vector<T> &D;
    std::vector<idx_t> levels;

    explicit SerialRows(Factor<T> &f) : f(f), D(f.D) {}

    UpperRow<T> upper_row(idx_t i) const {
        auto first = f.U.ptr[i], count = f.U.ptr[i + 1] - first;
        if (!count) return {};
        return {f.U.idx.data() + first, f.U.val.data() + first,
                levels.empty() ? nullptr : levels.data() + first, count};
    }

    void reserve(idx_t, idx_t, idx_t) {}
    void lower(idx_t, idx_t j, T a) { f.L.push(j, a); }
    void upper(idx_t, idx_t j, T a, idx_t level = -1) {
        f.U.push(j, a);
        if (level >= 0) levels.push_back(level);
    }
    void schur(idx_t, idx_t j, T a) { f.S.push(j, a); }
    void pivot(idx_t i, bool replaced) { f.note_pivot(replaced, i); }
    void finish(idx_t i, idx_t nB) {
        f.L.ptr[i + 1] = idx_t(f.L.idx.size());
        f.U.ptr[i + 1] = idx_t(f.U.idx.size());
        if (i >= nB) f.S.ptr[i - nB + 1] = idx_t(f.S.idx.size());
    }
};

template <bool WithLevels, class T> struct FixedWork {
    std::vector<T> row;
    std::vector<idx_t> level, lower, upper;
    std::vector<std::pair<idx_t, T>> kept_entries;
    PivotQueue pending;
    TypicalSize<T> typical;

    FixedWork(idx_t n, TypicalSize<T> typical) : row(n), level(n, -1), typical(typical) {}

    // Retry an overflowing MILU sum with room for every dropped product.
    template <class Output> T scaled_diagonal(idx_t i, const Output &out) {
        using R = real_t<T>;
        R largest = 0;
        for (idx_t j : lower) {
            level[j] = 0;  // restore the pattern for the second pass
            row[j] = scalar_mul(row[j], out.D[j]);
            largest = std::max({largest, std::abs(std::real(row[j])), std::abs(std::imag(row[j]))});
        }
        // At most n * lower.size() products, with up to two terms per component.
        int bits, exponent;
        std::frexp(double(row.size()) * lower.size(), &bits);
        std::frexp(largest, &exponent);
        const R a = std::ldexp(R(1), -bits - 1), b = std::ldexp(R(1), -std::max(0, exponent));
        T dropped = 0;
        for (idx_t j : lower) {
            auto U = out.upper_row(j);
            const T multiplier = row[j] * b;
            for (idx_t k = 0; k < U.size; ++k)
                if (level[U.idx[k]] < 0) dropped -= scalar_mul(U.val[k] * a, multiplier);
        }
        for (idx_t j : lower) level[j] = -1;
        // Include the diagonal before undoing the scaling.
        return (row[i] * a * b + dropped) / b / a;
    }

    template <class I, class Output>
    void factor(idx_t i, idx_t nB, const I *ptr, const I *col, const T *val,
                idx_t fillB, idx_t fillEF, idx_t fillS, bool modified, Output &out) {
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
                if constexpr (WithLevels) pending.push(j);
                else lower.push_back(j);
            } else if (j != i) {
                upper.push_back(j);
            }
        }

        if constexpr (WithLevels) {
            const idx_t left = i < nB ? fillB : fillEF;
            const idx_t right = i < nB ? fillEF : fillS;
            while (!pending.empty()) {
                const idx_t j = pending.top();
                pending.pop();
                lower.push_back(j);
                // Every entry of U row j has level >= min_level[j], so none can add fill.
                if (level[j] + out.min_level[j] + 1 > std::max(left, right)) continue;
                auto U = out.upper_row(j);
                for (idx_t k = 0; k < U.size; ++k) {
                    const idx_t c = U.idx[k], next = level[j] + U.level[k] + 1;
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

        out.reserve(i, lower.size(), upper.size() + (i >= nB));
        T dropped = 0;
        for (auto it = lower.begin(); it != lower.end(); ++it) {
            const idx_t j = *it;
            auto U = out.upper_row(j);
            const T multiplier = scalar_mul(row[j], out.D[j]);
            out.lower(i, j, multiplier);
            level[j] = -1;

            if (U.size > 8 * (lower.end() - it + idx_t(upper.size()))) {
                // Long pivot row: look up the columns of row i instead of scanning row j.
                // The modified variant gets the dropped sum as the row sum minus the kept
                // entries, added in ascending column order (as the Python backend does).
                kept_entries.clear();
                auto update = [&](idx_t c) {
                    auto p = std::lower_bound(U.idx, U.idx + U.size, c);
                    if (p != U.idx + U.size && *p == c) {
                        const T u = U.val[p - U.idx];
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
                    dropped -= scalar_mul(out.row_sum[j] - kept, multiplier);
                }
            } else {
                for (idx_t k = 0; k < U.size; ++k) {
                    const idx_t c = U.idx[k];
                    if (level[c] >= 0) row[c] += scalar_mul(-U.val[k], multiplier);
                    else if (modified) dropped -= scalar_mul(U.val[k], multiplier);
                }
            }
        }
        if (modified) row[i] = finite(dropped) ? row[i] + dropped : scaled_diagonal(i, out);
        if (i < nB) {
            bool replaced;
            out.D[i] = inverse_pivot(row[i], val + start, end - start, 0., replaced,
                                     typical, modified && !WithLevels);
            out.pivot(i, replaced);
            T sum = 0;
            idx_t smallest = std::numeric_limits<idx_t>::max() / 4;
            for (idx_t c : upper) {
                out.upper(i, c, row[c], WithLevels ? level[c] : -1);
                if (modified) sum += row[c];
                if constexpr (WithLevels) smallest = std::min(smallest, level[c]);
            }
            if (modified) out.row_sum[i] = sum;
            if constexpr (WithLevels) out.min_level[i] = smallest;
        } else {
            if constexpr (WithLevels) std::sort(upper.begin(), upper.end());
            upper.insert(std::lower_bound(upper.begin(), upper.end(), i), i);
            for (idx_t c : upper) out.schur(i, c - nB, row[c]);
        }
        out.finish(i, nB);
        level[i] = -1;
        for (idx_t c : upper) level[c] = -1;
    }
};

template <bool WithLevels, class T, class I>
Factor<T> fixed_pattern(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
                        idx_t fillB, idx_t fillEF, idx_t fillS, bool modified,
                        const idx_t *order = nullptr) {
    Factor<T> f(n, nB, nB + ptr[n] / 2);
    f.order = order;
    SerialRows<T> out(f);
    out.size_for(nB, modified, WithLevels);
    if constexpr (WithLevels) out.levels.reserve(f.U.idx.capacity());
    FixedWork<WithLevels, T> work(n, {val, idx_t(ptr[n])});
    for (idx_t i = 0; i < n; ++i)
        work.factor(i, nB, ptr, col, val, fillB, fillEF, fillS, modified, out);
    return f;
}

template <class T, class I>
Factor<T> ilu0(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val, bool modified,
               const idx_t *order = nullptr) {
    return fixed_pattern<false>(n, nB, ptr, col, val, 0, 0, 0, modified, order);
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

// One heap entry per nonempty word, with bits for the pending pivots in that word.
class PivotSet {
    using Mask = unsigned long;
    static constexpr idx_t width = std::numeric_limits<Mask>::digits;
    std::vector<Mask> bits;
    PivotQueue active;

public:
    explicit PivotSet(idx_t n) : bits((n + width - 1) / width) {}

    bool empty() const { return active.empty(); }

    void push(idx_t j) {
        const idx_t group = j / width;
        if (!bits[group]) active.push(group);
        bits[group] |= Mask(1) << (j % width);
    }

    idx_t pop_min() {
        const idx_t group = active.top();
        Mask &word = bits[group];
#ifdef _MSC_VER
        unsigned long bit;
        _BitScanForward(&bit, word);
#else
        const int bit = __builtin_ctzl(word);
#endif
        word &= word - 1;
        if (!word) active.pop();
        return group * width + bit;
    }
};

template <class T> struct ThresholdWork {
    using R = real_t<T>;
    std::vector<T> row;
    std::vector<R> lower_magnitude;
    std::vector<idx_t> mark, lower, upper, interior, coupling;
    std::vector<KeepEntry<T>> kept_l, kept_u, kept_f;
    PivotSet pending;
    TypicalSize<T> typical;

    ThresholdWork(idx_t n, idx_t nB, bool track_magnitude, TypicalSize<T> typical)
        : row(n), lower_magnitude(track_magnitude ? nB : 0), mark(n, -1), pending(nB),
          typical(typical) {}

    template <class I, class Output>
    void factor(idx_t i, idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
                double tolB, double tolEF, double tolS, idx_t fillB, idx_t fillEF,
                idx_t fillS, bool modified, bool drop_fill, bool drop_row, bool l2,
                std::vector<T> &upper_sum, Output &out) {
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
            const idx_t j = pending.pop_min();
            if (!lower_magnitude.empty()) lower_magnitude[j] = absval(row[j] * weight);
            const T multiplier = scalar_mul(row[j], out.D[j]);
            row[j] = multiplier;
            auto U = out.upper_row(j);
            for (idx_t k = 0; k < U.size; ++k) {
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
        // A multiplier has no unit, so it is compared with the tolerance itself.
        const R lower_tol = lower_magnitude.empty() ? R(i < nB ? tolB : tolEF) * weight : left;
        keep_entries(lower.data(), idx_t(lower.size()), row, drop_row ? lower_tol : R(0),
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
        out.reserve(i, kept_l.size(), kept_u.size() + (i >= nB));
        for (const auto &e : kept_l) out.lower(i, e.col, row[e.col]);
        if (i < nB) {
            bool replaced;
            out.D[i] = inverse_pivot(row[i], val + start, end - start, tolB, replaced, typical);
            out.pivot(i, replaced);
            for (const auto &e : kept_u) out.upper(i, e.col, row[e.col]);
            if (modified) {
                T sum = 0;
                for (const auto &e : kept_u) sum += row[e.col];
                upper_sum[i] = reciprocal(out.D[i]) + sum;
            }
        } else {
            auto next = kept_u.begin();
            for (; next != kept_u.end() && next->col < i; ++next)
                out.schur(i, next->col - nB, row[next->col]);
            out.schur(i, i - nB, row[i]);
            for (; next != kept_u.end(); ++next) out.schur(i, next->col - nB, row[next->col]);
        }
        out.finish(i, nB);
    }
};

template <class T, class I>
Factor<T> ilut(idx_t n, idx_t nB, const I *ptr, const I *col, const T *val,
               double tolB, double tolEF, double tolS, idx_t fillB,
               idx_t fillEF, idx_t fillS, bool modified, bool drop_fill = true,
               bool drop_row = true, bool l2 = false, bool coefficient = true) {
    const idx_t nnz = ptr[n];
    const idx_t estimate = nB * fillB + (n - nB) * fillEF;
    Factor<T> f(n, nB, std::clamp(estimate, nnz, 4 * nnz + n));
    SerialRows<T> out(f);
    ThresholdWork<T> work(n, nB, drop_row && coefficient, {val, nnz});
    std::vector<T> upper_sum(modified ? nB : 0);
    for (idx_t i = 0; i < n; ++i)
        work.factor(i, n, nB, ptr, col, val, tolB, tolEF, tolS, fillB, fillEF, fillS,
                    modified, drop_fill, drop_row, l2, upper_sum, out);
    return f;
}

template <class T, class I>
inline void lower_row(idx_t i, idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La, T *x) {
    T yi = x[i];
    for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
        const idx_t j = Lj[k];
        if (restrict_cols && j >= m) continue;
        yi = yi - scalar_mul(La[k], x[j]);
    }
    x[i] = yi;
}

template <class T, class I>
void lower_solve(idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La, T *x) {
    for (idx_t i = 0; i < m; ++i)
        lower_row(i, m, restrict_cols, Lp, Lj, La, x);
}

template <class T, class I>
inline void upper_row(idx_t i, idx_t m, bool restrict_cols, const I *Up, const I *Uj, const T *Ua,
                 const T *D, T *x) {
    T xi = x[i];
    for (idx_t k = Up[i]; k < idx_t(Up[i + 1]); ++k) {
        const idx_t j = Uj[k];
        if (restrict_cols && j >= m) continue;
        xi = xi - scalar_mul(Ua[k], x[j]);
    }
    x[i] = scalar_mul(xi, D[i]);
}

template <class T, class I>
void upper_solve(idx_t m, bool restrict_cols, const I *Up, const I *Uj, const T *Ua,
                 const T *D, T *x) {
    for (idx_t i = m - 1; i >= 0; --i)
        upper_row(i, m, restrict_cols, Up, Uj, Ua, D, x);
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
