// ILU kernels on canonical CSR rows, with optional partial elimination.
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
            // All paths to a pivot go through smaller columns. Its level
            // is final when popped, so each column enters the heap once.
            while (!pending.empty()) {
                const idx_t j = pending.top();
                pending.pop();
                lower.push_back(j);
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
            const T multiplier = mul(row[j], f.D[j]);
            f.L.push(j, multiplier);
            level[j] = -1;

            // For a dense pivot row it is cheaper to look up our few
            // target columns. MILU needs every discarded update.
            if (!modified && stop - begin > 8 * (lower.end() - it + idx_t(upper.size()))) {
                auto update = [&](idx_t c) {
                    auto p = std::lower_bound(U.idx.begin() + begin, U.idx.begin() + stop, c);
                    if (p != U.idx.begin() + stop && *p == c)
                        row[c] += mul(-U.val[p - U.idx.begin()], multiplier);
                };
                for (auto p = it + 1; p != lower.end(); ++p) update(*p);
                update(i);
                for (idx_t c : upper) update(c);
            } else {
                for (idx_t k = begin; k < stop; ++k) {
                    const idx_t c = U.idx[k];
                    if (level[c] >= 0) row[c] += mul(-U.val[k], multiplier);
                    else if (modified) dropped -= mul(U.val[k], multiplier);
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
            for (idx_t c : upper) {
                U.push(c, row[c]);
                if constexpr (Levels) upper_level.push_back(level[c]);
            }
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

// ILUT
template <class T> struct KeepEntry {
    real_t<T> mag;
    idx_t pos;
    idx_t col;
};

// Mirrors _keep_entries: keep |w| >= threshold, the `limit` largest (ties
// broken by first appearance, as Python's stable sort does), in column order.
template <class T>
void keep_entries(const idx_t *cols, idx_t ncols, const std::vector<T> &w,
                  real_t<T> threshold, idx_t limit,
                  std::vector<KeepEntry<T>> &out, bool strict = false) {
    out.clear();
    for (idx_t p = 0; p < ncols; ++p) {
        const idx_t c = cols[p];
        const real_t<T> a = absval(w[c]);
        if (strict ? a > threshold : a >= threshold) out.push_back({a, p, c});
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
Factor<T> ilut(idx_t n, idx_t nB, const I *Ap, const I *Aj, const T *Aa,
               double drolb, double drolef, double drols, idx_t lfilb,
               idx_t lfilef, idx_t lfils, bool modified, bool drop_fill = true,
               bool drop_row = true, bool l2 = false) {
    using R = real_t<T>;
    const idx_t nS = n - nB;
    const idx_t nnz = n > 0 ? idx_t(Ap[n]) : 0;
    idx_t est = nB * std::max<idx_t>(lfilb, 0) + nS * std::max<idx_t>(lfilef, 0);
    est = std::min<idx_t>(std::max<idx_t>(est, nnz), 4 * nnz + n);
    Factor<T> F(n, nB, std::max<idx_t>(est, 1));
    auto &L = F.L;
    auto &U = F.U;
    auto &S = F.S;
    auto &D = F.D;

    std::vector<idx_t> iw(n, -1), iL(n), iU(n), iUb, iUef;
    std::vector<T> w(n, T(0));
    std::vector<T> urs;  // upper row sums for modified ILUT
    if (modified) urs.assign(nB, T(0));
    std::vector<KeepEntry<T>> lkeep, ukeep, ukeep2;
    std::vector<char> kept(n, 0);
    PivotQueue heap;

    // Python's sum() over the dropped entries, in discovery order.
    auto discarded_sum = [&](const idx_t *cols, idx_t ncols,
                             const std::vector<KeepEntry<T>> &k1,
                             const std::vector<KeepEntry<T>> *k2, bool weighted) {
        for (const auto &e : k1) kept[e.col] = 1;
        if (k2)
            for (const auto &e : *k2) kept[e.col] = 1;
        T s = T(0);
        bool first = true;
        for (idx_t p = 0; p < ncols; ++p) {
            const idx_t c = cols[p];
            if (kept[c]) continue;
            const T term = weighted ? mul(w[c], urs[c]) : w[c];
            s = first ? term : s + term;
            first = false;
        }
        for (const auto &e : k1) kept[e.col] = 0;
        if (k2)
            for (const auto &e : *k2) kept[e.col] = 0;
        return s;
    };

    // B part
    for (idx_t i = 0; i < nB; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T dd = T(0);
        idx_t lenl = 0, lenu = 0;
        const R rnorm = l2 ? row_norm2(Aa + rs, re - rs) : row_mean_abs(Aa + rs, re - rs);
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < i) {
                iw[col] = lenl;
                iL[lenl++] = col;
                w[col] = val;
            } else if (col > i) {
                iw[col] = lenu;
                iU[lenu++] = col;
                w[col] = val;
            } else {
                dd = val;
            }
        }
        const R thr_b = R(drolb) * rnorm;
        const R thr_ef = R(drolef) * rnorm;
        for (idx_t j = 0; j < lenl; ++j) heap.push(iL[j]);
        while (!heap.empty()) {
            const idx_t jpiv = heap.top();
            heap.pop();
            const T dpiv = mul(w[jpiv], D[jpiv]);
            w[jpiv] = dpiv;
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t ucol = U.idx[k];
                const T uval = U.val[k];
                if (iw[ucol] >= 0) {
                    w[ucol] = w[ucol] - mul(uval, dpiv);
                } else if (ucol == i) {
                    dd = dd - mul(uval, dpiv);
                } else if (drop_fill && absval(mul(uval, dpiv)) < (ucol >= nB ? thr_ef : thr_b)) {
                    // Fill rejected before elimination contributes its raw
                    // value to the row sum, even in the lower triangle.
                    if (modified) dd = dd - mul(uval, dpiv);
                } else if (ucol < i) {
                    iw[ucol] = lenl;
                    iL[lenl++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                    heap.push(ucol);
                } else {
                    iw[ucol] = lenu;
                    iU[lenu++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                }
            }
        }
        keep_entries(iL.data(), lenl, w, drop_row ? thr_b : R(0), lfilb, lkeep);
        iUb.clear();
        iUef.clear();
        for (idx_t j = 0; j < lenu; ++j) (iU[j] < nB ? iUb : iUef).push_back(iU[j]);
        keep_entries(iUb.data(), idx_t(iUb.size()), w, drop_row ? thr_b : R(0), lfilb, ukeep);
        keep_entries(iUef.data(), idx_t(iUef.size()), w, drop_row ? thr_ef : R(0), lfilef, ukeep2);
        if (modified) {
            dd = dd + discarded_sum(iL.data(), lenl, lkeep, nullptr, true);
            dd = dd + discarded_sum(iU.data(), lenu, ukeep, &ukeep2, false);
        }
        bool replaced;
        D[i] = inverse_pivot(dd, Aa + rs, re - rs, drolb, replaced);
        F.note_pivot(replaced, i);
        if (modified) {
            T s = T(0);
            bool first = true;
            for (const auto &e : ukeep) { s = first ? w[e.col] : s + w[e.col]; first = false; }
            for (const auto &e : ukeep2) { s = first ? w[e.col] : s + w[e.col]; first = false; }
            urs[i] = div(T(1), D[i]) + s;
        }
        for (const auto &e : lkeep) L.push(e.col, w[e.col]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        for (const auto &e : ukeep) U.push(e.col, w[e.col]);
        for (const auto &e : ukeep2) U.push(e.col, w[e.col]);
        U.ptr[i + 1] = idx_t(U.idx.size());
        for (idx_t j = 0; j < lenl; ++j) {
            iw[iL[j]] = -1;
            w[iL[j]] = T(0);
        }
        for (idx_t j = 0; j < lenu; ++j) {
            iw[iU[j]] = -1;
            w[iU[j]] = T(0);
        }
    }

    // Schur part
    for (idx_t i = nB; i < n; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T dd = T(0);
        idx_t lenl = 0, lenu = 0;
        const R rnorm = l2 ? row_norm2(Aa + rs, re - rs) : row_mean_abs(Aa + rs, re - rs);
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < nB) {
                iw[col] = lenl;
                iL[lenl++] = col;
                w[col] = val;
            } else if (col != i) {
                iw[col] = lenu;
                iU[lenu++] = col;
                w[col] = val;
            } else {
                dd = val;
            }
        }
        const R thr_l = R(drolef) * rnorm;
        const R thr_s = R(drols) * rnorm;
        for (idx_t j = 0; j < lenl; ++j) heap.push(iL[j]);
        while (!heap.empty()) {
            const idx_t jpiv = heap.top();
            heap.pop();
            const T dpiv = mul(w[jpiv], D[jpiv]);
            w[jpiv] = dpiv;
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t ucol = U.idx[k];
                const T uval = U.val[k];
                if (iw[ucol] >= 0) {
                    w[ucol] = w[ucol] - mul(uval, dpiv);
                } else if (ucol == i) {
                    dd = dd - mul(uval, dpiv);
                } else if (drop_fill && absval(mul(uval, dpiv)) < (ucol < nB ? thr_l : thr_s)) {
                    // Small fill-in is dropped as it is created
                    if (modified) dd = dd - mul(uval, dpiv);
                } else if (ucol < nB) {
                    iw[ucol] = lenl;
                    iL[lenl++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                    heap.push(ucol);
                } else {
                    iw[ucol] = lenu;
                    iU[lenu++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                }
            }
        }
        keep_entries(iL.data(), lenl, w, drop_row ? thr_l : R(0), lfilef, lkeep);
        keep_entries(iU.data(), lenu, w, drop_row ? thr_s : R(0), lfils, ukeep);
        if (modified) {
            dd = dd + discarded_sum(iL.data(), lenl, lkeep, nullptr, true);
            dd = dd + discarded_sum(iU.data(), lenu, ukeep, nullptr, false);
        }
        for (const auto &e : lkeep) L.push(e.col, w[e.col]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        const idx_t si = i - nB;
        S.push(si, dd);
        for (const auto &e : ukeep) S.push(e.col - nB, w[e.col]);
        S.ptr[si + 1] = idx_t(S.idx.size());
        for (idx_t j = 0; j < lenl; ++j) {
            iw[iL[j]] = -1;
            w[iL[j]] = T(0);
        }
        for (idx_t j = 0; j < lenu; ++j) {
            iw[iU[j]] = -1;
            w[iU[j]] = T(0);
        }
    }
    for (idx_t i = nB; i < n; ++i) U.ptr[i + 1] = U.ptr[nB];
    return F;
}

template <class T, class I>
void lower_solve(idx_t m, bool restrict_cols, const I *Lp, const I *Lj, const T *La, T *x) {
    for (idx_t i = 0; i < m; ++i) {
        T yi = x[i];
        for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
            const idx_t j = Lj[k];
            if (restrict_cols && j >= m) continue;
            yi = yi - mul(La[k], x[j]);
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
            xi = xi - mul(Ua[k], x[j]);
        }
        x[i] = mul(xi, D[i]);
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
