// ILU(0), ILU(k) and ILUT kernels with Schur-complement support.
//
// Data layout follows pargemslr's IluClass (dense work arrays indexed by
// column, CSR storage of U for the row combinations, geometric growth of the
// factor arrays), while the numerical rules (what is dropped, in which order
// updates are applied, how pivots are guarded) are exactly those of the
// pure-Python schurilu reference implementation, so both give the same
// factors.
#pragma once

#include <functional>
#include <queue>

#include "common.hpp"

namespace schurilu {

// ============================================================== ILU(0)
template <class T, class I>
Factor<T> ilu0(idx_t n, idx_t nB, const I *Ap, const I *Aj, const T *Aa,
               bool modified) {
    const idx_t nnz = n > 0 ? idx_t(Ap[n]) : 0;
    Factor<T> F(n, nB, std::max<idx_t>(nB + nnz / 2, 1));
    auto &L = F.L;
    auto &U = F.U;
    auto &S = F.S;
    auto &D = F.D;

    std::vector<idx_t> iw(n, -1), iL(n), iU(n), order;
    std::vector<T> wL(n), wU(n);
    std::vector<std::pair<idx_t, T>> tmp;

    auto sort_lower = [&](idx_t lenl) {
        tmp.resize(lenl);
        for (idx_t j = 0; j < lenl; ++j) tmp[j] = {iL[j], wL[j]};
        std::sort(tmp.begin(), tmp.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        for (idx_t j = 0; j < lenl; ++j) {
            iL[j] = tmp[j].first;
            wL[j] = tmp[j].second;
            iw[iL[j]] = j;
        }
    };

    auto eliminate_by_search = [&](idx_t jpiv, T dpiv, idx_t j, idx_t lenl,
                                   idx_t lenu, idx_t i, T &dd) {
        const idx_t us = U.ptr[jpiv];
        const idx_t *ub = U.idx.data() + us, *ue = U.idx.data() + U.ptr[jpiv + 1];
        auto update = [&](idx_t col, T &w) {
            const idx_t *p = std::lower_bound(ub, ue, col);
            if (p != ue && *p == col) w = w + mul(-U.val[us + (p - ub)], dpiv);
        };
        for (idx_t jj = j + 1; jj < lenl; ++jj) update(iL[jj], wL[jj]);
        update(i, dd);
        for (idx_t jj = 0; jj < lenu; ++jj) update(iU[jj], wU[jj]);
    };

    // ----- B part
    for (idx_t i = 0; i < nB; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T drop = T(0), dd = T(0);
        idx_t lenl = 0, lenu = 0;
        iw[i] = i;
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < i) {
                iw[col] = lenl;
                iL[lenl] = col;
                wL[lenl] = val;
                ++lenl;
            } else if (col > i) {
                iw[col] = lenu;
                iU[lenu] = col;
                wU[lenu] = val;
                ++lenu;
            } else {
                dd = val;
            }
        }
        if (lenl > 0) sort_lower(lenl);
        for (idx_t j = 0; j < lenl; ++j) {
            const idx_t jpiv = iL[j];
            const T dpiv = mul(wL[j], D[jpiv]);
            wL[j] = dpiv;
            iw[jpiv] = -1;
            // Long U row (e.g. a dense row): search it for the few
            // entries of row i instead of scanning it. Same updates.
            if (!modified && U.ptr[jpiv + 1] - U.ptr[jpiv] > 8 * (lenl - j + lenu)) {
                eliminate_by_search(jpiv, dpiv, j, lenl, lenu, i, dd);
                continue;
            }
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t col = U.idx[k];
                const idx_t jpos = iw[col];
                if (jpos < 0) {
                    drop = drop - mul(U.val[k], dpiv);
                    continue;
                }
                const T lxu = mul(-U.val[k], dpiv);
                if (col < i)
                    wL[jpos] = wL[jpos] + lxu;
                else if (col > i)
                    wU[jpos] = wU[jpos] + lxu;
                else
                    dd = dd + lxu;
            }
        }
        iw[i] = -1;
        for (idx_t j = 0; j < lenu; ++j) iw[iU[j]] = -1;
        for (idx_t j = 0; j < lenl; ++j) L.push(iL[j], wL[j]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        if (modified) dd = dd + drop;
        bool replaced;
        D[i] = inverse_pivot(dd, Aa + rs, re - rs, 0.0, replaced, modified);
        F.note_pivot(replaced, i);
        for (idx_t j = 0; j < lenu; ++j) U.push(iU[j], wU[j]);
        U.ptr[i + 1] = idx_t(U.idx.size());
    }

    // ----- Schur part
    for (idx_t i = nB; i < n; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T drop = T(0), dd = T(0);
        idx_t lenl = 0, lenu = 0;
        iw[i] = nB;
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < nB) {
                iw[col] = lenl;
                iL[lenl] = col;
                wL[lenl] = val;
                ++lenl;
            } else if (col != i) {
                iw[col] = lenu;
                iU[lenu] = col;
                wU[lenu] = val;
                ++lenu;
            } else {
                dd = val;
            }
        }
        if (lenl > 0) sort_lower(lenl);
        for (idx_t j = 0; j < lenl; ++j) {
            const idx_t jpiv = iL[j];
            const T dpiv = mul(wL[j], D[jpiv]);
            wL[j] = dpiv;
            iw[jpiv] = -1;
            // Long U row (e.g. a dense row): search it for the few
            // entries of row i instead of scanning it. Same updates.
            if (!modified && U.ptr[jpiv + 1] - U.ptr[jpiv] > 8 * (lenl - j + lenu)) {
                eliminate_by_search(jpiv, dpiv, j, lenl, lenu, i, dd);
                continue;
            }
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t col = U.idx[k];
                const idx_t jpos = iw[col];
                if (jpos < 0) {
                    drop = drop - mul(U.val[k], dpiv);
                    continue;
                }
                const T lxu = mul(-U.val[k], dpiv);
                if (col < nB)
                    wL[jpos] = wL[jpos] + lxu;
                else if (col != i)
                    wU[jpos] = wU[jpos] + lxu;
                else
                    dd = dd + lxu;
            }
        }
        if (modified) dd = dd + drop;
        iw[i] = -1;
        for (idx_t j = 0; j < lenu; ++j) iw[iU[j]] = -1;
        for (idx_t j = 0; j < lenl; ++j) L.push(iL[j], wL[j]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        const idx_t si = i - nB;
        S.push(si, dd);
        for (idx_t j = 0; j < lenu; ++j) S.push(iU[j] - nB, wU[j]);
        S.ptr[si + 1] = idx_t(S.idx.size());
    }
    for (idx_t i = nB; i < n; ++i) U.ptr[i + 1] = U.ptr[nB];
    return F;
}

// ============================================================== ILU(k)
//
// Level of fill as in Saad, Alg. 10.5: lev(i,j) = min(lev(i,j),
// lev(i,k) + lev(k,j) + 1), with lev(k,j) the level of the stored U entry.
template <class T, class I>
Factor<T> iluk(idx_t n, idx_t nB, const I *Ap, const I *Aj, const T *Aa,
               idx_t lfilb, idx_t lfilef, idx_t lfils, bool modified) {
    const idx_t nnz = n > 0 ? idx_t(Ap[n]) : 0;
    Factor<T> F(n, nB, std::max<idx_t>(nB + nnz / 2, 1));
    auto &L = F.L;
    auto &U = F.U;
    auto &S = F.S;
    auto &D = F.D;
    std::vector<idx_t> Ulev;  // level of each stored U entry

    std::vector<idx_t> iw(n, -1), iL(n), iU(n), levl(n, -1), levu(n, -1);
    std::vector<idx_t> processed(n, -1);
    std::vector<T> wL(n), wU(n);
    std::vector<std::pair<idx_t, T>> tmp;
    std::vector<idx_t> lU(n);
    std::vector<std::pair<idx_t, idx_t>> perm;
    using HeapItem = std::pair<idx_t, idx_t>;  // (column, level)
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

    auto sort_lower = [&](idx_t lenl) {
        tmp.resize(lenl);
        for (idx_t j = 0; j < lenl; ++j) tmp[j] = {iL[j], wL[j]};
        std::sort(tmp.begin(), tmp.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        for (idx_t j = 0; j < lenl; ++j) {
            iL[j] = tmp[j].first;
            wL[j] = tmp[j].second;
            iw[iL[j]] = j;
        }
    };

    // Symbolic level pass shared by both parts. `lower_limit(col)` tells
    // whether a column belongs to the L/E side, `lfil_low` is its level cap,
    // and `upper_cap(col)` gives the level cap for the U/S side.
    auto symbolic = [&](idx_t i, idx_t &lenl, idx_t &lenu, idx_t lfil_low,
                        auto is_lower, auto upper_cap) {
        for (idx_t j = 0; j < lenl; ++j) heap.push({iL[j], 0});
        while (!heap.empty()) {
            const auto [jpiv, lev_jpiv] = heap.top();
            heap.pop();
            if (processed[jpiv] == i) continue;
            if (lev_jpiv > lfil_low) {
                levl[jpiv] = -1;
                continue;
            }
            processed[jpiv] = i;
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t ucol = U.idx[k];
                const idx_t new_lev = lev_jpiv + Ulev[k] + 1;
                if (is_lower(ucol)) {
                    if (new_lev <= lfil_low) {
                        if (iw[ucol] < 0) {
                            iw[ucol] = lenl;
                            levl[ucol] = new_lev;
                            iL[lenl] = ucol;
                            wL[lenl] = T(0);
                            ++lenl;
                            heap.push({ucol, new_lev});
                        } else if (levl[ucol] > new_lev) {
                            levl[ucol] = new_lev;
                            heap.push({ucol, new_lev});
                        }
                    }
                } else if (ucol != i) {
                    if (new_lev <= upper_cap(ucol)) {
                        if (iw[ucol] < 0) {
                            iw[ucol] = lenu;
                            levu[ucol] = new_lev;
                            iU[lenu] = ucol;
                            wU[lenu] = T(0);
                            ++lenu;
                        } else if (levu[ucol] > new_lev) {
                            levu[ucol] = new_lev;
                        }
                    }
                }
            }
        }
    };

    // Numeric elimination shared by both parts.
    auto numeric = [&](idx_t i, idx_t lenl, idx_t lfil_low, T &dd, T &drop,
                       auto is_lower) {
        for (idx_t j = 0; j < lenl; ++j) {
            const idx_t jpiv = iL[j];
            if (levl[jpiv] < 0 || levl[jpiv] > lfil_low) continue;
            const T dpiv = mul(wL[j], D[jpiv]);
            wL[j] = dpiv;
            for (idx_t k = U.ptr[jpiv]; k < U.ptr[jpiv + 1]; ++k) {
                const idx_t ucol = U.idx[k];
                const idx_t jpos = iw[ucol];
                if (jpos < 0) {
                    drop = drop - mul(U.val[k], dpiv);
                    continue;
                }
                const T lxu = mul(-U.val[k], dpiv);
                if (is_lower(ucol))
                    wL[jpos] = wL[jpos] + lxu;
                else if (ucol != i)
                    wU[jpos] = wU[jpos] + lxu;
                else
                    dd = dd + lxu;
            }
        }
    };

    // ----- B part
    for (idx_t i = 0; i < nB; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T drop = T(0), dd = T(0);
        idx_t lenl = 0, lenu = 0;
        iw[i] = i;
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < i) {
                iw[col] = lenl;
                levl[col] = 0;
                iL[lenl] = col;
                wL[lenl] = val;
                ++lenl;
            } else if (col > i) {
                iw[col] = lenu;
                levu[col] = 0;
                iU[lenu] = col;
                wU[lenu] = val;
                ++lenu;
            } else {
                dd = val;
            }
        }
        auto is_lower = [i](idx_t c) { return c < i; };
        auto ucap = [&](idx_t c) { return c < nB ? lfilb : lfilef; };
        symbolic(i, lenl, lenu, lfilb, is_lower, ucap);
        if (lenl > 0) sort_lower(lenl);
        numeric(i, lenl, lfilb, dd, drop, is_lower);
        iw[i] = -1;

        idx_t keep = 0;
        for (idx_t j = 0; j < lenl; ++j) {
            const idx_t col = iL[j];
            if (levl[col] >= 0 && levl[col] <= lfilb) {
                iL[keep] = col;
                wL[keep] = wL[j];
                ++keep;
            }
            iw[col] = -1;
            levl[col] = -1;
        }
        lenl = keep;
        keep = 0;
        for (idx_t j = 0; j < lenu; ++j) {
            const idx_t col = iU[j];
            const idx_t cap = col < nB ? lfilb : lfilef;
            if (levu[col] >= 0 && levu[col] <= cap) {
                iU[keep] = col;
                wU[keep] = wU[j];
                lU[keep] = levu[col];
                ++keep;
            }
            iw[col] = -1;
            levu[col] = -1;
        }
        lenu = keep;

        // L entries are already in column order.
        for (idx_t j = 0; j < lenl; ++j) L.push(iL[j], wL[j]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        if (modified) dd = dd + drop;
        bool replaced;
        D[i] = inverse_pivot(dd, Aa + rs, re - rs, 0.0, replaced);
        F.note_pivot(replaced, i);
        perm.resize(lenu);
        for (idx_t j = 0; j < lenu; ++j) perm[j] = {iU[j], j};
        std::sort(perm.begin(), perm.end());
        for (idx_t j = 0; j < lenu; ++j) {
            const idx_t p = perm[j].second;
            U.push(iU[p], wU[p]);
            Ulev.push_back(lU[p]);
        }
        U.ptr[i + 1] = idx_t(U.idx.size());
    }

    // ----- Schur part
    for (idx_t i = nB; i < n; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T drop = T(0), dd = T(0);
        idx_t lenl = 0, lenu = 0;
        iw[i] = nB;
        for (idx_t k = rs; k < re; ++k) {
            const idx_t col = Aj[k];
            const T val = Aa[k];
            if (col < nB) {
                iw[col] = lenl;
                levl[col] = 0;
                iL[lenl] = col;
                wL[lenl] = val;
                ++lenl;
            } else if (col != i) {
                iw[col] = lenu;
                levu[col] = 0;
                iU[lenu] = col;
                wU[lenu] = val;
                ++lenu;
            } else {
                dd = val;
            }
        }
        auto is_lower = [nB](idx_t c) { return c < nB; };
        auto ucap = [&](idx_t) { return lfils; };
        symbolic(i, lenl, lenu, lfilef, is_lower, ucap);
        if (lenl > 0) sort_lower(lenl);
        numeric(i, lenl, lfilef, dd, drop, is_lower);
        if (modified) dd = dd + drop;
        iw[i] = -1;

        idx_t keep = 0;
        for (idx_t j = 0; j < lenl; ++j) {
            const idx_t col = iL[j];
            if (levl[col] >= 0 && levl[col] <= lfilef) {
                iL[keep] = col;
                wL[keep] = wL[j];
                ++keep;
            }
            iw[col] = -1;
            levl[col] = -1;
        }
        lenl = keep;
        keep = 0;
        for (idx_t j = 0; j < lenu; ++j) {
            const idx_t col = iU[j];
            if (levu[col] >= 0 && levu[col] <= lfils) {
                iU[keep] = col;
                wU[keep] = wU[j];
                ++keep;
            }
            iw[col] = -1;
            levu[col] = -1;
        }
        lenu = keep;

        for (idx_t j = 0; j < lenl; ++j) L.push(iL[j], wL[j]);
        L.ptr[i + 1] = idx_t(L.idx.size());
        const idx_t si = i - nB;
        S.push(si, dd);
        // The reference keeps Schur rows in discovery order (not sorted).
        for (idx_t j = 0; j < lenu; ++j) S.push(iU[j] - nB, wU[j]);
        S.ptr[si + 1] = idx_t(S.idx.size());
    }
    for (idx_t i = nB; i < n; ++i) U.ptr[i + 1] = U.ptr[nB];
    return F;
}

// ============================================================== ILUT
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
               idx_t lfilef, idx_t lfils, bool modified, bool drop_fill = false) {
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
    std::priority_queue<idx_t, std::vector<idx_t>, std::greater<idx_t>> heap;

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

    // ----- B part
    for (idx_t i = 0; i < nB; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T dd = T(0);
        idx_t lenl = 0, lenu = 0;
        const R rnorm = (re > rs) ? row_norm2(Aa + rs, re - rs) : R(0);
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
        T skip = T(0);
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
                } else if (ucol < i) {
                    const T v = mul(-uval, dpiv);
                    if (drop_fill && absval(v) < thr_b) {
                        if (modified) skip = skip + mul(mul(v, D[ucol]), urs[ucol]);
                        continue;
                    }
                    iw[ucol] = lenl;
                    iL[lenl++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                    heap.push(ucol);
                } else {
                    const T v = mul(-uval, dpiv);
                    if (drop_fill && absval(v) < (ucol < nB ? thr_b : thr_ef)) {
                        if (modified) skip = skip + v;
                        continue;
                    }
                    iw[ucol] = lenu;
                    iU[lenu++] = ucol;
                    w[ucol] = v;
                }
            }
        }
        keep_entries(iL.data(), lenl, w, thr_b, lfilb, lkeep);
        iUb.clear();
        iUef.clear();
        for (idx_t j = 0; j < lenu; ++j) (iU[j] < nB ? iUb : iUef).push_back(iU[j]);
        keep_entries(iUb.data(), idx_t(iUb.size()), w, thr_b, lfilb, ukeep);
        keep_entries(iUef.data(), idx_t(iUef.size()), w, thr_ef, lfilef, ukeep2);
        if (modified) {
            dd = dd + discarded_sum(iL.data(), lenl, lkeep, nullptr, true);
            dd = dd + discarded_sum(iU.data(), lenu, ukeep, &ukeep2, false);
            if (drop_fill) dd = dd + skip;
        }
        D[i] = inverse_pivot(dd, Aa + rs, re - rs);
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

    // ----- Schur part
    for (idx_t i = nB; i < n; ++i) {
        const idx_t rs = Ap[i], re = Ap[i + 1];
        T dd = T(0);
        idx_t lenl = 0, lenu = 0;
        const R rnorm = (re > rs) ? row_norm2(Aa + rs, re - rs) : R(0);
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
        T skip = T(0);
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
                } else if (ucol < nB) {
                    const T v = mul(-uval, dpiv);
                    if (drop_fill && absval(v) < thr_l) {
                        if (modified) skip = skip + mul(mul(v, D[ucol]), urs[ucol]);
                        continue;
                    }
                    iw[ucol] = lenl;
                    iL[lenl++] = ucol;
                    w[ucol] = mul(-uval, dpiv);
                    heap.push(ucol);
                } else {
                    const T v = mul(-uval, dpiv);
                    if (drop_fill && absval(v) < thr_s) {
                        if (modified) skip = skip + v;
                        continue;
                    }
                    iw[ucol] = lenu;
                    iU[lenu++] = ucol;
                    w[ucol] = v;
                }
            }
        }
        keep_entries(iL.data(), lenl, w, thr_l, lfilef, lkeep);
        keep_entries(iU.data(), lenu, w, thr_s, lfils, ukeep);
        if (modified) {
            dd = dd + discarded_sum(iL.data(), lenl, lkeep, nullptr, true);
            dd = dd + discarded_sum(iU.data(), lenu, ukeep, nullptr, false);
            if (drop_fill) dd = dd + skip;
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

// ============================================================== solves
// Forward solve with unit-lower L restricted to the leading m x m block, then
// backward solve with U + diag(1/D) on the same block. Columns >= m are
// skipped when `restrict_cols` is set (the partial-factorization case).
template <class T, class I>
void lu_solve(idx_t n, idx_t m, bool restrict_cols, const I *Lp, const I *Lj,
              const T *La, const I *Up, const I *Uj, const T *Ua, const T *D,
              const T *b, T *x) {
    for (idx_t i = 0; i < n; ++i) x[i] = b[i];
    for (idx_t i = 0; i < m; ++i) {
        T yi = x[i];
        for (idx_t k = Lp[i]; k < idx_t(Lp[i + 1]); ++k) {
            const idx_t j = Lj[k];
            if (restrict_cols && j >= m) continue;
            yi = yi - mul(La[k], x[j]);
        }
        x[i] = yi;
    }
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

} // namespace schurilu
