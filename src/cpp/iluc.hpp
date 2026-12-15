// Crout ILU (Li, Saad, Chow 2003). Same steps and rounding as iluc.py.
#pragma once

#include "ilu.hpp"

namespace schurilu {

template <class T, class I>
Factor<T> iluc(idx_t n, const I *Ap, const I *Aj, const T *Aa, double droptol,
               idx_t lfil, bool itsol = false) {
    using R = real_t<T>;
    const idx_t nnz = idx_t(Ap[n]);

    // A by columns, rows sorted.
    std::vector<idx_t> Cp(n + 1, 0), Ci(nnz);
    std::vector<T> Ca(nnz);
    for (idx_t p = 0; p < nnz; ++p) ++Cp[idx_t(Aj[p]) + 1];
    for (idx_t j = 0; j < n; ++j) Cp[j + 1] += Cp[j];
    {
        std::vector<idx_t> pos(Cp.begin(), Cp.end() - 1);
        for (idx_t i = 0; i < n; ++i)
            for (idx_t p = idx_t(Ap[i]); p < idx_t(Ap[i + 1]); ++p) {
                const idx_t q = pos[idx_t(Aj[p])]++;
                Ci[q] = i;
                Ca[q] = Aa[p];
            }
    }

    Factor<T> F(n, n, std::max<idx_t>(nnz, 1));
    auto &D = F.D;
    // U by rows, L by columns (L transposed at the end).
    CsrBuilder<T> &U = F.U;
    CsrBuilder<T> Lt(n, std::max<idx_t>(nnz, 1));

    std::vector<idx_t> Unext(n, 0), Lnext(n, 0);
    std::vector<std::vector<idx_t>> Uwait(n), Lwait(n);
    std::vector<T> wu(n, T(0)), wl(n, T(0));
    std::vector<char> mu(n, 0), ml(n, 0);
    std::vector<idx_t> upat, lpat, lrow, ucol;
    upat.reserve(n);
    lpat.reserve(n);
    std::vector<KeepEntry<T>> ukeep, lkeep;

    for (idx_t k = 0; k < n; ++k) {
        const idx_t rs = idx_t(Ap[k]), re = idx_t(Ap[k + 1]);
        const idx_t cs = Cp[k], ce = Cp[k + 1];
        const R rnorm = (re > rs) ? row_norm2(Aa + rs, re - rs) : R(0);
        const R cnorm = (ce > cs) ? row_norm2(Ca.data() + cs, ce - cs) : R(0);

        T dd = T(0);
        upat.clear();
        lpat.clear();
        for (idx_t p = rs; p < re; ++p) {
            const idx_t j = idx_t(Aj[p]);
            if (j == k) {
                dd = Aa[p];
            } else if (j > k) {
                wu[j] = Aa[p];
                mu[j] = 1;
                upat.push_back(j);
            }
        }
        for (idx_t p = cs; p < ce; ++p) {
            const idx_t r = Ci[p];
            if (r > k) {
                wl[r] = Ca[p];
                ml[r] = 1;
                lpat.push_back(r);
            }
        }

        lrow = Lwait[k];
        std::sort(lrow.begin(), lrow.end());
        for (idx_t i : lrow) {
            const T lki = Lt.val[Lt.ptr[i] + Lnext[i]];
            for (idx_t q = Unext[i]; q < U.ptr[i + 1] - U.ptr[i]; ++q) {
                const idx_t j = U.idx[U.ptr[i] + q];
                const T prod = mul(U.val[U.ptr[i] + q], lki);
                if (j == k) {
                    dd -= prod;
                } else if (mu[j]) {
                    wu[j] -= prod;
                } else {
                    wu[j] = -prod;
                    mu[j] = 1;
                    upat.push_back(j);
                }
            }
        }

        ucol = Uwait[k];
        std::sort(ucol.begin(), ucol.end());
        for (idx_t i : ucol) {
            const T uik = U.val[U.ptr[i] + Unext[i]];
            const idx_t len = Lt.ptr[i + 1] - Lt.ptr[i];
            idx_t q = Lnext[i];
            if (q < len && Lt.idx[Lt.ptr[i] + q] == k) ++q;
            for (; q < len; ++q) {
                const idx_t r = Lt.idx[Lt.ptr[i] + q];
                const T prod = mul(Lt.val[Lt.ptr[i] + q], uik);
                if (ml[r]) {
                    wl[r] -= prod;
                } else {
                    wl[r] = -prod;
                    ml[r] = 1;
                    lpat.push_back(r);
                }
            }
        }

        if (itsol) {
            // ITSOL 2 ilutc, drop = 0: 0.9 * droptol * |pivot|, strict.
            const R floor = pivot_floor(Aa + rs, re - rs);
            const R mag = absval(dd);
            const R tol = R(0.9) * ((mag < floor ? floor : mag) * R(droptol));
            keep_entries(upat.data(), idx_t(upat.size()), wu, tol, lfil, ukeep, true);
            keep_entries(lpat.data(), idx_t(lpat.size()), wl, tol, lfil, lkeep, true);
        } else {
            keep_entries(upat.data(), idx_t(upat.size()), wu, R(droptol) * rnorm, lfil, ukeep);
            keep_entries(lpat.data(), idx_t(lpat.size()), wl, R(droptol) * cnorm, lfil, lkeep);
        }
        D[k] = inverse_pivot(dd, Aa + rs, re - rs);
        const T dk = D[k];

        for (const auto &e : ukeep) U.push(e.col, wu[e.col]);
        U.ptr[k + 1] = idx_t(U.idx.size());
        for (const auto &e : lkeep) Lt.push(e.col, mul(wl[e.col], dk));
        Lt.ptr[k + 1] = idx_t(Lt.idx.size());

        for (idx_t j : upat) mu[j] = 0;
        for (idx_t r : lpat) ml[r] = 0;

        for (idx_t i : lrow) {
            if (++Lnext[i] < Lt.ptr[i + 1] - Lt.ptr[i])
                Lwait[Lt.idx[Lt.ptr[i] + Lnext[i]]].push_back(i);
        }
        for (idx_t i : ucol) {
            if (++Unext[i] < U.ptr[i + 1] - U.ptr[i])
                Uwait[U.idx[U.ptr[i] + Unext[i]]].push_back(i);
        }
        std::vector<idx_t>().swap(Lwait[k]);
        std::vector<idx_t>().swap(Uwait[k]);
        if (Lt.ptr[k + 1] > Lt.ptr[k]) Lwait[Lt.idx[Lt.ptr[k]]].push_back(k);
        if (U.ptr[k + 1] > U.ptr[k]) Uwait[U.idx[U.ptr[k]]].push_back(k);
    }

    // L = Lt^T, rows sorted by column.
    auto &L = F.L;
    const idx_t lnz = Lt.ptr[n];
    std::fill(L.ptr.begin(), L.ptr.end(), 0);
    for (idx_t p = 0; p < lnz; ++p) ++L.ptr[Lt.idx[p] + 1];
    for (idx_t i = 0; i < n; ++i) L.ptr[i + 1] += L.ptr[i];
    L.idx.assign(lnz, 0);
    L.val.assign(lnz, T(0));
    std::vector<idx_t> pos(L.ptr.begin(), L.ptr.end() - 1);
    for (idx_t j = 0; j < n; ++j)
        for (idx_t p = Lt.ptr[j]; p < Lt.ptr[j + 1]; ++p) {
            const idx_t q = pos[Lt.idx[p]]++;
            L.idx[q] = j;
            L.val[q] = Lt.val[p];
        }
    return F;
}

} // namespace schurilu
