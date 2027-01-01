#pragma once

#include "ilu.hpp"
#include <utility>

namespace schurilu {

template <class T> class IlucEstimator {
    using R = real_t<T>;
    int rule;
    std::vector<T> eL, eU;

    T choose(T e, T inv, const std::vector<idx_t> &pat, const std::vector<T> &w,
             const std::vector<T> &est) const {
        if (rule == 2) return e;
        const T x = T(1) - e, y = T(-1) - e;
        if (rule == 3) return absval(x) > absval(y) ? x : y;
        const T tx = scalar_mul(x, inv), ty = scalar_mul(y, inv);
        R sx = 0, sy = 0;
        for (idx_t i : pat) {
            sx += absval(est[i] + scalar_mul(w[i], tx));
            sy += absval(est[i] + scalar_mul(w[i], ty));
        }
        return sx > sy ? x : y;
    }

  public:
    IlucEstimator(idx_t n, int rule)
        : rule(rule), eL(rule >= 2 ? n : 0, T(rule == 2 ? 1 : 0)), eU(eL) {}

    std::pair<R, R> scales(idx_t k, T inv,
                           const std::vector<idx_t> &lpat, const std::vector<T> &wl,
                           const std::vector<idx_t> &upat, const std::vector<T> &wu) {
        eL[k] = choose(eL[k], inv, lpat, wl, eL);
        eU[k] = choose(eU[k], inv, upat, wu, eU);
        return {std::max(R(1), absval(eL[k])), std::max(R(1), absval(eU[k]))};
    }

    void update(idx_t k, T inv,
                const std::vector<KeepEntry<T>> &lkeep, const std::vector<T> &wl,
                const std::vector<KeepEntry<T>> &ukeep, const std::vector<T> &wu) {
        const T sign = T(rule == 2 ? -1 : 1);
        const T tl = scalar_mul(scalar_mul(sign, eL[k]), inv);
        const T tu = scalar_mul(scalar_mul(sign, eU[k]), inv);
        for (const auto &e : lkeep) eL[e.col] += scalar_mul(wl[e.col], tl);
        for (const auto &e : ukeep) eU[e.col] += scalar_mul(wu[e.col], tu);
    }
};

// Rounding error of a pivot in units of eps times the sum of the magnitudes of its terms.
constexpr double iluc_rounding = 16;

// `largest` and `eps` belong to the dtype of the stored factors, which can be single.
template <class T, class I>
Factor<T> iluc(idx_t n, const I *Ap, const I *Aj, const T *Aa, double droptol,
               idx_t lfil, int drop, real_t<T> largest, real_t<T> eps) {
    using R = real_t<T>;
    const idx_t nnz = idx_t(Ap[n]);

    Factor<T> F(n, n, std::max<idx_t>(nnz, 1));
    auto &D = F.D;
    IlucEstimator<T> estimator(n, drop);

    std::vector<idx_t> Cp(n + 1, 0), Ci(nnz);
    std::vector<T> Ca(nnz);
    for (idx_t p = 0; p < nnz; ++p) ++Cp[idx_t(Aj[p]) + 1];
    for (idx_t j = 0; j < n; ++j) Cp[j + 1] += Cp[j];
    {
        std::vector<idx_t> pos(Cp.begin(), Cp.end() - 1);
        for (idx_t i = 0; i < n; ++i)
            for (idx_t p = idx_t(Ap[i]); p < idx_t(Ap[i + 1]); ++p) {
                const idx_t q = pos[idx_t(Aj[p])]++;
                if (idx_t(Aj[p]) == i) D[i] = Aa[p];
                Ci[q] = i;
                Ca[q] = Aa[p];
            }
    }

    CsrBuilder<T> &U = F.U;
    CsrBuilder<T> Lt(n, std::max<idx_t>(nnz, 1));

    std::vector<idx_t> Unext(n, 0), Lnext(n, 0);
    std::vector<std::vector<idx_t>> Uwait(n), Lwait(n);
    std::vector<T> wu(n, T(0)), wl(n, T(0));
    std::vector<char> mu(n, 0), ml(n, 0);
    std::vector<idx_t> upat, lpat;
    upat.reserve(n);
    lpat.reserve(n);
    std::vector<KeepEntry<T>> ukeep, lkeep;
    TypicalSize<T> typical(Aa, nnz);
    const R smallest = R(1) / largest;  // smaller pivots have no finite reciprocal
    // The largest entries of the rows and columns of A times eps, and the sums of the magnitudes of
    // the terms of each pivot times the precision of T, which bound its rounding error.
    const R unit = std::numeric_limits<R>::epsilon();
    std::vector<R> row_max(n, R(0)), col_max(n, R(0)), terms(n);
    for (idx_t i = 0; i < n; ++i) {
        terms[i] = absval(D[i] * unit);
        for (idx_t p = idx_t(Ap[i]); p < idx_t(Ap[i + 1]); ++p) {
            const idx_t j = idx_t(Aj[p]);
            const R size = absval(Aa[p] * eps);
            row_max[i] = std::max(row_max[i], size);
            col_max[j] = std::max(col_max[j], size);
        }
    }
    auto largest_of = [eps](const std::vector<idx_t> &pat, const std::vector<T> &w) {
        R size = 0;
        for (idx_t j : pat) size = std::max(size, absval(w[j] * eps));
        return size;
    };
    // Whether elimination with this pivot buries the entries of a later row (or column) of A.
    auto buries = [eps](const std::vector<idx_t> &pat, const std::vector<T> &w, R pivot, R other,
                        const std::vector<R> &size) {
        for (idx_t j : pat)
            if (absval(w[j] * eps) / pivot * other > size[j]) return true;
        return false;
    };

    for (idx_t k = 0; k < n; ++k) {
        const idx_t rs = idx_t(Ap[k]), re = idx_t(Ap[k + 1]);
        const idx_t cs = Cp[k], ce = Cp[k + 1];
        upat.clear();
        lpat.clear();
        for (idx_t p = rs; p < re; ++p) {
            const idx_t j = idx_t(Aj[p]);
            if (j > k) {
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

        auto active = [drop](std::vector<idx_t> entries) {
            if (drop < 0) std::sort(entries.begin(), entries.end());
            else std::reverse(entries.begin(), entries.end());
            return entries;
        };
        auto lrow = active(std::move(Lwait[k]));
        for (idx_t i : lrow) {
            const T lki = Lt.val[Lt.ptr[i] + Lnext[i]];
            for (idx_t q = Unext[i]; q < U.ptr[i + 1] - U.ptr[i]; ++q) {
                const idx_t j = U.idx[U.ptr[i] + q];
                if (j == k) continue;
                const T prod = scalar_mul(lki, U.val[U.ptr[i] + q]);
                if (mu[j]) {
                    wu[j] -= prod;
                } else {
                    wu[j] = -prod;
                    mu[j] = 1;
                    upat.push_back(j);
                }
            }
        }

        auto ucol = active(std::move(Uwait[k]));
        for (idx_t i : ucol) {
            const T uik = U.val[U.ptr[i] + Unext[i]];
            const idx_t len = Lt.ptr[i + 1] - Lt.ptr[i];
            idx_t q = Lnext[i];
            if (q < len && Lt.idx[Lt.ptr[i] + q] == k) ++q;
            for (; q < len; ++q) {
                const idx_t r = Lt.idx[Lt.ptr[i] + q];
                const T prod = scalar_mul(Lt.val[Lt.ptr[i] + q], uik);
                if (ml[r]) {
                    wl[r] -= prod;
                } else {
                    wl[r] = -prod;
                    ml[r] = 1;
                    lpat.push_back(r);
                }
            }
        }

        T pivot = D[k];
        // Below this a pivot has no correct digits and can stand for an exact zero.
        const R size_k = absval(pivot), rounding = R(iluc_rounding) * terms[k];
        const bool lost = size_k <= smallest || size_k < rounding;
        // An accurate pivot that is too small to use gets a size that does not grow with droptol.
        const bool buried = !lost && size_k < std::min(row_max[k], col_max[k]) &&
                            buries(lpat, wl, size_k, largest_of(upat, wu), row_max) &&
                            buries(upat, wu, size_k, largest_of(lpat, wl), col_max);
        if (lost || buried) {
            if (size_k < rounding) pivot = T(0);  // the phase of a rounding error is random
            auto sum = [&](bool beyond, R scale) {
                R upper = 0, lower = 0;
                for (idx_t p = rs; p < re; ++p)
                    if (beyond ? idx_t(Aj[p]) > k : idx_t(Aj[p]) != k)
                        upper += absval(Aa[p] * scale);
                for (idx_t p = cs; p < ce; ++p)
                    if (beyond ? Ci[p] > k : Ci[p] != k) lower += absval(Ca[p] * scale);
                return upper + lower;
            };
            auto count = idx_t(upat.size() + lpat.size());
            R factor = R(buried ? 1.0e-4 : 1.0e-4 + droptol), scale = 1;
            const bool beyond = sum(true, scale) > R(0);
            if (!beyond) {
                // Nothing beyond the pivot: use the rest of the row and column of A.
                factor = R(zero_row_pivot);
                count = 0;
                for (idx_t p = rs; p < re; ++p) count += idx_t(Aj[p]) != k;
                for (idx_t p = cs; p < ce; ++p) count += Ci[p] != k;
            }
            R total = sum(beyond, scale);
            if (std::isinf(total)) {
                scale = std::numeric_limits<R>::min();
                total = sum(beyond, scale);
            }
            R size = 0;
            if (total > R(0))
                size = factor * (total / R(count)) / scale;
            else if (pivot == T(0))
                size = typical.times(zero_row_pivot);
            pivot = replacement_pivot(pivot, std::max(size, rounding), largest);
            // Take the sign with which more of the later pivots grow instead of cancelling.
            idx_t grow = 0;
            for (idx_t j : upat) {
                if (!ml[j]) continue;
                const T update = scalar_mul(scalar_mul(wl[j], reciprocal(pivot)), wu[j]);
                const R plus = absval(D[j] - update), minus = absval(D[j] + update);
                grow += idx_t(plus > minus) - idx_t(plus < minus);
            }
            if (grow < 0) pivot = -pivot;
            F.note_pivot(true, k);
        }
        D[k] = reciprocal(pivot);
        const T dk = D[k];

        const R tol = R(droptol);
        R thr_l, thr_u;
        if (drop == -1) {
            thr_l = ce > cs ? row_norm2(Ca.data() + cs, ce - cs, tol) : R(0);
            thr_u = re > rs ? row_norm2(Aa + rs, re - rs, tol) : R(0);
        } else if (drop == 0) {
            thr_l = thr_u = R(0.9) * absval(pivot * tol);
        } else if (drop == 1) {
            auto average = [&](const std::vector<idx_t> &pat, const std::vector<T> &w) {
                R sum = absval(pivot);
                for (idx_t j : pat) sum += absval(w[j]);
                R scale = R(1);
                if (std::isinf(sum)) {
                    scale = std::numeric_limits<R>::min();
                    sum = absval(pivot * scale);
                    for (idx_t j : pat) sum += absval(w[j] * scale);
                }
                return R(0.9) * (sum / R(1 + pat.size()) * tol) / scale;
            };
            thr_l = average(lpat, wl);
            thr_u = average(upat, wu);
        } else {
            const auto [sl, su] = estimator.scales(k, dk, lpat, wl, upat, wu);
            const R size = absval(pivot * tol);
            thr_l = R(0.1) * size + R(0.9) * (size / sl);
            thr_u = R(0.1) * size + R(0.9) * (size / su);
        }

        auto select = [&](std::vector<idx_t> &pat, const std::vector<T> &w, R threshold,
                          std::vector<KeepEntry<T>> &out) {
            if (idx_t(pat.size()) > lfil) std::sort(pat.begin(), pat.end());
            keep_entries(pat.data(), idx_t(pat.size()), w, threshold, lfil, out, drop >= 0);
        };
        select(upat, wu, thr_u, ukeep);
        select(lpat, wl, thr_l, lkeep);
        if (drop >= 2) estimator.update(k, dk, lkeep, wl, ukeep, wu);

        auto col = ukeep.begin();
        for (const auto &e : lkeep) {
            const T mult = scalar_mul(wl[e.col], dk);
            Lt.push(e.col, mult);
            while (col != ukeep.end() && col->col < e.col) ++col;
            if (col != ukeep.end() && col->col == e.col) {
                const T term = scalar_mul(mult, wu[e.col]);
                D[e.col] -= term;
                terms[e.col] += absval(term * unit);
            }
        }

        for (const auto &e : ukeep) U.push(e.col, wu[e.col]);
        U.ptr[k + 1] = idx_t(U.idx.size());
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
        if (Lt.ptr[k + 1] > Lt.ptr[k]) Lwait[Lt.idx[Lt.ptr[k]]].push_back(k);
        if (U.ptr[k + 1] > U.ptr[k]) Uwait[U.idx[U.ptr[k]]].push_back(k);
    }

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
