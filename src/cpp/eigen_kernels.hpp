// SPDX-License-Identifier: LGPL-2.1-only
// Sequential numerical kernels for the symmetric eigensolvers.
//
// Each kernel does the same floating-point operations, in the same order, as
// the pure-Python path it replaces, so both backends agree to rounding.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace schurilu_eigen {

using idx_t = std::int64_t;

// Y = A X for a CSR matrix A (nrows x ncols) and a dense row-major block
// X (ncols x k). Y is nrows x k, row-major, and is overwritten.
// Row sums run over the stored entries in storage order.
// Column indices are checked row by row as the rows are used (no separate
// pass over the whole matrix): an entry (k == 1) or a row (k > 1) with an
// index outside [0, ncols) is skipped and the function returns false, so bad
// input never reads outside X.
template <class I>
bool csr_matmat(idx_t nrows, idx_t ncols, idx_t k, const I *indptr, const I *indices,
                const double *data, const double *X, double *Y) {
    bool bad = false;
    if (k == 1) {
        for (idx_t i = 0; i < nrows; ++i) {
            const idx_t p0 = idx_t(indptr[i]), p1 = idx_t(indptr[i + 1]);
            double s = 0.0;
            for (idx_t p = p0; p < p1; ++p) {
                const idx_t j = idx_t(indices[p]);
                if (j < 0 || j >= ncols) {
                    bad = true;
                    continue;
                }
                s += data[p] * X[j];
            }
            Y[i] = s;
        }
        return !bad;
    }
    for (idx_t i = 0; i < nrows; ++i) {
        const idx_t p0 = idx_t(indptr[i]), p1 = idx_t(indptr[i + 1]);
        double *y = Y + i * k;
        for (idx_t c = 0; c < k; ++c) y[c] = 0.0;
        // check the row's column indices first (cache-hot), then multiply
        bool row_ok = true;
        for (idx_t p = p0; p < p1; ++p) {
            const idx_t j = idx_t(indices[p]);
            row_ok &= (j >= 0) & (j < ncols);
        }
        if (!row_ok) {
            bad = true;
            continue;
        }
        for (idx_t p = p0; p < p1; ++p) {
            const double a = data[p];
            const double *x = X + idx_t(indices[p]) * k;
            for (idx_t c = 0; c < k; ++c) y[c] += a * x[c];
        }
    }
    return !bad;
}

// Y = sum_j mu[j] T_j((A - cc I) / dd) X for a square CSR matrix A (n x n)
// and a row-major block X (n x k), by the Chebyshev three-term recurrence
//   W0 = X,  W1 = (A W0 - cc W0) / dd,  W_{j+1} = (2/dd) (A W_j - cc W_j) - W_{j-1}.
// Y is overwritten. Uses three n x k work blocks. Returns false (after
// skipping them) when a column index is out of range, as csr_matmat.
template <class I>
bool cheb_apply(idx_t n, idx_t k, const I *indptr, const I *indices, const double *data,
                const double *mu, idx_t nmu, double cc, double dd, const double *X, double *Y) {
    const idx_t len = n * k;
    for (idx_t t = 0; t < len; ++t) Y[t] = mu[0] * X[t];
    if (nmu == 1) return true;

    std::vector<double> w0(X, X + len), w1(len), w2(len);
    bool ok = csr_matmat<I>(n, n, k, indptr, indices, data, w0.data(), w2.data());
    for (idx_t t = 0; t < len; ++t) {
        w1[t] = (w2[t] - cc * w0[t]) / dd;
        Y[t] = Y[t] + mu[1] * w1[t];
    }
    const double scale = 2.0 / dd;
    for (idx_t j = 2; j < nmu; ++j) {
        ok = csr_matmat<I>(n, n, k, indptr, indices, data, w1.data(), w2.data()) && ok;
        const double m = mu[j];
        for (idx_t t = 0; t < len; ++t) {
            const double v = scale * (w2[t] - cc * w1[t]) - w0[t];
            w0[t] = v;  // W_{j-1} is no longer needed: store W_{j+1} there
            Y[t] += m * v;
        }
        w0.swap(w1);  // now w0 = W_j, w1 = W_{j+1}
    }
    return ok;
}

}  // namespace schurilu_eigen
