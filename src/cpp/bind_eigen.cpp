// SPDX-License-Identifier: LGPL-2.1-only
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cmath>
#include <limits>

#include "eigen_kernels.hpp"

namespace nb = nanobind;
namespace {
using schurilu_eigen::idx_t;

template <class T> using In1 = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using InBlock = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using OutBlock = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

template <class I>
static void check_csr(idx_t nrows, idx_t ncols, const In1<I> &Ap, const In1<I> &Aj,
                      const In1<double> &Ax) {
    if (nrows < 0 || ncols < 0) throw nb::value_error("negative matrix size");
    if (Ap.shape(0) != size_t(nrows) + 1) throw nb::value_error("indptr must have length nrows + 1");
    if (Aj.shape(0) != Ax.shape(0)) throw nb::value_error("indices and data lengths differ");
    const I *p = Ap.data();
    if (p[0] != 0) throw nb::value_error("indptr must start at 0");
    for (idx_t i = 0; i < nrows; ++i)
        if (p[i + 1] < p[i]) throw nb::value_error("indptr must be non-decreasing");
    if (size_t(p[nrows]) > Ax.shape(0)) throw nb::value_error("indptr exceeds data length");
    // Column indices are checked inside the kernels, as they are read (one
    // pass over the matrix instead of two).
}

// Rows and columns of a 1-D (n,) or 2-D (n, k) block.
static void block_shape(const nb::ndarray<> &a, idx_t &rows, idx_t &cols) {
    if (a.ndim() == 1) {
        rows = idx_t(a.shape(0));
        cols = 1;
    } else if (a.ndim() == 2) {
        rows = idx_t(a.shape(0));
        cols = idx_t(a.shape(1));
    } else {
        throw nb::value_error("block must be 1-D or 2-D");
    }
}

template <class I> static void bind_index(nb::module_ &m) {
    m.def("csr_matmat",
          [](In1<I> Ap, In1<I> Aj, In1<double> Ax, idx_t nrows, idx_t ncols, InBlock X,
             OutBlock Y) {
              check_csr<I>(nrows, ncols, Ap, Aj, Ax);
              idx_t xr, xc, yr, yc;
              block_shape(nb::ndarray<>(X), xr, xc);
              block_shape(nb::ndarray<>(Y), yr, yc);
              if (xr != ncols || yr != nrows || xc != yc || X.ndim() != Y.ndim())
                  throw nb::value_error("block shapes do not match the matrix");
              bool ok;
              {
                  nb::gil_scoped_release release;
                  ok = schurilu_eigen::csr_matmat<I>(nrows, ncols, xc, Ap.data(), Aj.data(),
                                                  Ax.data(), X.data(), Y.data());
              }
              if (!ok) throw nb::value_error("column index out of range");
          },
          // Without conversion, or 64-bit indices could end up in the 32-bit overload.
          nb::arg("indptr").noconvert(), nb::arg("indices").noconvert(),
          nb::arg("data"), nb::arg("nrows"),
          nb::arg("ncols"), nb::arg("X"), nb::arg("Y").noconvert(),
          "Y[:] = A @ X for CSR A; X and Y are C-contiguous float64, 1-D or 2-D.");
    m.def("cheb_apply",
          [](In1<I> Ap, In1<I> Aj, In1<double> Ax, idx_t n, In1<double> mu, double cc, double dd,
             InBlock X, OutBlock Y) {
              check_csr<I>(n, n, Ap, Aj, Ax);
              if (mu.shape(0) < 1) throw nb::value_error("mu must not be empty");
              if (!(dd > 0.0) || !std::isfinite(dd) || !std::isfinite(cc))
                  throw nb::value_error("dd must be positive and finite");
              idx_t xr, xc, yr, yc;
              block_shape(nb::ndarray<>(X), xr, xc);
              block_shape(nb::ndarray<>(Y), yr, yc);
              if (xr != n || yr != n || xc != yc || X.ndim() != Y.ndim())
                  throw nb::value_error("block shapes do not match the matrix");
              bool ok;
              {
                  nb::gil_scoped_release release;
                  ok = schurilu_eigen::cheb_apply<I>(n, xc, Ap.data(), Aj.data(), Ax.data(),
                                                  mu.data(), idx_t(mu.shape(0)), cc, dd,
                                                  X.data(), Y.data());
              }
              if (!ok) throw nb::value_error("column index out of range");
          },
          // Without conversion, or 64-bit indices could end up in the 32-bit overload.
          nb::arg("indptr").noconvert(), nb::arg("indices").noconvert(),
          nb::arg("data"), nb::arg("n"), nb::arg("mu"),
          nb::arg("cc"), nb::arg("dd"), nb::arg("X"), nb::arg("Y").noconvert(),
          "Y[:] = sum_j mu[j] T_j((A - cc I)/dd) X by the three-term recurrence.");
}

} // namespace

void bind_eigen(nb::module_ &m) {
    bind_index<std::int32_t>(m);
    bind_index<std::int64_t>(m);
}
