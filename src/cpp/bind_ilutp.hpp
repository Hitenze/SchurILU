// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "bind_common.hpp"
#include "ilutp.hpp"

template <class T> static void bind_ilutp(nb::module_ &m) {
    m.def("ilutp", [](In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n,
                      double tl, double tu, idx_t ll, idx_t lu, double pt, idx_t band) {
        check_csr<true>(n, n, p, j, a.shape(0));
        if (ll < 0 || lu < 0 || band < 0) throw nb::value_error("negative ILUTP limit");
        auto f = [&] {
            nb::gil_scoped_release release;
            return ilutp(n, p.data(), j.data(), a.data(), tl, tu, ll, lu, pt, band);
        }();
        return std::make_tuple(to_numpy(std::move(f.L.ptr)), to_numpy(std::move(f.L.idx)),
                               to_numpy(std::move(f.L.val)), to_numpy(std::move(f.U.ptr)),
                               to_numpy(std::move(f.U.idx)), to_numpy(std::move(f.U.val)),
                               to_numpy(std::move(f.D)), to_numpy(std::move(f.perm)),
                               f.swaps, f.zeros, f.first_zero);
    });
}
