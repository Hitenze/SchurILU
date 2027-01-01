// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#include "bind_common.hpp"
#include "arms.hpp"
#include <nanobind/stl/array.h>

namespace {

template <class T> nb::tuple pack(CsrBuilder<T> &A) {
    return nb::make_tuple(to_numpy(std::move(A.ptr)), to_numpy(std::move(A.idx)),
                          to_numpy(std::move(A.val)));
}

nb::tuple pack(arms::Ordering &o) {
    return nb::make_tuple(to_numpy(std::move(o.d1)), to_numpy(std::move(o.d2)),
                          to_numpy(std::move(o.p)), to_numpy(std::move(o.q)));
}

template <class T> nb::tuple pack(PivotedLU<T> &fac) {
    return nb::make_tuple(pack(fac.L), to_numpy(std::move(fac.pivots)),
                          to_numpy(std::move(fac.D)), pack(fac.U), fac.zeros, fac.first_zero);
}

template <class T> void bind_arms_type(nb::module_ &m) {
    m.def("arms", [](In1<idx_t> p, In1<idx_t> col, In1<T> a, idx_t n,
                     std::array<double, 7> drop, std::array<idx_t, 7> fill, idx_t levels,
                     idx_t bsize, double tol, double pt, bool scale, bool order,
                     bool pivot, bool scan_c, nb::object runtime) {
        check_csr<true>(n, 0, p, col, a.shape(0));
        if (!n || fill[1] < 1 || fill[4] < 1 || fill[6] < 1 ||
            *std::min_element(fill.begin(), fill.end()) < 0)
            throw nb::value_error("invalid ARMS dimensions or fill limits");
        arms::Options opt{drop, fill, levels, bsize, tol, pt, scale, order, pivot, scan_c};
        if (!runtime.is_none()) opt.exec = nb::cast<Executor>(runtime);
        auto h = [&] {
            nb::gil_scoped_release release;
            return arms::setup<T>({n, p.data(), col.data(), a.data()}, opt);
        }();
        nb::list blocks;
        for (auto &l : h.levels)
            blocks.append(nb::make_tuple(pack(l.order), pack(l.factors), pack(l.E), pack(l.F)));
        return nb::make_tuple(blocks, pack(h.last), pack(h.factors),
                              to_numpy(std::move(h.factors.perm)), h.factors.swaps);
    }, nb::arg("ptr"), nb::arg("col"), nb::arg("values"), nb::arg("n"),
       nb::arg("drop"), nb::arg("fill"), nb::arg("levels"), nb::arg("block_size"),
       nb::arg("tol"), nb::arg("permtol"), nb::arg("scale"), nb::arg("order_last"),
       nb::arg("pivot"), nb::arg("scan_c"), nb::arg("runtime").none() = nb::none());
}

} // namespace

void bind_arms(nb::module_ &m) {
    bind_arms_type<double>(m);
    bind_arms_type<float>(m);
    bind_arms_type<std::complex<double>>(m);
    bind_arms_type<std::complex<float>>(m);
}
