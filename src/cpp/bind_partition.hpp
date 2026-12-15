// nanobind bindings for the k-way partitioner (partition.hpp).
// Included by bindings.cpp after In1, to_numpy and check_csr are defined.
#pragma once

#include <cstdint>
#include <vector>

#include "partition.hpp"

namespace schurilu_bind_partition {

inline schurilu::part::Options make_options(double ufactor, idx_t niter, idx_t ncuts,
                                            std::uint64_t seed, bool contig) {
    if (!(ufactor >= 0.0) || ufactor > 1e6) throw nb::value_error("ufactor must be in [0, 1e6]");
    if (niter < 1) throw nb::value_error("niter must be >= 1");
    if (ncuts < 1) throw nb::value_error("ncuts must be >= 1");
    schurilu::part::Options o;
    o.ufactor = ufactor;
    o.niter = niter;
    o.ncuts = ncuts;
    o.seed = seed;
    o.contig = contig;
    return o;
}

inline schurilu::part::Method make_method(int method) {
    if (method == 0) return schurilu::part::Method::KWay;
    if (method == 1) return schurilu::part::Method::Recursive;
    throw nb::value_error("method must be 0 (kway) or 1 (recursive)");
}

}  // namespace schurilu_bind_partition

template <class I> static void bind_partition(nb::module_ &m) {
    namespace bp = schurilu_bind_partition;
    m.def(
        "kway_partition",
        [](In1<I> Ap, In1<I> Aj, idx_t n, idx_t k, int method, double ufactor, idx_t niter,
           idx_t ncuts, std::uint64_t seed, bool contig) {
            check_csr(n, 0, Ap, Aj, Aj.shape(0));
            if (k < 1) throw nb::value_error("k must be >= 1");
            auto opt = bp::make_options(ufactor, niter, ncuts, seed, contig);
            auto meth = bp::make_method(method);
            std::vector<order::vid> part;
            {
                nb::gil_scoped_release release;
                auto g = order::symmetric_pattern<I>(n, Ap.data(), Aj.data());
                auto w = schurilu::part::unit_weights(g);
                part = schurilu::part::partition(w, k, meth, opt);
            }
            return to_numpy(std::move(part));
        },
        nb::arg("Ap"), nb::arg("Aj"), nb::arg("n"), nb::arg("k"), nb::arg("method") = 0,
        nb::arg("ufactor") = 30.0, nb::arg("niter") = 10, nb::arg("ncuts") = 1,
        nb::arg("seed") = 0, nb::arg("contig") = false);
    m.def(
        "multilevel_kway",
        [](In1<I> Ap, In1<I> Aj, idx_t n, idx_t nlev, idx_t k, idx_t minsep, int method,
           double ufactor, idx_t niter, idx_t ncuts, std::uint64_t seed, bool contig) {
            check_csr(n, 0, Ap, Aj, Aj.shape(0));
            if (nlev < 1) throw nb::value_error("nlev must be >= 1");
            if (k < 2) throw nb::value_error("k must be >= 2");
            if (minsep < 0) throw nb::value_error("minsep must be >= 0");
            auto opt = bp::make_options(ufactor, niter, ncuts, seed, contig);
            auto meth = bp::make_method(method);
            schurilu::part::MultilevelOrder r;
            {
                nb::gil_scoped_release release;
                auto g = order::symmetric_pattern<I>(n, Ap.data(), Aj.data());
                r = schurilu::part::multilevel_order(g, nlev, k, minsep, meth, opt);
            }
            return std::make_tuple(to_numpy(std::move(r.perm)), to_numpy(std::move(r.lev_ptr)),
                                   to_numpy(std::move(r.dom_ptr)));
        },
        nb::arg("Ap"), nb::arg("Aj"), nb::arg("n"), nb::arg("nlev"), nb::arg("k"),
        nb::arg("minsep"), nb::arg("method") = 0, nb::arg("ufactor") = 30.0,
        nb::arg("niter") = 10, nb::arg("ncuts") = 1, nb::arg("seed") = 0,
        nb::arg("contig") = false);
}
