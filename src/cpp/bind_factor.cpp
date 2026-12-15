#include "bind_common.hpp"
#include "ilutp.hpp"
#include "fsai.hpp"

template <class T> static void bind_factor(nb::module_ &m) {
    m.def("fsai0", [](In1<idx_t> p, In1<idx_t> j, In1<T> a, idx_t n) {
        check_csr<true>(n, n, p, j, a.shape(0));
        auto L = [&] {
            nb::gil_scoped_release release;
            return fsai0(n, p.data(), j.data(), a.data());
        }();
        return std::make_tuple(to_numpy(std::move(L.ptr)), to_numpy(std::move(L.idx)),
                               to_numpy(std::move(L.val)));
    });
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

void bind_factors(nb::module_ &m) {
    bind_factor<double>(m);
    bind_factor<float>(m);
    bind_factor<std::complex<double>>(m);
    bind_factor<std::complex<float>>(m);
}
