#include "bind_common.hpp"
#include "bind_ilutp.hpp"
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
    bind_ilutp<T>(m);
}

void bind_factors(nb::module_ &m) {
    bind_factor<double>(m);
    bind_factor<float>(m);
    bind_factor<std::complex<double>>(m);
    bind_factor<std::complex<float>>(m);
}
