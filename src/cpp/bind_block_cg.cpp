#include "bind_operators.hpp"
#include "block_cg.hpp"

using namespace schurilu::krylov;

template <class T> static void bind_type(nb::module_ &m) {
    m.def("block_pcg", [](nb::tuple a, nb::tuple precond, nb::object verify, In1<T> b, In1<T> x0,
                          In1<double> limits, idx_t limit, nb::object callback) {
        const idx_t k = limits.shape(0);
        if (k < 1 || limit < 1 || b.shape(0) != x0.shape(0) || b.shape(0) % k)
            throw nb::value_error("invalid block dimensions");
        const idx_t n = b.shape(0) / k;
        std::vector<T> x(x0.data(), x0.data() + n * k);
        BlockCG<T> solver{n, k, b.data(), x.data(), limits.data()};
        solver.A = parse_action<T>(a, n);
        solver.M = parse_action<T>(precond, n);
        if (!verify.is_none()) solver.wide_A = parse_action<Wide<T>>(verify, n);
        if (!callback.is_none())
            solver.callback = [&](const std::vector<double> &norms) {
                nb::gil_scoped_acquire acquire;
                callback(to_numpy(std::vector<double>(norms)));
            };
        std::vector<idx_t> info(k);
        if (n) {
            nb::gil_scoped_release release;
            info = solver.solve(limit);
        }
        return std::make_tuple(to_numpy(std::move(x)), to_numpy(std::move(info)));
    }, nb::arg("A"), nb::arg("M"), nb::arg("verify").none(), nb::arg("b").noconvert(),
       nb::arg("x0").noconvert(), nb::arg("limits"), nb::arg("limit"), nb::arg("callback").none());
}

void bind_block_cg(nb::module_ &m) {
    bind_type<double>(m);
    bind_type<float>(m);
    bind_type<std::complex<double>>(m);
    bind_type<std::complex<float>>(m);
}
