#include "bind_operators.hpp"
#include "krylov.hpp"

using namespace schurilu::krylov;

template <class T> static void bind_solvers(nb::module_ &m) {
    m.def("iterate", [](nb::tuple a, nb::tuple precond, nb::object verify, In1<T> b,
                        In1<T> x0, idx_t limit, idx_t restart, double absolute,
                        double relative, int exponent, nb::object callback) {
        const idx_t n = b.shape(0);
        if (x0.shape(0) != b.shape(0) || limit < 0 || restart < 0)
            throw nb::value_error("invalid iteration dimensions");
        System<T> sys{n, b.data(), parse_action<T>(a, n), parse_action<T>(precond, n),
                      {}, {absolute, relative, exponent}, {}};
        if (!verify.is_none()) sys.wide_A = parse_action<Wide<T>>(verify, n);
        if (!callback.is_none()) {
            sys.callback = [&](double norm) {
                nb::gil_scoped_acquire acquire;
                callback(norm);
            };
        }
        std::vector<T> x(n);
        std::copy_n(x0.data(), n, x.data());
        idx_t info = 0;
        if (n) {
            nb::gil_scoped_release release;
            info = restart ? fgmres(sys, x.data(), restart, limit) : pcg(sys, x.data(), limit);
        }
        return std::make_tuple(to_numpy(std::move(x)), info);
    }, nb::arg("A"), nb::arg("M"), nb::arg("verify").none(), nb::arg("b").noconvert(),
       nb::arg("x0").noconvert(), nb::arg("limit"), nb::arg("restart"), nb::arg("absolute"),
       nb::arg("relative"), nb::arg("exponent"), nb::arg("callback").none());

    m.def("planczos", [](nb::tuple a, nb::tuple precond, In1<T> v, idx_t steps) {
        idx_t n = v.shape(0);
        if (steps <= 0 || steps > n) throw nb::value_error("invalid Lanczos dimensions");
        auto A = parse_action<T>(a, n);
        auto M = parse_action<T>(precond, n);
        auto result = [&] {
            nb::gil_scoped_release release;
            return planczos(A, M, v.data(), n, steps);
        }();
        return std::make_tuple(to_numpy(std::move(result.first)), to_numpy(std::move(result.second)));
    }, nb::arg("A"), nb::arg("M"), nb::arg("v").noconvert(), nb::arg("steps"));
}

void bind_krylov(nb::module_ &m) {
    bind_solvers<double>(m);
    bind_solvers<float>(m);
    bind_solvers<std::complex<double>>(m);
    bind_solvers<std::complex<float>>(m);
}
