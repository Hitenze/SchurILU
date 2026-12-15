#include "bind_operators.hpp"
#include "arnoldi.hpp"

using namespace schurilu::krylov;

template <class T> static void bind_solvers(nb::module_ &m) {
    m.def("iterate", [](nb::tuple a, nb::object precond, nb::object verify, In1<T> b,
                        In1<T> x0, idx_t limit, idx_t restart, double absolute,
                        double relative, int exponent, nb::object callback, int matrix_shift,
                        nb::object runtime) {
        const idx_t n = b.shape(0);
        if (x0.shape(0) != b.shape(0) || limit < 0 || restart < 0 ||
            matrix_shift < 0 || matrix_shift > 2048)
            throw nb::value_error("invalid iteration dimensions");
        Executor exec;
        if (!runtime.is_none()) exec = nb::cast<Executor>(runtime);
        auto M = precond.is_none() ? Action<T>{} : parse_action<T>(precond, n);
        System<T> sys{n, b.data(), parse_product<T>(a, n, -1, exec), std::move(M),
                      {}, {absolute, relative, exponent}, {}, matrix_shift, exec};
        if (!verify.is_none()) sys.wide_A = parse_product<Wide<T>>(verify, n, -1, exec);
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
    }, nb::arg("A"), nb::arg("M").none(), nb::arg("verify").none(), nb::arg("b").noconvert(),
       nb::arg("x0").noconvert(), nb::arg("limit"), nb::arg("restart"), nb::arg("absolute"),
       nb::arg("relative"), nb::arg("exponent"), nb::arg("callback").none(), nb::arg("matrix_shift") = 0,
       nb::arg("runtime").none() = nb::none());

    m.def("arnoldi", [](nb::tuple a, In1<T> start, idx_t target, idx_t keep, double tol,
                        double orth, idx_t limit, idx_t cycles, nb::callable project) {
        idx_t n = start.shape(0);
        if (target <= 0 || target > n || keep < 0 || keep > target || limit < 1 ||
            cycles < 0 || !(orth > 0)) throw nb::value_error("invalid Arnoldi parameters");
        auto A = parse_action<T>(a, n);
        auto schur = [&](std::vector<T> h, idx_t j, idx_t rank) -> SchurBasis<T> {
            nb::gil_scoped_acquire acquire;
            auto result = nb::cast<nb::tuple>(project(to_numpy(std::move(h)), j, rank));
            if (result.size() != 2) throw nb::value_error("invalid Schur projection");
            auto H = nb::cast<In1<T>>(result[0], false);
            auto Q = nb::cast<In1<T>>(result[1], false);
            idx_t k = Q.shape(0) / j;
            if (k <= 0 || k > j || j * k != idx_t(Q.shape(0)) || k * k != idx_t(H.shape(0)))
                throw nb::value_error("invalid Schur projection dimensions");
            return {{H.data(), H.data() + k * k}, {Q.data(), Q.data() + j * k}, k};
        };
        auto result = [&] {
            nb::gil_scoped_release release;
            return arnoldi(A, start.data(), n, target, keep, tol, orth, limit, cycles, schur);
        }();
        return std::make_tuple(to_numpy(std::move(result.V)), to_numpy(std::move(result.H)),
                               result.rank, result.steps, result.failed_at);
    }, nb::arg("A"), nb::arg("start").noconvert(), nb::arg("target"), nb::arg("keep"),
       nb::arg("tol"), nb::arg("orthtol"), nb::arg("limit"), nb::arg("cycles"),
       nb::arg("project"));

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
