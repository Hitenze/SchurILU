#include "bind_operators.hpp"
#include "arnoldi.hpp"
#include "krylov_block.hpp"
#include <algorithm>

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

    // Each system is (A, verify, matrix_shift, columns). The rows of b and x0 are vectors.
    m.def("iterate_block", [](nb::list systems, nb::tuple precond, InBlock<T> b, InBlock<T> x0,
                              idx_t limit, idx_t restart, In1<double> absolute,
                              In1<double> relative, In1<idx_t> exponent, nb::object callback,
                              idx_t width, nb::object runtime, nb::object snapshots) {
        const idx_t k = b.shape(0), n = b.shape(1);
        for (size_t size : {absolute.shape(0), relative.shape(0), exponent.shape(0), x0.shape(0)})
            if (size != size_t(k)) throw nb::value_error("invalid number of columns");
        if (x0.shape(1) != b.shape(1) || limit < 0 || restart < 0 || width < 1 ||
            width > Batch<T>::max_width)
            throw nb::value_error("invalid iteration dimensions");
        Executor exec;
        if (!runtime.is_none()) exec = nb::cast<Executor>(runtime);
        std::vector<System<T>> parsed;
        std::vector<std::vector<idx_t>> ids;
        for (nb::handle item : systems) {
            auto t = nb::cast<nb::tuple>(item, false);
            if (t.size() != 4) throw nb::value_error("invalid system");
            const int shift = nb::cast<int>(t[2]);
            if (shift < 0 || shift > 2048) throw nb::value_error("invalid matrix shift");
            parsed.push_back({n, nullptr, parse_product<T>(t[0], n, -1, exec),
                              parse_action<T>(precond, n), {}, {}, {}, shift, exec});
            if (!t[1].is_none()) parsed.back().wide_A = parse_product<Wide<T>>(t[1], n, -1, exec);
            auto columns = nb::cast<In1<idx_t>>(t[3], false);
            ids.emplace_back(columns.data(), columns.data() + columns.shape(0));
            for (idx_t j : ids.back())
                if (j < 0 || j >= k) throw nb::value_error("column index out of range");
        }
        std::vector<T> x(x0.data(), x0.data() + n * k);
        std::vector<idx_t> info(k);
        std::vector<double> norms(k);
        const bool verbose = !callback.is_none();
        Columns<T> job{b.data(), x.data(), {}, restart, limit, width, verbose, info.data(),
                       norms.data(), {}};
        std::vector<idx_t> depths;
        nb::object record;
        if (!snapshots.is_none()) {
            auto args = nb::cast<nb::tuple>(snapshots, false);
            if (restart || args.size() != 2) throw nb::value_error("invalid PCG observer");
            auto steps = nb::cast<In1<idx_t>>(args[0], false);
            record = args[1];
            depths.assign(steps.data(), steps.data() + steps.shape(0));
            if (!std::is_sorted(depths.begin(), depths.end()))
                throw nb::value_error("PCG depths must be sorted");
            job.observe = [&](idx_t id, idx_t step, const T *v, idx_t stride, bool done) {
                if (!done && !std::binary_search(depths.begin(), depths.end(), step)) return;
                std::vector<T> values(n);
                for (idx_t i = 0; i < n; ++i) values[i] = v[i * stride];
                nb::gil_scoped_acquire acquire;
                record(id, step, to_numpy(std::move(values)));
            };
        }
        for (idx_t j = 0; j < k; ++j)
            job.tolerance.push_back({absolute.data()[j], relative.data()[j],
                                     int(exponent.data()[j])});
        const auto report = [&] {
            nb::gil_scoped_acquire acquire;
            callback(to_numpy(std::vector<double>(norms)));
        };
        if (n) {
            nb::gil_scoped_release release;
            solve_columns<T>(parsed, ids, job, report);
        }
        return std::make_tuple(to_numpy(std::move(x)), to_numpy(std::move(info)));
    }, nb::arg("systems"), nb::arg("M"), nb::arg("b").noconvert(), nb::arg("x0").noconvert(),
       nb::arg("limit"), nb::arg("restart"), nb::arg("absolute"), nb::arg("relative"),
       nb::arg("exponent"), nb::arg("callback").none(), nb::arg("width") = 8,
       nb::arg("runtime").none() = nb::none(), nb::arg("snapshots").none() = nb::none());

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

    m.def("lanczos_data", [](nb::tuple a, nb::tuple precond, In1<T> v, idx_t steps, idx_t window) {
        idx_t n = v.shape(0);
        if (steps <= 0 || steps > n || window < 0 || window > steps)
            throw nb::value_error("invalid Lanczos dimensions or reorthogonalization window");
        auto A = parse_action<T>(a, n);
        auto M = parse_action<T>(precond, n);
        real_t<T> initial;
        auto result = [&] {
            nb::gil_scoped_release release;
            return planczos(A, M, v.data(), n, steps, window, &initial);
        }();
        return std::make_tuple(to_numpy(std::move(result.first)), to_numpy(std::move(result.second)),
                               initial);
    }, nb::arg("A"), nb::arg("M"), nb::arg("v").noconvert(), nb::arg("steps"), nb::arg("window"));
}

void bind_krylov(nb::module_ &m) {
    bind_solvers<double>(m);
    bind_solvers<float>(m);
    bind_solvers<std::complex<double>>(m);
    bind_solvers<std::complex<float>>(m);
}
