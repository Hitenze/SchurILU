#include "bind_operators.hpp"
#include "block_fgmres.hpp"

using namespace schurilu::krylov;

namespace {

template <class F> void load(nb::handle capsule, F &function) {
    void *p = PyCapsule_GetPointer(capsule.ptr(), PyCapsule_GetName(capsule.ptr()));
    if (!p) throw nb::python_error();
    function = reinterpret_cast<F>(p);
}

template <class T>
using InColumns = nb::ndarray<const T, nb::ndim<2>, nb::f_contig, nb::device::cpu>;

template <class T> void bind_solver(nb::module_ &m) {
    m.def("block_fgmres", [](nb::tuple routines, nb::tuple a, nb::tuple precond, nb::object verify,
                             InColumns<T> b, InColumns<T> x0, In1<double> limits, idx_t maxiter,
                             idx_t restart, double start, double step, double rounding,
                             nb::object callback, int matrix_shift, nb::object runtime) {
        const idx_t n = b.shape(0), k = b.shape(1);
        if (idx_t(x0.shape(0)) != n || idx_t(x0.shape(1)) != k || idx_t(limits.shape(0)) != 5 * k ||
            maxiter < 0 || restart < 1 || matrix_shift < 0 || matrix_shift > 2048 ||
            n > std::numeric_limits<int>::max() || routines.size() != 6)
            throw nb::value_error("invalid block iteration arguments");
        if (!std::is_same_v<T, Wide<T>> && verify.is_none())
            throw nb::value_error("missing operator for true residuals");
        Lapack<T> la;
        load(routines[0], la.gemm_);
        load(routines[1], la.potrf_);
        load(routines[2], la.trtri_);
        load(routines[3], la.geqrf_);
        load(routines[4], la.orgqr_);
        load(routines[5], la.gesvd_);
        std::vector<ColumnLimits> columns;
        for (const double *t = limits.data(); t != limits.data() + 5 * k; t += 5)
            columns.push_back({{t[0], t[1], int(t[2])}, t[3], int(t[4])});
        std::vector<T> x(x0.data(), x0.data() + n * k);
        std::vector<idx_t> info(k);
        if (n && k) {
            BlockSolver<T> solver(la, {start, step, rounding}, n, k,
                                  std::min(restart, std::max<idx_t>(1, maxiter)));
            Executor exec;
            if (!runtime.is_none()) exec = nb::cast<Executor>(runtime);
            if (exec.blas && exec.threads() > 1) {
                // PyTorch's BLAS threads the dense products on PyTorch's own pool. With one
                // thread SciPy's BLAS is faster at these shapes and keeps the serial results.
                constexpr int t = std::is_same_v<T, float>                ? 0
                                  : std::is_same_v<T, double>             ? 1
                                  : std::is_same_v<T, std::complex<float>> ? 2
                                                                           : 3;
                la.gemm_ = reinterpret_cast<decltype(la.gemm_)>(exec.blas.gemm[t]);
                la.potrf_ = reinterpret_cast<decltype(la.potrf_)>(exec.blas.potrf[t]);
                la.geqrf_ = reinterpret_cast<decltype(la.geqrf_)>(exec.blas.geqrf[t]);
                la.orgqr_ = reinterpret_cast<decltype(la.orgqr_)>(exec.blas.orgqr[t]);
                solver.whole = true;
            }
            solver.exec = exec;
            solver.A = parse_product<T>(a, n, -1, exec);
            solver.M = parse_action<T>(precond, n);
            if (!verify.is_none()) solver.wide_A = parse_product<Wide<T>>(verify, n, -1, exec);
            solver.matrix_shift = matrix_shift;
            if (!callback.is_none())
                solver.callback = [&](std::vector<double> norms, std::vector<idx_t> exponents) {
                    nb::gil_scoped_acquire acquire;
                    callback(to_numpy(std::move(norms)), to_numpy(std::move(exponents)));
                };
            nb::gil_scoped_release release;
            info = solver.solve(b.data(), x.data(), columns, maxiter);
        }
        return std::make_tuple(to_numpy(std::move(x)), to_numpy(std::move(info)));
    }, nb::arg("routines"), nb::arg("A"), nb::arg("M"), nb::arg("verify").none(),
       nb::arg("b").noconvert(), nb::arg("x0").noconvert(), nb::arg("limits"), nb::arg("maxiter"),
       nb::arg("restart"), nb::arg("start"), nb::arg("step"), nb::arg("rounding"),
       nb::arg("callback").none(), nb::arg("matrix_shift"), nb::arg("runtime").none() = nb::none());
}

} // namespace

void bind_block_fgmres(nb::module_ &m) {
    bind_solver<double>(m);
    bind_solver<float>(m);
    bind_solver<std::complex<double>>(m);
    bind_solver<std::complex<float>>(m);
}
