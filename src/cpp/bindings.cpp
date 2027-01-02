#include "bind_common.hpp"
#include "block.hpp"
#include "iluc.hpp"
#include "match.hpp"
#include "order.hpp"
#include "reorder.hpp"
#include "ddpq.hpp"

#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>

template <class Kernel, class... Args>
static auto run_factor(Kernel kernel, Args... args) {
    nb::gil_scoped_release release;
    return kernel(args...);
}

template <class T, class I> static void bind_type(nb::module_ &m) {
    m.def("ilu0",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, bool modified,
             std::optional<In1<idx_t>> order) {
              check_csr<true>(n, nB, Ap, Aj, Aa.shape(0));
              if (order && order->shape(0) != static_cast<size_t>(n))
                  throw std::invalid_argument("order must have n entries");
              auto F = run_factor(ilu0<T, I>, n, nB, Ap.data(), Aj.data(), Aa.data(), modified,
                                  order ? order->data() : nullptr);
              return factor_to_tuple(std::move(F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("modified"), nb::arg("order") = nb::none());
    m.def("iluk",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, idx_t lb, idx_t lef,
             idx_t ls, bool modified) {
              check_csr<true>(n, nB, Ap, Aj, Aa.shape(0));
              auto F = run_factor(iluk<T, I>, n, nB, Ap.data(), Aj.data(), Aa.data(),
                                  lb, lef, ls, modified);
              return factor_to_tuple(std::move(F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("lfilb"), nb::arg("lfilef"), nb::arg("lfils"),
          nb::arg("modified"));
    m.def("ilut",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, double db, double def,
             double ds, idx_t lb, idx_t lef, idx_t ls, bool modified, bool drop_fill,
             bool drop_row, bool l2, bool coefficient) {
              check_csr<true>(n, nB, Ap, Aj, Aa.shape(0));
              auto F = run_factor(ilut<T, I>, n, nB, Ap.data(), Aj.data(), Aa.data(),
                                  db, def, ds, lb, lef, ls, modified, drop_fill, drop_row, l2,
                                  coefficient);
              return factor_to_tuple(std::move(F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("drolb"), nb::arg("drolef"), nb::arg("drols"),
          nb::arg("lfilb"), nb::arg("lfilef"), nb::arg("lfils"), nb::arg("modified"),
          nb::arg("drop_fill") = true, nb::arg("drop_row") = true, nb::arg("l2") = false,
          nb::arg("coefficient") = true);
    m.def("iluc",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, double droptol, idx_t lfil,
             int drop, double largest) {
              check_csr<true>(n, n, Ap, Aj, Aa.shape(0));
              if (drop < -1 || drop > 4) throw nb::value_error("invalid iluc drop rule");
              auto F = run_factor(iluc<T, I>, n, Ap.data(), Aj.data(), Aa.data(),
                                  droptol, lfil, drop, real_t<T>(largest));
              return factor_to_tuple(std::move(F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("droptol"), nb::arg("lfil"), nb::arg("drop"), nb::arg("largest"));
    m.def("lu_solve",
          [](In1<I> Lp, In1<I> Lj, In1<T> La, In1<I> Up, In1<I> Uj, In1<T> Ua, In1<T> D,
             In1<T> b, idx_t m_, bool restrict_cols) {
              const idx_t n = idx_t(b.shape(0));
              if (m_ < 0 || m_ > n || D.shape(0) < size_t(m_))
                  throw nb::value_error("inconsistent factor sizes");
              check_csr(n, m_, Lp, Lj, La.shape(0));
              check_csr(n, m_, Up, Uj, Ua.shape(0));
              std::vector<T> x(n);
              {
                  nb::gil_scoped_release release;
                  lu_solve<T, I>(n, m_, restrict_cols, Lp.data(), Lj.data(), La.data(),
                                 Up.data(), Uj.data(), Ua.data(), D.data(), b.data(),
                                 x.data());
              }
              return to_numpy(std::move(x));
          },
          nb::arg("Lp"), nb::arg("Lj"), nb::arg("La"), nb::arg("Up"), nb::arg("Uj"),
          nb::arg("Ua"), nb::arg("D"), nb::arg("b"), nb::arg("m"), nb::arg("restrict_cols"));
    m.def("lu_solve_block",
          [](In1<I> Lp, In1<I> Lj, In1<T> La, In1<I> Up, In1<I> Uj, In1<T> Ua, In1<T> D,
             InBlock<T> b, idx_t m_, bool restrict_cols) {
              const idx_t n = b.shape(0), w = b.shape(1);
              if (m_ < 0 || m_ > n || D.shape(0) < size_t(m_))
                  throw nb::value_error("inconsistent factor sizes");
              check_csr(n, m_, Lp, Lj, La.shape(0));
              check_csr(n, m_, Up, Uj, Ua.shape(0));
              std::vector<T> x(n * w);
              if (w) {
                  nb::gil_scoped_release release;
                  lu_solve<T, I>(n, m_, restrict_cols, Lp.data(), Lj.data(), La.data(),
                                 Up.data(), Uj.data(), Ua.data(), D.data(), b.data(),
                                 x.data(), w);
              }
              return to_numpy(std::move(x));
          },
          nb::arg("Lp"), nb::arg("Lj"), nb::arg("La"), nb::arg("Up"), nb::arg("Uj"),
          nb::arg("Ua"), nb::arg("D"), nb::arg("b"), nb::arg("m"), nb::arg("restrict_cols"));
}

template <class I> static void bind_order(nb::module_ &m) {
    m.def("reorder_blocks", [](In1<I> ptr, In1<I> col, In1<idx_t> p, In1<idx_t> q,
                               In1<idx_t> levels) {
        idx_t n = p.shape(0);
        if (p.shape(0) != q.shape(0)) throw nb::value_error("permutation lengths differ");
        check_csr(n, 0, ptr, col, col.shape(0));
        auto blocks = [&] {
            nb::gil_scoped_release release;
            return reorder_blocks(n, ptr.data(), col.data(), p.data(), q.data(),
                                  levels.data(), levels.shape(0));
        }();
        nb::list result;
        for (auto &b : blocks)
            result.append(nb::make_tuple(to_numpy(std::move(b.ptr)), to_numpy(std::move(b.idx)),
                                         to_numpy(std::move(b.val))));
        return result;
    });
    m.def("order_rcm", [](In1<I> p, In1<I> j, idx_t n) {
        check_csr(n, 0, p, j, j.shape(0));
        auto perm = [&] {
            nb::gil_scoped_release release;
            return order::rcm(order::symmetric_pattern(n, p.data(), j.data()));
        }();
        return to_numpy(std::move(perm));
    });
    m.def(
        "order_amd",
        [](In1<I> Ap, In1<I> Aj, idx_t n, double dense) {
            check_csr(n, 0, Ap, Aj, Aj.shape(0));
            std::vector<order::vid> perm;
            {
                nb::gil_scoped_release release;
                auto g = order::symmetric_pattern<I>(n, Ap.data(), Aj.data());
                perm = order::Amd::run(g, dense);
            }
            return to_numpy(std::move(perm));
        },
        nb::arg("Ap"), nb::arg("Aj"), nb::arg("n"), nb::arg("dense") = 10.0);
    m.def(
        "order_nd",
        [](In1<I> Ap, In1<I> Aj, idx_t n, idx_t leaf) {
            check_csr(n, 0, Ap, Aj, Aj.shape(0));
            std::vector<order::vid> perm;
            {
                nb::gil_scoped_release release;
                auto g = order::symmetric_pattern<I>(n, Ap.data(), Aj.data());
                perm = order::NestedDissection::run(g, leaf);
            }
            return to_numpy(std::move(perm));
        },
        nb::arg("Ap"), nb::arg("Aj"), nb::arg("n"), nb::arg("leaf") = 256);
    m.def("match_rows", [](In1<I> p, In1<I> j, In1<double> mag, idx_t n) {
        check_csr(n, 0, p, j, mag.shape(0));
        std::vector<double> u, v;
        auto rows = [&] {
            nb::gil_scoped_release release;
            return match_rows(n, p.data(), j.data(), mag.data(), u, v);
        }();
        return nb::make_tuple(to_numpy(std::move(rows)), to_numpy(std::move(u)),
                              to_numpy(std::move(v)));
    });
}

#include "bind_partition.hpp"

template <class I> static void bind_index(nb::module_ &m) {
    bind_order<I>(m);
    bind_partition<I>(m);
    bind_type<double, I>(m);
    bind_type<float, I>(m);
    bind_type<std::complex<double>, I>(m);
    bind_type<std::complex<float>, I>(m);
}

template <class R> static Contraction numpy_contraction(const char *name) {
    const R x = R(1) + std::numeric_limits<R>::epsilon();
    auto z = nb::module_::import_("numpy").attr(name)(std::complex<R>(x, x));
    const R r = nb::cast<R>((z * z).attr("real"));
    return r > 0 ? Contraction::first : r < 0 ? Contraction::second : Contraction::none;
}

NB_MODULE(_core, m) {
    scalar_fma<float> = numpy_contraction<float>("complex64");
    scalar_fma<double> = numpy_contraction<double>("complex128");
    m.doc() = "Compiled kernels for schurilu";
    bind_operators(m);
    bind_parallel(m);
    bind_eigen(m);
    bind_krylov(m);
    bind_block_fgmres(m);
    bind_arms(m);
    bind_block_cg(m);
    bind_factors(m);
    bind_index<std::int32_t>(m);
    bind_index<std::int64_t>(m);
    m.def(
        "ddpq",
        [](In1<idx_t> Ap, In1<idx_t> Aj, In1<double> mag, idx_t n, double tol, bool scan_c) {
            check_csr(n, 0, Ap, Aj, mag.shape(0));
            std::tuple<std::vector<idx_t>, std::vector<idx_t>, idx_t> r;
            {
                nb::gil_scoped_release release;
                r = ddpq(n, Ap.data(), Aj.data(), mag.data(), tol, scan_c);
            }
            return std::make_tuple(to_numpy(std::move(std::get<0>(r))),
                                   to_numpy(std::move(std::get<1>(r))), std::get<2>(r));
        },
        nb::arg("Ap"), nb::arg("Aj"), nb::arg("mag"), nb::arg("n"), nb::arg("tol"),
        nb::arg("scan_c") = false);
}
