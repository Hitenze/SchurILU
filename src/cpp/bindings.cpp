// nanobind bindings for the schurilu C++ kernels (module schurilu._core).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <memory>
#include <tuple>

#include "ilu.hpp"
#include "iluc.hpp"
#include "order.hpp"
#include "ddpq.hpp"

namespace nb = nanobind;
using namespace schurilu;

template <class T> using In1 = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T> using Out1 = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

template <class V> static Out1<typename V::value_type> to_numpy(V &&v) {
    using E = typename V::value_type;
    auto *heap = new V(std::move(v));
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<V *>(p); });
    size_t shape[1] = {heap->size()};
    return Out1<E>(heap->data(), 1, shape, owner);
}

template <class T>
static auto factor_to_tuple(Factor<T> &&F) {
    return std::make_tuple(to_numpy(std::move(F.L.ptr)), to_numpy(std::move(F.L.idx)),
                           to_numpy(std::move(F.L.val)), to_numpy(std::move(F.U.ptr)),
                           to_numpy(std::move(F.U.idx)), to_numpy(std::move(F.U.val)),
                           to_numpy(std::move(F.S.ptr)), to_numpy(std::move(F.S.idx)),
                           to_numpy(std::move(F.S.val)), to_numpy(std::move(F.D)),
                           F.npiv, F.first);
}

template <class I>
static void check_csr(idx_t n, idx_t nB, const In1<I> &Ap, const In1<I> &Aj, size_t nval) {
    if (n < 0 || nB < 0 || nB > n) throw nb::value_error("invalid n or nB");
    if (Ap.shape(0) != size_t(n + 1)) throw nb::value_error("indptr must have length n + 1");
    if (Aj.shape(0) != nval) throw nb::value_error("indices and data lengths differ");
    const I *p = Ap.data();
    if (p[0] != 0) throw nb::value_error("indptr must start at 0");
    for (idx_t i = 0; i < n; ++i)
        if (p[i + 1] < p[i]) throw nb::value_error("indptr must be non-decreasing");
    if (size_t(p[n]) > nval) throw nb::value_error("indptr exceeds data length");
    const I *j = Aj.data();
    for (idx_t k = 0; k < idx_t(p[n]); ++k)
        if (j[k] < 0 || j[k] >= n) throw nb::value_error("column index out of range");
}

template <class T, class I> static void bind_type(nb::module_ &m) {
    m.def("ilu0",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, bool modified) {
              check_csr(n, nB, Ap, Aj, Aa.shape(0));
              std::unique_ptr<Factor<T>> F;
              {
                  nb::gil_scoped_release release;
                  F = std::make_unique<Factor<T>>(
                      ilu0<T, I>(n, nB, Ap.data(), Aj.data(), Aa.data(), modified));
              }
              return factor_to_tuple(std::move(*F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("modified"));
    m.def("iluk",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, idx_t lb, idx_t lef,
             idx_t ls, bool modified) {
              check_csr(n, nB, Ap, Aj, Aa.shape(0));
              std::unique_ptr<Factor<T>> F;
              {
                  nb::gil_scoped_release release;
                  F = std::make_unique<Factor<T>>(iluk<T, I>(
                      n, nB, Ap.data(), Aj.data(), Aa.data(), lb, lef, ls, modified));
              }
              return factor_to_tuple(std::move(*F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("lfilb"), nb::arg("lfilef"), nb::arg("lfils"),
          nb::arg("modified"));
    m.def("ilut",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, idx_t nB, double db, double def,
             double ds, idx_t lb, idx_t lef, idx_t ls, bool modified, bool drop_fill) {
              check_csr(n, nB, Ap, Aj, Aa.shape(0));
              std::unique_ptr<Factor<T>> F;
              {
                  nb::gil_scoped_release release;
                  F = std::make_unique<Factor<T>>(ilut<T, I>(n, nB, Ap.data(), Aj.data(),
                                                             Aa.data(), db, def, ds, lb,
                                                             lef, ls, modified, drop_fill));
              }
              return factor_to_tuple(std::move(*F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("nB"), nb::arg("drolb"), nb::arg("drolef"), nb::arg("drols"),
          nb::arg("lfilb"), nb::arg("lfilef"), nb::arg("lfils"), nb::arg("modified"),
          nb::arg("drop_fill") = true);
    m.def("iluc",
          [](In1<I> Ap, In1<I> Aj, In1<T> Aa, idx_t n, double droptol, idx_t lfil,
             int drop) {
              check_csr(n, n, Ap, Aj, Aa.shape(0));
              if (drop < -1 || drop > 4) throw nb::value_error("invalid iluc drop rule");
              std::unique_ptr<Factor<T>> F;
              {
                  nb::gil_scoped_release release;
                  F = std::make_unique<Factor<T>>(
                      iluc<T, I>(n, Ap.data(), Aj.data(), Aa.data(), droptol, lfil, drop));
              }
              return factor_to_tuple(std::move(*F));
          },
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("n"),
          nb::arg("droptol"), nb::arg("lfil"), nb::arg("drop") = 0);
    m.def("lu_solve",
          [](In1<I> Lp, In1<I> Lj, In1<T> La, In1<I> Up, In1<I> Uj, In1<T> Ua, In1<T> D,
             In1<T> b, idx_t m_, bool restrict_cols) {
              const idx_t n = idx_t(b.shape(0));
              if (m_ < 0 || m_ > n || Lp.shape(0) < size_t(m_ + 1) ||
                  Up.shape(0) < size_t(m_ + 1) || D.shape(0) < size_t(m_))
                  throw nb::value_error("inconsistent factor sizes");
              // Validate the index ranges used by the solve.
              for (idx_t i = 0; i < m_; ++i) {
                  if (Lp.data()[i + 1] < Lp.data()[i] || Up.data()[i + 1] < Up.data()[i])
                      throw nb::value_error("indptr must be non-decreasing");
              }
              if (m_ > 0 && (size_t(Lp.data()[m_]) > Lj.shape(0) ||
                             size_t(Lp.data()[m_]) > La.shape(0) ||
                             size_t(Up.data()[m_]) > Uj.shape(0) ||
                             size_t(Up.data()[m_]) > Ua.shape(0)))
                  throw nb::value_error("indptr exceeds factor storage");
              for (idx_t k = Lp.data()[0]; m_ > 0 && k < idx_t(Lp.data()[m_]); ++k)
                  if (Lj.data()[k] < 0 || Lj.data()[k] >= n)
                      throw nb::value_error("column index out of range");
              for (idx_t k = Up.data()[0]; m_ > 0 && k < idx_t(Up.data()[m_]); ++k)
                  if (Uj.data()[k] < 0 || Uj.data()[k] >= n)
                      throw nb::value_error("column index out of range");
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
}

template <class I> static void bind_order(nb::module_ &m) {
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

NB_MODULE(_core, m) {
    m.doc() = "Compiled ILU kernels for schurilu";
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
