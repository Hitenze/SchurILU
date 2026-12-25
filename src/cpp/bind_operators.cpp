#include "bind_operators.hpp"
#include "arms_solve.hpp"
#include "gemslr.hpp"
#include <nanobind/stl/string.h>
#include <mutex>

namespace {

nb::tuple fields(nb::handle obj, size_t size) {
    auto t = nb::cast<nb::tuple>(obj, false);
    if (t.size() != size) throw nb::value_error("invalid operator descriptor");
    return t;
}

template <class T> const T *array(nb::handle obj, idx_t n) {
    auto a = nb::cast<In1<T>>(obj, false);
    if (a.shape(0) != size_t(n)) throw nb::value_error("incorrect array length");
    return a.data();
}

const idx_t *permutation(nb::handle obj, idx_t n) {
    if (obj.is_none()) return nullptr;
    auto p = array<idx_t>(obj, n);
    std::vector<bool> seen(n);
    for (idx_t i = 0; i < n; ++i) {
        if (p[i] < 0 || p[i] >= n || seen[p[i]]) throw nb::value_error("invalid permutation");
        seen[p[i]] = true;
    }
    return p;
}

template <class T> Csr<T> csr(nb::handle obj, idx_t rows, idx_t cols, Executor exec) {
    auto t = fields(obj, 3);
    auto p = nb::cast<In1<idx_t>>(t[0], false);
    auto j = nb::cast<In1<idx_t>>(t[1], false);
    auto a = nb::cast<In1<T>>(t[2], false);
    check_csr(rows, 0, p, j, a.shape(0), cols);
    return {rows, p.data(), j.data(), a.data(), exec};
}

template <class T> Triangles<T> triangles(nb::handle obj, idx_t n, Executor exec) {
    auto t = fields(obj, 5);
    auto k = nb::cast<idx_t>(t[1]);
    if (k < 0 || k > n) throw nb::value_error("invalid nB");
    auto d = nb::cast<In1<T>>(t[4], false);
    if (d.shape(0) < size_t(k)) throw nb::value_error("diagonal too short");
    return {n, k, csr<T>(t[2], n, n, exec), csr<T>(t[3], n, n, exec), d.data()};
}

template <class T, class I>
Action<T> product(nb::tuple t, idx_t rows, idx_t cols, Executor exec, In1<I> p) {
    auto j = nb::cast<In1<I>>(t[1], false);
    auto a = nb::cast<In1<T>>(t[2], false);
    check_csr(rows, 0, p, j, a.shape(0), cols);
    return Csr<T, I>{rows, p.data(), j.data(), a.data(), exec};
}

template <class T> void bind_apply(nb::module_ &m) {
    m.def("materialize", [](nb::tuple op, In1<T> v) {
        idx_t n = v.shape(0);
        auto fn = parse_action<T>(op, n);
        std::vector<T> columns(n * n), e(n);
        {
            nb::gil_scoped_release release;
            for (idx_t i = 0; i < n; ++i) {
                e[i] = 1;
                fn(e.data(), columns.data() + i * n);
                e[i] = 0;
            }
        }
        return to_numpy(std::move(columns));
    }, nb::arg("op"), nb::arg("v").noconvert());

    using Columns = nb::ndarray<const T, nb::f_contig, nb::device::cpu>;
    m.def("apply", [](nb::tuple op, Columns b) {
        if (b.ndim() != 1 && b.ndim() != 2) throw nb::value_error("expected a vector or matrix");
        const size_t n = b.shape(0);
        auto fn = parse_action<T>(op, n);
        std::vector<T> x(b.size());
        {
            nb::gil_scoped_release release;
            for (size_t i = 0; i < x.size(); i += n) fn(b.data() + i, x.data() + i);
        }
        return to_numpy(std::move(x));
    }, nb::arg("op"), nb::arg("b").noconvert());

    m.def("apply_block", [](nb::tuple op, InBlock<T> b) {
        const idx_t n = b.shape(0), w = b.shape(1);
        auto fn = parse_action<T>(op, n);
        std::vector<T> x(b.size());
        if (w) {
            nb::gil_scoped_release release;
            fn(b.data(), x.data(), w);
        }
        return to_numpy(std::move(x));
    }, nb::arg("op"), nb::arg("b").noconvert());
}

} // namespace

template <class T>
Action<T> parse_product(nb::handle desc, idx_t rows, idx_t cols, Executor exec) {
    auto t = nb::cast<nb::tuple>(desc, false);
    if (t.size() != 2 || nb::cast<std::string>(t[0]) != "csr") {
        if (cols >= 0) throw nb::value_error("expected a CSR product");
        return parse_action<T>(desc, rows);
    }
    if (cols < 0) cols = rows;
    auto args = fields(t[1], 3);
    In1<std::int32_t> p;
    if (nb::try_cast(args[0], p, false))
        return product<T>(args, rows, cols, exec, p);
    return product<T>(args, rows, cols, exec, nb::cast<In1<idx_t>>(args[0], false));
}

template Action<double> parse_product<double>(nb::handle, idx_t, idx_t, Executor);
template Action<float> parse_product<float>(nb::handle, idx_t, idx_t, Executor);
template Action<std::complex<double>> parse_product<std::complex<double>>(nb::handle, idx_t, idx_t, Executor);
template Action<std::complex<float>> parse_product<std::complex<float>>(nb::handle, idx_t, idx_t, Executor);

// Nested levels are read in a loop so that deep hierarchies need no deep stack.
template <class T> Action<T> parse_chain(nb::handle desc, idx_t n, Executor exec) {
    std::vector<Stage<T>> stages;
    nb::object cur = nb::borrow(desc);
    for (;;) {
        auto t = nb::cast<nb::tuple>(cur, false);
        if (t.size() == 0) throw nb::value_error("empty operator descriptor");
        auto tag = nb::cast<std::string>(t[0]);
        if (tag == "parallel") {
            fields(t, 3);
            exec = nb::cast<Executor>(t[1]);
            cur = t[2];
        } else if (tag == "schur") {
            fields(t, 5);
            auto f = triangles<T>(t[1], n, exec);
            idx_t k = f.k;
            if (k == n) throw nb::value_error("empty Schur complement");
            stages.push_back(schur_stage(f, csr<T>(t[2], n - k, k, exec),
                                         csr<T>(t[3], k, n - k, exec), false));
            cur = t[4], n -= k;
        } else if (tag == "arms" || tag == "armsc") {
            fields(t, 6);
            idx_t k = nb::cast<idx_t>(t[1]);
            if (k <= 0 || k >= n) throw nb::value_error("invalid ARMS block size");
            auto f = triangles<T>(t[2], k, exec);
            if (f.k != k) throw nb::value_error("invalid ARMS factors");
            stages.push_back(schur_stage(f, csr<T>(t[3], n - k, k, exec),
                                         csr<T>(t[4], k, n - k, exec), tag == "arms"));
            cur = t[5], n -= k;
        } else if (tag == "scaled_order") {
            fields(t, 6);
            auto d1 = t[3].is_none() ? nullptr : array<double>(t[3], n);
            auto d2 = t[4].is_none() ? nullptr : array<double>(t[4], n);
            stages.push_back(
                scale_stage<T>(n, permutation(t[1], n), permutation(t[2], n), d1, d2, exec));
            cur = t[5];
        } else if (tag == "permute") {
            fields(t, 4);
            stages.push_back(order_stage<T>(n, permutation(t[1], n), permutation(t[2], n), exec));
            cur = t[3];
        } else {
            break;
        }
    }
    return chain(std::move(stages), parse_action<T>(cur, n, exec));
}

template <class T> Action<T> parse_action(nb::handle desc, idx_t n, Executor exec) {
    auto t = nb::cast<nb::tuple>(desc, false);
    if (t.size() == 0) throw nb::value_error("empty operator descriptor");
    auto tag = nb::cast<std::string>(t[0]);
    if (tag == "parallel") {
        fields(t, 3);
        return parse_action<T>(t[2], n, nb::cast<Executor>(t[1]));
    }
    if (tag == "identity")
        return [n](const T *x, T *y, idx_t w) { std::copy_n(x, n * w, y); };
    if (tag == "csr") return csr<T>(fields(t, 2)[1], n, n, exec);
    if (tag == "dense") {
        auto a = array<T>(fields(t, 2)[1], n * n);
        return [a, n](const T *x, T *y, idx_t w) { dense_multiply(a, n, x, y, w); };
    }
    if (tag == "fsai") {
        auto L = csr<T>(fields(t, 2)[1], n, n, exec);
        if (exec) {
            // The conjugate transpose is built on the first apply that runs on
            // more than one thread; one thread uses the serial scatter. Both give
            // each entry the same sum, in the same order.
            struct Adjoint {
                std::once_flag once;
                CsrBuilder<T> H;
                explicit Adjoint(idx_t n) : H(n) {}
            };
            auto adjoint = std::make_shared<Adjoint>(n);
            return [L, n, adjoint, tmp = std::vector<T>()](const T *x, T *y, idx_t w) mutable {
                if (L.exec.threads() == 1) {
                    normal_multiply(n, L.ptr, L.col, L.val, x, y, w);
                    return;
                }
                std::call_once(adjoint->once, [&] {
                    auto &H = adjoint->H;
                    for (idx_t j = 0; j < L.ptr[n]; ++j) ++H.ptr[L.col[j] + 1];
                    std::partial_sum(H.ptr.begin(), H.ptr.end(), H.ptr.begin());
                    H.idx.resize(L.ptr[n]);
                    H.val.resize(L.ptr[n]);
                    auto offset = H.ptr;
                    for (idx_t i = 0; i < n; ++i) {
                        for (idx_t j = L.ptr[i]; j < L.ptr[i + 1]; ++j) {
                            const idx_t dst = offset[L.col[j]]++;
                            H.idx[dst] = i;
                            H.val[dst] = conjv(L.val[j]);
                        }
                    }
                });
                tmp.resize(n * w);
                L(x, tmp.data(), w);
                const auto &H = adjoint->H;
                Csr<T> A{L.rows, H.ptr.data(), H.idx.data(), H.val.data(), L.exec};
                A(tmp.data(), y, w);
            };
        }
        return [L, n](const T *x, T *y, idx_t w) {
            normal_multiply(n, L.ptr, L.col, L.val, x, y, w);
        };
    }
    if (tag == "ilu") return triangles<T>(t, n, exec);
    if (tag == "schur" || tag == "arms" || tag == "armsc" || tag == "scaled_order" ||
        tag == "permute")
        return parse_chain<T>(desc, n, exec);
    if (tag == "gemslr" || tag == "schur_error") {
        fields(t, 7);
        const idx_t k = nb::cast<idx_t>(t[1]);
        if (k < 0 || (tag == "gemslr" && k > n)) throw nb::value_error("invalid interior size");
        const idx_t nc = tag == "gemslr" ? n - k : n;
        auto E = csr<T>(t[3], nc, k, exec);
        auto F = csr<T>(t[4], k, nc, exec);
        auto B = parse_action<T>(t[2], k, exec);
        auto next = parse_action<T>(t[5], nc, exec);
        if (tag == "schur_error")
            return schur_error(std::move(B), E, F, std::move(next), csr<T>(t[6], nc, nc, exec));
        auto c = fields(t[6], 4);
        auto r = nb::cast<idx_t>(c[0]);
        if (r < 0 || r > nc) throw nb::value_error("invalid GeMSLR rank");
        Correction<T> correction(nc, r, array<T>(c[1], nc * r), array<T>(c[2], r * r),
                                 nb::cast<real_t<T>>(c[3]), exec);
        return gemslr_level(std::move(B), E, F, std::move(next), std::move(correction));
    }
    if (tag == "callback") {
        if (exec) throw nb::type_error("parallel plans require native operators");
        if (t.size() < 2) throw nb::value_error("invalid operator descriptor");
        // Without block_fn the callable gets one vector at a time.
        nb::handle fn = t[1], block_fn;
        if (t.size() > 2 && !t[2].is_none()) block_fn = t[2];
        return [fn, block_fn, n](const T *x, T *y, idx_t w) {
            nb::gil_scoped_acquire acquire;
            if (w > 1 && block_fn) {
                auto result = block_fn(to_numpy(std::vector<T>(x, x + n * w)), w);
                std::copy_n(array<T>(result, n * w), n * w, y);
                return;
            }
            std::vector<std::vector<T>> columns(w, std::vector<T>(n));
            for (idx_t i = 0; i < n; ++i)
                for (idx_t j = 0; j < w; ++j) columns[j][i] = x[i * w + j];
            for (auto &column : columns) {
                auto result = fn(to_numpy(std::move(column)));
                const T *r = array<T>(result, n);
                column.assign(r, r + n); // the callable may reuse its output array
            }
            for (idx_t i = 0; i < n; ++i)
                for (idx_t j = 0; j < w; ++j) y[i * w + j] = columns[j][i];
        };
    }
    throw nb::value_error("unknown operator type");
}

void bind_operators(nb::module_ &m) {
    bind_apply<double>(m);
    bind_apply<float>(m);
    bind_apply<std::complex<double>>(m);
    bind_apply<std::complex<float>>(m);
}
