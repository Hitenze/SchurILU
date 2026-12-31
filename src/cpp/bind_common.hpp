#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <memory>
#include <tuple>

#include "common.hpp"

namespace nb = nanobind;
using namespace schurilu;

template <class T> using In1 = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using InBlock = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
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

template <bool Canonical = false, class I>
static void check_csr(idx_t n, idx_t nB, const In1<I> &Ap, const In1<I> &Aj, size_t nval,
                      idx_t cols = -1) {
    if (n < 0 || nB < 0 || nB > n) throw nb::value_error("invalid n or nB");
    if (cols < 0) cols = n;
    if (Ap.shape(0) != size_t(n) + 1) throw nb::value_error("indptr must have length n + 1");
    if (Aj.shape(0) != nval) throw nb::value_error("indices and data lengths differ");
    const I *p = Ap.data();
    if (p[0] != 0) throw nb::value_error("indptr must start at 0");
    I decreasing = 0;
    for (idx_t i = 0; i < n; ++i)
        decreasing |= I(p[i + 1] < p[i]);
    if (decreasing) throw nb::value_error("indptr must be non-decreasing");
    if (size_t(p[n]) > nval) throw nb::value_error("indptr exceeds data length");
    const I *j = Aj.data();
    if constexpr (Canonical) {
        for (idx_t i = 0; i < n; ++i) {
            idx_t previous = -1;
            for (idx_t k = p[i]; k < p[i + 1]; ++k) {
                if (j[k] < 0 || j[k] >= cols) throw nb::value_error("column index out of range");
                if (j[k] <= previous) throw nb::value_error("factorization requires canonical CSR rows");
                previous = j[k];
            }
        }
    } else {
        const I last = I(std::min<idx_t>(cols - 1, std::numeric_limits<I>::max()));
        I invalid = 0;
        for (idx_t k = 0; k < idx_t(p[n]); ++k)
            invalid |= I(j[k] < 0) | I(j[k] > last);
        if (invalid) throw nb::value_error("column index out of range");
    }
}

void bind_arms(nb::module_ &m);
void bind_block_cg(nb::module_ &m);
void bind_eigen(nb::module_ &m);
void bind_krylov(nb::module_ &m);
void bind_block_fgmres(nb::module_ &m);
void bind_factors(nb::module_ &m);
void bind_operators(nb::module_ &m);
void bind_parallel(nb::module_ &m);
