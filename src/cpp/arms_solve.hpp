// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "operators.hpp"

namespace schurilu {

template <class T>
Action<T> arms_level(Triangles<T> f, Csr<T> E, Csr<T> F, Action<T> inner) {
    return [f, E, F, inner = std::move(inner), rhs = std::vector<T>(E.rows),
            z = std::vector<T>(f.k)](const T *x, T *y) mutable {
        std::copy_n(x, f.k, y);
        f.forward(y);
        std::copy_n(y, f.k, z.data());
        f.backward(z.data());
        std::copy_n(x + f.k, E.rows, rhs.data());
        E(z.data(), rhs.data(), true);
        inner(rhs.data(), y + f.k);
        F(y + f.k, z.data());
        f.forward(z.data());
        for (idx_t i = 0; i < f.k; ++i) y[i] -= z[i];
        f.backward(y);
    };
}

} // namespace schurilu
