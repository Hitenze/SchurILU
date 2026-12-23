// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "operators.hpp"

namespace schurilu {

template <class T> void arms_down(Stage<T> &s, const T *x, T *y) {
    const idx_t k = s.f.k;
    std::copy_n(x, k, y);
    s.f.forward(y);
    std::copy_n(y, k, s.z.data());
    s.f.backward(s.z.data());
    std::copy_n(x + k, s.E.rows, s.rhs.data());
    s.E(s.z.data(), s.rhs.data(), true);
}

template <class T> void arms_up(Stage<T> &s, T *y) {
    const idx_t k = s.f.k;
    s.F(y + k, s.z.data());
    s.f.forward(s.z.data());
    for (idx_t i = 0; i < k; ++i) y[i] -= s.z[i];
    s.f.backward(y);
}

} // namespace schurilu
