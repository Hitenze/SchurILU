// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

#pragma once

#include "operators.hpp"

namespace schurilu {

template <class T> void arms_down(Stage<T> &s, const T *x, T *y, idx_t w) {
    const idx_t k = s.f.k * w;
    std::copy_n(x, k, y);
    s.f.forward(y, w);
    std::copy_n(y, k, s.z.data());
    s.f.backward(s.z.data(), w);
    std::copy_n(x + k, s.E.rows * w, s.rhs.data());
    s.E.subtract(s.z.data(), s.rhs.data(), w);
}

template <class T> void arms_up(Stage<T> &s, T *y, idx_t w) {
    const idx_t k = s.f.k * w;
    s.F(y + k, s.z.data(), w);
    s.f.forward(s.z.data(), w);
    for (idx_t i = 0; i < k; ++i) y[i] -= s.z[i];
    s.f.backward(y, w);
}

} // namespace schurilu
