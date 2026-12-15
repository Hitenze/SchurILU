#pragma once

#include "krylov.hpp"

namespace schurilu::krylov {

template <class T> struct SchurBasis {
    std::vector<T> H, Q;
    idx_t rank = 0;
};

template <class T> struct ArnoldiResult {
    std::vector<T> V, H;
    idx_t rank, steps, failed_at;
};

template <class T, class Project>
ArnoldiResult<T> arnoldi(const Action<T> &A, const T *start, idx_t n, idx_t target,
                         idx_t keep, double tol, double orthtol, idx_t limit,
                         idx_t max_cycles, Project project) {
    using R = real_t<T>;
    const idx_t m = std::min({target + 10, n, limit});
    std::vector<T> V((m + 1) * n), H((m + 1) * m);
    std::copy_n(start, n, V.data());
    idx_t steps = 0, carried = 0;
    auto schur = [&](idx_t j, idx_t rank) {
        std::vector<T> matrix(j * j);
        for (idx_t i = 0; i < j; ++i)
            std::copy_n(H.data() + i * m, j, matrix.data() + i * j);
        return project(std::move(matrix), j, rank);
    };
    auto combine = [&](idx_t j, const SchurBasis<T> &s) {
        std::vector<T> Y(s.rank * n);
        for (idx_t i = 0; i < s.rank; ++i)
            for (idx_t k = 0; k < j; ++k)
                axpy(Y.data() + i * n, s.Q[k * s.rank + i], V.data() + k * n, n);
        return Y;
    };
    auto residual = [&](idx_t j, const SchurBasis<T> &s) {
        std::vector<T> b(s.rank);
        for (idx_t k = 0; k < j; ++k)
            axpy(b.data(), H[j * m + k], s.Q.data() + k * s.rank, s.rank);
        return b;
    };
    auto finish = [&](idx_t j, bool failed = false) -> ArnoldiResult<T> {
        auto s = j && keep ? schur(j, keep) : SchurBasis<T>{};
        return {combine(j, s), std::move(s.H), s.rank, steps, failed ? j : -1};
    };
    for (idx_t cycle = 1;; ++cycle) {
        for (idx_t i = carried; i < m; ++i) {
            T *w = V.data() + (i + 1) * n;
            A(V.data() + i * n, w);
            ++steps;
            double before = length(w, n);
            if (!std::isfinite(before)) return finish(i, true);
            double t;
            do {
                for (idx_t k = 0; k <= i; ++k) {
                    const T *v = V.data() + k * n;
                    T h = dot(v, w, n);
                    H[k * m + i] += h;
                    if (!finite(H[k * m + i])) return finish(i, true);
                    axpy(w, -h, v, n);
                }
                t = length(w, n);
                if (!std::isfinite(t)) return finish(i, true);
                if (t < orthtol || t >= before / std::sqrt(2.0)) break;
                before = t;
            } while (true);
            idx_t j = i + 1;
            H[j * m + i] = T(R(t));
            if (t <= orthtol || steps == limit) return finish(j);
            for (idx_t r = 0; r < n; ++r) w[r] /= R(t);
            if ((j % 10 == 0 && j >= target) || j == m) {
                auto s = schur(j, target);
                auto b = residual(j, s);
                if (length(b.data(), s.rank) <= tol) {
                    if (target == keep) return {combine(j, s), std::move(s.H), s.rank, steps, -1};
                    return finish(j);
                }
            }
        }
        if (m == n || cycle == max_cycles) return finish(m);

        // Keep whole real Schur blocks. The trailing Arnoldi vector becomes
        // the first new vector and couples to the retained basis through b.
        auto s = schur(m, std::min((m + target) / 2, m - 2));
        carried = s.rank;
        if (!carried || carried >= m) return finish(m);
        auto Y = combine(m, s);
        auto b = residual(m, s);
        std::copy(Y.begin(), Y.end(), V.begin());
        std::copy_n(V.data() + m * n, n, V.data() + carried * n);
        std::fill(H.begin(), H.end(), T(0));
        for (idx_t i = 0; i < carried; ++i)
            std::copy_n(s.H.data() + i * carried, carried, H.data() + i * m);
        std::copy(b.begin(), b.end(), H.begin() + carried * m);
    }
}

} // namespace schurilu::krylov
