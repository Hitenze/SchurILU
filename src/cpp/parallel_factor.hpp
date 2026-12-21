#pragma once

#include "ilu.hpp"
#include "levels.hpp"

namespace schurilu {

template <class T> struct ParallelRows : RowSummary<T> {
    struct Row {
        std::vector<idx_t> col;
        std::vector<T> val;
        idx_t split = 0, level_start = 0;
        bool replaced = false;
    };

    std::vector<Row> rows;
    std::vector<T> D;
    bool levels;

    ParallelRows(idx_t n, bool levels) : rows(n), D(n), levels(levels) {}

    UpperRow<T> upper_row(idx_t i) const {
        const auto &r = rows[i];
        idx_t count = idx_t(r.val.size()) - r.split;
        if (!count) return {};
        return {r.col.data() + r.split, r.val.data() + r.split,
                levels ? r.col.data() + r.val.size() : nullptr, count};
    }

    void reserve(idx_t i, idx_t l, idx_t u) {
        auto &r = rows[i];
        r.split = l;
        r.level_start = l + u;
        r.col.resize(l + u + (levels ? u : 0));
        r.val.reserve(l + u);
    }

    void lower(idx_t i, idx_t j, T v) {
        auto &r = rows[i];
        r.col[r.val.size()] = j;
        r.val.push_back(v);
    }
    void upper(idx_t i, idx_t j, T v, idx_t level = -1) {
        auto &r = rows[i];
        if (level >= 0) r.col[r.level_start + r.val.size() - r.split] = level;
        lower(i, j, v);
    }
    void schur(idx_t i, idx_t j, T v) { lower(i, j, v); }
    void pivot(idx_t i, bool replaced) { rows[i].replaced = replaced; }
    void finish(idx_t, idx_t) {}

    Factor<T> assemble(Executor exec, idx_t nB) {
        const idx_t n = rows.size();
        Factor<T> f(n, nB, 0);
        f.D.swap(D);
        for (idx_t i = 0; i < n; ++i) {
            auto &r = rows[i];
            f.L.ptr[i + 1] = f.L.ptr[i] + r.split;
            f.U.ptr[i + 1] = f.U.ptr[i];
            const idx_t count = idx_t(r.val.size()) - r.split;
            if (i < nB) f.U.ptr[i + 1] += count;
            else f.S.ptr[i - nB + 1] = f.S.ptr[i - nB] + count;
            f.note_pivot(r.replaced, i);
        }
        for (auto *a : {&f.L, &f.U, &f.S}) {
            a->idx.resize(a->ptr.back());
            a->val.resize(a->ptr.back());
        }
        exec.rows(n, 256, [&](idx_t i) {
            const auto &r = rows[i];
            auto copy = [&](CsrBuilder<T> &a, idx_t j, idx_t first, idx_t end) {
                if (first == end) return;
                std::copy_n(r.col.data() + first, end - first, a.idx.data() + a.ptr[j]);
                std::copy_n(r.val.data() + first, end - first, a.val.data() + a.ptr[j]);
            };
            copy(f.L, i, 0, r.split);
            if (i < nB) copy(f.U, i, r.split, r.val.size());
            else copy(f.S, i - nB, r.split, r.val.size());
        });
        return f;
    }
};

template <class T> struct FixedRows : RowSummary<T> {
    Factor<T> &f;
    std::vector<T> &D;
    std::vector<idx_t> left, right;
    std::vector<unsigned char> replaced;

    FixedRows(Factor<T> &f, idx_t n, idx_t nB, const idx_t *ptr, const idx_t *col)
        : f(f), D(f.D), left(n), right(n), replaced(nB) {
        for (idx_t i = 0; i < n; ++i) {
            const idx_t split = std::min(i, nB);
            idx_t k = ptr[i];
            while (k < ptr[i + 1] && col[k] < split) ++k;
            left[i] = f.L.ptr[i];
            f.L.ptr[i + 1] = left[i] + k - ptr[i];
            f.U.ptr[i + 1] = f.U.ptr[i];
            if (i < nB) {
                right[i] = f.U.ptr[i];
                f.U.ptr[i + 1] += ptr[i + 1] - k - (k < ptr[i + 1] && col[k] == i);
            } else {
                right[i] = f.S.ptr[i - nB];
                bool diagonal = k < ptr[i + 1] && std::binary_search(col + k, col + ptr[i + 1], i);
                f.S.ptr[i - nB + 1] = right[i] + ptr[i + 1] - k + !diagonal;
            }
        }
        for (auto *a : {&f.L, &f.U, &f.S}) {
            a->idx.resize(a->ptr.back());
            a->val.resize(a->ptr.back());
        }
    }

    UpperRow<T> upper_row(idx_t i) const {
        const idx_t start = f.U.ptr[i], count = f.U.ptr[i + 1] - start;
        if (!count) return {};
        return {f.U.idx.data() + start, f.U.val.data() + start, nullptr, count};
    }

    void reserve(idx_t, idx_t, idx_t) {}
    void lower(idx_t i, idx_t j, T v) {
        f.L.idx[left[i]] = j;
        f.L.val[left[i]++] = v;
    }
    void upper(idx_t i, idx_t j, T v, idx_t) {
        f.U.idx[right[i]] = j;
        f.U.val[right[i]++] = v;
    }
    void schur(idx_t i, idx_t j, T v) {
        f.S.idx[right[i]] = j;
        f.S.val[right[i]++] = v;
    }
    void pivot(idx_t i, bool flag) { replaced[i] = flag; }
    void finish(idx_t, idx_t) {}
};

template <class T>
Factor<T> parallel_ilu0(Executor exec, const FactorSchedule &levels, idx_t n, idx_t nB,
                        const idx_t *p, const idx_t *j, const T *a, bool modified) {
    constexpr idx_t grain = 512;
    if (levels.max_width() <= grain || exec.threads() == 1)
        return ilu0(n, nB, p, j, a, modified);
    Factor<T> f(n, nB, 0);
    FixedRows<T> out(f, n, nB, p, j);
    out.size_for(nB, modified, false);
    factor_by_level(exec, levels, grain, [=] { return FixedWork<false, T>(n); },
                    [&](idx_t i, auto &work) {
                        work.factor(i, nB, p, j, a, 0, 0, 0, modified, out);
                    });
    for (idx_t i = 0; i < nB; ++i) f.note_pivot(out.replaced[i], i);
    return f;
}

template <class T>
Factor<T> parallel_iluk(Executor exec, const FactorSchedule &levels, idx_t n, idx_t nB,
                        const idx_t *p, const idx_t *j, const T *a,
                        idx_t b, idx_t ef, idx_t s, bool modified) {
    if ((!levels.domains && levels.max_width() <= 16) || exec.threads() == 1)
        return iluk(n, nB, p, j, a, b, ef, s, modified);
    ParallelRows<T> out(n, true);
    out.size_for(nB, modified, true);
    factor_by_level(exec, levels, 16, [=] { return FixedWork<true, T>(n); },
                    [&](idx_t i, auto &work) {
                        work.factor(i, nB, p, j, a, b, ef, s, modified, out);
                    });
    return out.assemble(exec, nB);
}

template <class T>
Factor<T> parallel_ilut(Executor exec, const FactorSchedule &levels, idx_t n, idx_t nB,
                        const idx_t *p, const idx_t *j, const T *a, double db, double def,
                        double ds, idx_t b, idx_t ef, idx_t s, bool modified, bool drop_fill,
                        bool drop_row, bool l2, bool coefficient) {
    if ((!levels.domains && levels.max_width() <= 8) || exec.threads() == 1)
        return ilut(n, nB, p, j, a, db, def, ds, b, ef, s, modified,
                    drop_fill, drop_row, l2, coefficient);
    ParallelRows<T> out(n, false);
    std::vector<T> sums(modified ? nB : 0);
    factor_by_level(exec, levels, 8,
                    [=] { return ThresholdWork<T>(n, nB, drop_row && coefficient); },
                    [&](idx_t i, auto &work) {
                        work.factor(i, n, nB, p, j, a, db, def, ds, b, ef, s, modified,
                                    drop_fill, drop_row, l2, sums, out);
                    });
    return out.assemble(exec, nB);
}

} // namespace schurilu
