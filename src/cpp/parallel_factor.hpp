#pragma once

#include "ilu.hpp"
#include "levels.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

namespace schurilu {

// Storage for rows computed on several threads. Each thread carves its rows out of its
// own block, taken from a shared list under a lock once per block, so rows cost no
// allocation of their own, threads never write to the same cache lines, and the
// storage is freed block by block.
template <class T> class RowPool {
    struct Block {
        std::unique_ptr<idx_t[]> col;
        std::unique_ptr<T[]> val;
        explicit Block(idx_t size) : col(new idx_t[size]), val(new T[size]) {}
    };
    struct Local {
        std::uint64_t pool = 0;
        idx_t *col = nullptr;
        T *val = nullptr;
        idx_t left = 0;
    };
    static std::uint64_t next_id() {
        static std::atomic<std::uint64_t> counter{0};
        return counter.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    static inline thread_local Local local;

    const std::uint64_t id = next_id();
    std::mutex lock;
    std::vector<std::unique_ptr<Block>> blocks;

public:
    // Space for `count` entries: col[0, count) and val[0, count).
    std::pair<idx_t *, T *> take(idx_t count) {
        if (!count) return {nullptr, nullptr};
        Local &mine = local;
        if (mine.pool != id || mine.left < count) {
            const idx_t size = std::max<idx_t>(idx_t(1) << 16, count);
            std::lock_guard<std::mutex> guard(lock);
            blocks.push_back(std::make_unique<Block>(size));
            mine = {id, blocks.back()->col.get(), blocks.back()->val.get(), size};
        }
        auto out = std::make_pair(mine.col, mine.val);
        mine.col += count;
        mine.val += count;
        mine.left -= count;
        return out;
    }
};

template <class T> struct ParallelRows : RowSummary<T> {
    struct Row {
        idx_t *col = nullptr;  // columns, then the U levels (ILU(k)) after level_start
        T *val = nullptr;
        idx_t size = 0, split = 0, level_start = 0;
        bool replaced = false;
    };

    std::vector<Row> rows;
    std::vector<T> D;
    bool levels;
    RowPool<T> pool;

    ParallelRows(idx_t n, bool levels) : rows(n), D(n), levels(levels) {}

    UpperRow<T> upper_row(idx_t i) const {
        const auto &r = rows[i];
        idx_t count = r.size - r.split;
        if (!count) return {};
        return {r.col + r.split, r.val + r.split, levels ? r.col + r.size : nullptr, count};
    }

    void reserve(idx_t i, idx_t l, idx_t u) {
        auto &r = rows[i];
        r.split = l;
        r.level_start = l + u;
        r.size = 0;
        // The level array needs u more column slots; their values are unused.
        auto [col, val] = pool.take(l + u + (levels ? u : 0));
        r.col = col;
        r.val = val;
    }

    void lower(idx_t i, idx_t j, T v) {
        auto &r = rows[i];
        r.col[r.size] = j;
        r.val[r.size++] = v;
    }
    void upper(idx_t i, idx_t j, T v, idx_t level = -1) {
        auto &r = rows[i];
        if (level >= 0) r.col[r.level_start + r.size - r.split] = level;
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
            const idx_t count = r.size - r.split;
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
                std::copy_n(r.col + first, end - first, a.idx.data() + a.ptr[j]);
                std::copy_n(r.val + first, end - first, a.val.data() + a.ptr[j]);
            };
            copy(f.L, i, 0, r.split);
            if (i < nB) copy(f.U, i, r.split, r.size);
            else copy(f.S, i - nB, r.split, r.size);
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

// A level schedule with fewer than 32 rows per level on average spends more time
// waiting at the level barriers than it gains; such factorizations run serially.
inline bool narrow(const Levels &levels, idx_t n) {
    return 32 * (idx_t(levels.ptr.size()) - 1) > n;
}

template <class T>
Factor<T> parallel_ilu0(Executor exec, const FactorSchedule &levels, idx_t n, idx_t nB,
                        const idx_t *p, const idx_t *j, const T *a, bool modified) {
    constexpr idx_t grain = 512;
    if (levels.max_width() <= grain || exec.threads() == 1)
        return ilu0(n, nB, p, j, a, modified);
    Factor<T> f(n, nB, 0);
    FixedRows<T> out(f, n, nB, p, j);
    out.size_for(nB, modified, false);
    const TypicalSize<T> typical(a, idx_t(p[n]));
    factor_by_level(exec, levels, grain, [=] { return FixedWork<false, T>(n, typical); },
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
    if ((!levels.domains && (levels.max_width() <= 16 || narrow(levels, n))) || exec.threads() == 1)
        return iluk(n, nB, p, j, a, b, ef, s, modified);
    ParallelRows<T> out(n, true);
    out.size_for(nB, modified, true);
    const TypicalSize<T> typical(a, idx_t(p[n]));
    factor_by_level(exec, levels, 16, [=] { return FixedWork<true, T>(n, typical); },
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
    if ((!levels.domains && (levels.max_width() <= 8 || narrow(levels, n))) || exec.threads() == 1)
        return ilut(n, nB, p, j, a, db, def, ds, b, ef, s, modified,
                    drop_fill, drop_row, l2, coefficient);
    ParallelRows<T> out(n, false);
    std::vector<T> sums(modified ? nB : 0);
    const TypicalSize<T> typical(a, idx_t(p[n]));
    factor_by_level(exec, levels, 8,
                    [=] { return ThresholdWork<T>(n, nB, drop_row && coefficient, typical); },
                    [&](idx_t i, auto &work) {
                        work.factor(i, n, nB, p, j, a, db, def, ds, b, ef, s, modified,
                                    drop_fill, drop_row, l2, sums, out);
                    });
    return out.assemble(exec, nB);
}

} // namespace schurilu
