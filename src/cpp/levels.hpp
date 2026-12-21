#pragma once

#include "execution.hpp"
#include "order.hpp"
#include <atomic>
#include <memory>
#include <thread>

namespace schurilu {

struct Levels {
    std::vector<idx_t> ptr, order;
    idx_t block;
    std::vector<idx_t> pred_ptr, pred;

    explicit Levels(const std::vector<idx_t> &level, idx_t block = 1)
        : order(level.size()), block(block) {
        idx_t count = level.empty() ? 0 : *std::max_element(level.begin(), level.end()) + 1;
        ptr.resize(count + 1);
        for (idx_t l : level) ++ptr[l + 1];
        std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
        auto offset = ptr;
        for (idx_t i = 0; i < idx_t(level.size()); ++i) order[offset[level[i]]++] = i;
    }

    idx_t max_width() const {
        idx_t width = 0;
        for (size_t l = 1; l < ptr.size(); ++l) width = std::max(width, ptr[l] - ptr[l - 1]);
        return width * block;
    }

    template <bool Forward, class F> void visit(idx_t g, const F &row) const {
        if (block == 1) return row(g);
        const idx_t first = g * block;
        if constexpr (Forward) {
            for (idx_t i = first; i < first + block; ++i) row(i);
        } else {
            for (idx_t i = first + block; i > first; --i) row(i - 1);
        }
    }

    template <bool Forward, class F> void tasks(Executor exec, idx_t threads, const F &run) const {
        struct Flag { std::atomic<bool> ready{false}; };
        const idx_t count = order.size();
        std::vector<Flag> done(count);
        std::atomic<idx_t> next{0};
        std::atomic<bool> cancelled{false};
        const idx_t workers = std::min(threads, count / (idx_t(ptr.size()) - 1));
        exec.ranges(workers, 1, [&](idx_t worker, idx_t) {
            try {
                while (!cancelled.load(std::memory_order_relaxed)) {
                    // Claim in topological order so every predecessor already has a worker.
                    idx_t j = next.fetch_add(1, std::memory_order_relaxed);
                    if (j >= count) return;
                    idx_t g = order[j], t = Forward ? g : count - 1 - g;
                    for (idx_t k = pred_ptr[t]; k < pred_ptr[t + 1]; ++k) {
                        unsigned spins = 0;
                        while (!done[pred[k]].ready.load(std::memory_order_acquire)) {
                            if (++spins == 512) {
                                if (cancelled.load(std::memory_order_relaxed)) return;
                                std::this_thread::yield();
                                spins = 0;
                            }
                        }
                    }
                    run(worker, g);
                    done[g].ready.store(true, std::memory_order_release);
                }
            } catch (...) {
                cancelled.store(true, std::memory_order_relaxed);
                throw;
            }
        });
    }

    template <class F> void each(const F &f) const {
        for (size_t l = 1; l < ptr.size(); ++l)
            f(order.data() + ptr[l - 1], ptr[l] - ptr[l - 1]);
    }
};

inline Levels multicolor(const order::Graph &g) {
    std::vector<idx_t> colors(g.n), used(g.n, -1);
    for (idx_t i = 0; i < g.n; ++i) {
        for (idx_t k = g.ptr[i]; k < g.ptr[i + 1] && g.adj[k] < i; ++k)
            used[colors[g.adj[k]]] = i;
        while (used[colors[i]] == i) ++colors[i];
    }
    return Levels(colors);
}

// Pack adjacent dependency chains into contiguous tasks. Edges between tasks set the levels.
inline idx_t chain_block(idx_t n, const idx_t *p, const idx_t *col, bool lower) {
    if (n < 4096) return 1;
    idx_t size = 1;
    const idx_t limit = n >= 32768 ? 4096 : 256;
    for (; size <= limit; ++size) {
        idx_t i = lower ? size : n - 1 - size;
        idx_t prev = lower ? i - 1 : i + 1;
        idx_t j = p[i];
        while (j < p[i + 1] && col[j] != prev) ++j;
        if (j == p[i + 1]) break;
    }
    if (size < 16 || size > limit || n % size) return 1;
    if (size >= 256 && n >= 32768) {
        for (idx_t part = std::min<idx_t>(128, size / 6); part >= 32; --part)
            if (size % part == 0) return part;
        return 1;
    }
    while (size <= 128 && n % (2 * size) == 0) size *= 2;
    return size;
}

inline Levels wavefront(idx_t n, idx_t nB, const idx_t *p, const idx_t *col,
                        bool lower, bool triangular) {
    const idx_t block = n == nB ? chain_block(n, p, col, lower) : 1;
    const idx_t groups = n / block;
    std::vector<idx_t> height(groups), pred_ptr, pred, seen;
    if (block > 1 && n >= 32768) {
        pred_ptr.resize(groups + 1);
        seen.resize(groups, -1);
    }
    for (idx_t r = 0; r < groups; ++r) {
        const idx_t g = lower ? r : groups - 1 - r;
        for (idx_t i = g * block; i < (g + 1) * block; ++i) {
            for (idx_t j = p[i]; j < p[i + 1]; ++j) {
                const idx_t c = col[j];
                if (!triangular && c >= std::min(i, nB)) break;
                if (c >= nB) continue;
                if (lower ? c >= i : c <= i)
                    throw std::invalid_argument("expected strictly triangular factors");
                const idx_t dep = block == 1 ? c : c / block;
                if (dep == g) continue;
                height[g] = std::max(height[g], height[dep] + 1);
                if (!seen.empty() && seen[dep] != g) {
                    seen[dep] = g;
                    pred.push_back(dep);
                }
            }
        }
        if (!seen.empty()) pred_ptr[r + 1] = pred.size();
    }
    Levels levels(height, block);
    if (!pred.empty() && levels.ptr.size() > 8 && groups >= 3 * idx_t(levels.ptr.size() - 1)) {
        levels.pred_ptr = std::move(pred_ptr);
        levels.pred = std::move(pred);
    }
    return levels;
}

struct Sweep {
    Levels levels;
    idx_t grain;
};

inline std::shared_ptr<const Sweep> triangular_sweep(
    idx_t n, const idx_t *p, const idx_t *col, bool lower) {
    if (!n) return {};
    auto levels = wavefront(n, n, p, col, lower, true);
    const idx_t work = std::max<idx_t>(128, 2 * Executor::grain(1 + p[n] / n));
    const idx_t grain = std::max<idx_t>(1, work / levels.block);
    if (levels.pred.empty()) {
        idx_t wide = 0;
        levels.each([&](const idx_t *groups, idx_t count) {
            if (count <= grain) return;
            for (idx_t j = 0; j < count; ++j) {
                const idx_t i = groups[j] * levels.block;
                wide += levels.block + p[i + levels.block] - p[i];
            }
        });
        if (wide <= (n + p[n]) / 3) return {};
    }
    return std::make_shared<Sweep>(Sweep{std::move(levels), grain});
}

// Elimination tree of the union of the lower pattern and the transposed upper pattern.
inline std::vector<idx_t> elimination_tree(idx_t n, const idx_t *lp, const idx_t *lj,
                                           const idx_t *up, const idx_t *uj) {
    std::vector<idx_t> offset(n + 1);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t k = up[i]; k < up[i + 1]; ++k)
            if (uj[k] > i && uj[k] < n) ++offset[uj[k] + 1];
    std::partial_sum(offset.begin(), offset.end(), offset.begin());
    std::vector<idx_t> incoming(offset.back()), next(offset);
    for (idx_t i = 0; i < n; ++i)
        for (idx_t k = up[i]; k < up[i + 1]; ++k)
            if (uj[k] > i && uj[k] < n) incoming[next[uj[k]]++] = i;

    std::vector<idx_t> parent(n, -1), ancestor(n, -1);
    for (idx_t i = 0; i < n; ++i) {
        auto link = [&](idx_t j) {
            while (j >= 0 && j < i) {
                idx_t prev = ancestor[j];
                ancestor[j] = i;
                if (prev < 0) parent[j] = i;
                j = prev;
            }
        };
        for (idx_t k = lp[i]; k < lp[i + 1]; ++k) link(lj[k]);
        for (idx_t k = offset[i]; k < offset[i + 1]; ++k) link(incoming[k]);
    }
    return parent;
}

// Rows of the separator (the elimination-tree nodes above the subdomains), split into
// chains: a node with exactly one separator child continues that child's chain, any
// other node starts a chain. A chain needs only its own earlier rows and the chains
// below it, so the chains of one height are independent. Rows of a chain are kept in
// ascending order, which is a topological order of the tree.
struct SeparatorChains {
    std::vector<idx_t> rows, chain_ptr, height_ptr;
};

inline SeparatorChains separator_chains(const std::vector<idx_t> &parent,
                                        const std::vector<unsigned char> &in_separator) {
    const idx_t n = parent.size();
    std::vector<idx_t> children(n, 0), only(n, -1), chain(n, -1), height_of;
    for (idx_t i = 0; i < n; ++i) {
        const idx_t p = parent[i];
        if (in_separator[i] && p >= 0 && in_separator[p]) {
            ++children[p];
            only[p] = i;
        }
    }
    std::vector<idx_t> top(n, 0);  // height of the tallest separator chain below a node
    for (idx_t i = 0; i < n; ++i) {
        if (!in_separator[i]) continue;
        if (children[i] == 1) {
            chain[i] = chain[only[i]];
        } else {
            chain[i] = height_of.size();
            height_of.push_back(top[i]);
        }
        const idx_t p = parent[i];
        if (p >= 0 && in_separator[p])
            top[p] = std::max(top[p], height_of[chain[i]] + 1);
    }
    const idx_t chains = height_of.size();
    SeparatorChains out;
    // Order chains by (height, first row) and rows by (chain, row).
    std::vector<idx_t> by_height(chains);
    std::iota(by_height.begin(), by_height.end(), 0);
    std::stable_sort(by_height.begin(), by_height.end(),
                     [&](idx_t a, idx_t b) { return height_of[a] < height_of[b]; });
    std::vector<idx_t> rank(chains), count(chains, 0);
    for (idx_t k = 0; k < chains; ++k) rank[by_height[k]] = k;
    for (idx_t i = 0; i < n; ++i)
        if (in_separator[i]) ++count[rank[chain[i]]];
    out.chain_ptr.assign(chains + 1, 0);
    for (idx_t k = 0; k < chains; ++k) out.chain_ptr[k + 1] = out.chain_ptr[k] + count[k];
    out.rows.resize(out.chain_ptr.back());
    auto next = out.chain_ptr;
    for (idx_t i = 0; i < n; ++i)
        if (in_separator[i]) out.rows[next[rank[chain[i]]]++] = i;
    out.height_ptr.push_back(0);
    for (idx_t k = 0; k < chains; ++k)
        if (k + 1 == chains || height_of[by_height[k + 1]] != height_of[by_height[k]])
            out.height_ptr.push_back(k + 1);
    if (!chains) out.height_ptr.assign(1, 0);
    return out;
}

// Group disjoint subtrees. Group zero is the separator, processed last on a forward sweep,
// chain by chain (see SeparatorChains).
struct Subdomains : Levels {
    SeparatorChains separator;
    Subdomains(const std::vector<idx_t> &group, SeparatorChains separator)
        : Levels(group), separator(std::move(separator)) {}
};

inline std::shared_ptr<const Subdomains> subdomains(const std::vector<idx_t> &parent) {
    const idx_t n = parent.size();
    if (n < 4096) return {};
    std::vector<idx_t> size(n, 1);
    for (idx_t i = 0; i < n; ++i)
        if (parent[i] >= 0) size[parent[i]] += size[i];
    // Subtrees of at most `limit` rows are packed into groups; larger ones form the separator.
    auto build = [&](idx_t limit) -> std::shared_ptr<const Subdomains> {
        std::vector<idx_t> group(n);
        idx_t groups = 0, used = limit, separator = 0;
        std::vector<unsigned char> in_separator(n, 0);
        for (idx_t i = n - 1; i >= 0; --i) {
            if (size[i] > limit) {
                ++separator;
                in_separator[i] = 1;
            } else if (parent[i] >= 0 && group[parent[i]]) {
                group[i] = group[parent[i]];
            } else {
                if (used + size[i] > limit) {
                    ++groups;
                    used = 0;
                }
                group[i] = groups;
                used += size[i];
            }
        }
        if (!separator && groups < 3) return {};
        auto chains = separator_chains(parent, in_separator);
        // The separator runs chain by chain, so what matters is its longest path (the
        // longest chain of each height, summed) and how many independent pieces there
        // are at the bottom (subdomain groups and the chains of height zero).
        idx_t path = 0;
        for (size_t h = 1; h < chains.height_ptr.size(); ++h) {
            idx_t longest = 0;
            for (idx_t c = chains.height_ptr[h - 1]; c < chains.height_ptr[h]; ++c)
                longest = std::max(longest, chains.chain_ptr[c + 1] - chains.chain_ptr[c]);
            path += longest;
        }
        const idx_t bottom = groups + (chains.height_ptr.size() > 1 ? chains.height_ptr[1] : 0);
        if (path > n / 3 || bottom < 3) return {};
        return std::make_shared<Subdomains>(group, std::move(chains));
    };
    if (auto d = build(std::clamp<idx_t>(n / 16, 512, 4096))) return d;
    // A forest of a few large trees (for example independent diagonal blocks in their
    // natural order): give each tree to one task.
    idx_t roots = 0, largest = 0;
    for (idx_t i = 0; i < n; ++i)
        if (parent[i] < 0) {
            ++roots;
            largest = std::max(largest, size[i]);
        }
    if (roots >= 3 && largest <= n / 3) return build(largest);
    return {};
}

struct FactorSchedule : Levels {
    std::shared_ptr<const Subdomains> domains;
    FactorSchedule(Levels levels, std::shared_ptr<const Subdomains> domains)
        : Levels(std::move(levels)), domains(std::move(domains)) {}
};

inline FactorSchedule factor_levels(idx_t n, idx_t nB, const idx_t *p, const idx_t *col, bool fill) {
    if (!fill) return {wavefront(n, nB, p, col, true, false), {}};
    auto parent = elimination_tree(nB, p, col, p, col);
    std::vector<idx_t> height(n);
    for (idx_t i = 0; i < nB; ++i) {
        idx_t j = parent[i];
        if (j >= 0) height[j] = std::max(height[j], height[i] + 1);
    }
    if (nB > 0 && nB < n) {
        idx_t last = *std::max_element(height.begin(), height.begin() + nB) + 1;
        std::fill(height.begin() + nB, height.end(), last);
    }
    return {Levels(height), subdomains(parent)};
}

template <class F, class W>
void factor_by_level(Executor exec, const FactorSchedule &levels, idx_t grain, F make_work, W factor) {
    using Work = decltype(make_work());
    const idx_t threads = exec.threads();
    std::vector<std::unique_ptr<Work>> work(threads);
    auto chunks = [&](idx_t count, idx_t step, const auto &run) {
        const idx_t groups = std::min(threads, (count + step - 1) / step);
        exec.rows(groups, 1, [&](idx_t g) {
            if (!work[g]) work[g] = std::make_unique<Work>(make_work());
            const idx_t end = count * (g + 1) / groups;
            for (idx_t j = count * g / groups; j < end; ++j)
                run(j, *work[g]);
        });
    };
    if (levels.domains) {
        const auto &d = *levels.domains;
        auto block = [&](idx_t i, Work &w) {
            for (idx_t k = d.ptr[i]; k < d.ptr[i + 1]; ++k) factor(d.order[k], w);
        };
        chunks(d.ptr.size() - 2, 1, [&](idx_t i, Work &w) { block(i + 1, w); });
        // Separator: chains of one height in parallel, heights in order.
        const auto &sep = d.separator;
        for (size_t h = 1; h < sep.height_ptr.size(); ++h) {
            const idx_t first = sep.height_ptr[h - 1];
            chunks(sep.height_ptr[h] - first, 1, [&](idx_t c, Work &w) {
                for (idx_t k = sep.chain_ptr[first + c]; k < sep.chain_ptr[first + c + 1]; ++k)
                    factor(sep.rows[k], w);
            });
        }
        const idx_t nB = d.order.size();
        chunks(levels.order.size() - nB, grain, [&](idx_t i, Work &w) { factor(nB + i, w); });
        return;
    }
    if (!levels.pred.empty()) {
        levels.tasks<true>(exec, threads, [&](idx_t worker, idx_t g) {
            auto &w = work[worker];
            if (!w) w = std::make_unique<Work>(make_work());
            levels.visit<true>(g, [&](idx_t i) { factor(i, *w); });
        });
        return;
    }
    levels.each([&](const idx_t *order, idx_t count) {
        chunks(count, std::max<idx_t>(1, grain / levels.block), [&](idx_t i, Work &w) {
            levels.visit<true>(order[i], [&](idx_t j) { factor(j, w); });
        });
    });
}

} // namespace schurilu
