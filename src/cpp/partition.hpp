//   G. Karypis, V. Kumar, "A fast and high quality multilevel scheme for
//   partitioning irregular graphs", SIAM J. Sci. Comput. 20(1), 1998.
//   G. Karypis, V. Kumar, "Multilevel k-way partitioning scheme for irregular
//   graphs", J. Parallel Distrib. Comput. 48(1), 1998.
//   C. Fiduccia, R. Mattheyses, "A linear-time heuristic for improving network
//   partitions", DAC 1982.
// Refinement and parameter choices reference METIS 5 (Apache-2.0, https://github.com/KarypisLab/METIS).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "order.hpp"

namespace schurilu {
namespace part {

using order::vid;

// Parallel loop used by the deterministic steps (contraction, induced subgraphs) on the
// calling thread. Set it with UsePar around a call; worker threads see none, so nothing
// nests. The random steps (matching, initial bisection, refinement) always run serially
// in the same order, so the partition is the same with or without it.
inline const order::Par*& current_par() {
    static thread_local const order::Par* par = nullptr;
    return par;
}

struct UsePar {
    const order::Par* saved;
    explicit UsePar(const order::Par* par) : saved(current_par()) { current_par() = par; }
    ~UsePar() { current_par() = saved; }
    UsePar(const UsePar&) = delete;
    UsePar& operator=(const UsePar&) = delete;
};

class Rng {
  public:
    explicit Rng(std::uint64_t seed) : s_(seed ^ 0x6A09E667F3BCC909ULL) {}
    std::uint64_t next() {
        std::uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    vid below(vid n) {
        return n <= 1 ? 0 : static_cast<vid>(next() % static_cast<std::uint64_t>(n));
    }
    template <class It> void shuffle(It first, It last) {
        auto n = last - first;
        for (auto i = n - 1; i > 0; --i) std::swap(first[i], first[below(i + 1)]);
    }
    template <class It> void perturb(It first, It last, vid nswaps) {
        const vid n = static_cast<vid>(last - first);
        if (n < 2) return;
        for (vid t = 0; t < nswaps; ++t) std::swap(first[below(n)], first[below(n)]);
    }

  private:
    std::uint64_t s_;
};

struct WGraph {
    vid n = 0;
    std::vector<vid> ptr{0}, adj, ew, vw;
    vid tvw = 0;
    vid deg(vid v) const { return ptr[v + 1] - ptr[v]; }
};

inline WGraph unit_weights(const order::Graph& g) {
    WGraph w;
    w.n = g.n;
    w.ptr = g.ptr;
    w.adj = g.adj;
    w.ew.assign(g.adj.size(), 1);
    w.vw.assign(static_cast<size_t>(g.n), 1);
    w.tvw = g.n;
    return w;
}

inline WGraph induced(const WGraph& g, const std::vector<vid>& verts, std::vector<vid>& loc) {
    // All vertices in their own order: the subgraph is g itself.
    if (static_cast<vid>(verts.size()) == g.n) {
        vid i = 0;
        while (i < g.n && verts[i] == i) ++i;
        if (i == g.n) return g;
    }
    WGraph s;
    s.n = static_cast<vid>(verts.size());
    for (vid i = 0; i < s.n; ++i) loc[verts[i]] = i;
    s.ptr.assign(s.n + 1, 0);
    s.vw.resize(s.n);
    s.tvw = 0;
    const order::Par* par = current_par();
    const vid pieces = par && s.n >= 16384 ? par->pieces(s.n, 4096) : 1;
    if (pieces == 1) {
        for (vid i = 0; i < s.n; ++i) {
            vid v = verts[i];
            s.vw[i] = g.vw[v];
            s.tvw += g.vw[v];
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                vid u = loc[g.adj[e]];
                if (u >= 0) {
                    s.adj.push_back(u);
                    s.ew.push_back(g.ew[e]);
                }
            }
            s.ptr[i + 1] = static_cast<vid>(s.adj.size());
        }
    } else {
        // Two passes over contiguous ranges: count each row, then fill it at its final
        // place. Rows and their order are the serial ones.
        par->run(pieces, [&](vid t) {
            for (vid i = s.n * t / pieces; i < s.n * (t + 1) / pieces; ++i) {
                const vid v = verts[i];
                s.vw[i] = g.vw[v];
                vid cnt = 0;
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) cnt += loc[g.adj[e]] >= 0;
                s.ptr[i + 1] = cnt;
            }
        });
        for (vid i = 0; i < s.n; ++i) {
            s.tvw += s.vw[i];
            s.ptr[i + 1] += s.ptr[i];
        }
        s.adj.resize(static_cast<size_t>(s.ptr[s.n]));
        s.ew.resize(static_cast<size_t>(s.ptr[s.n]));
        par->run(pieces, [&](vid t) {
            for (vid i = s.n * t / pieces; i < s.n * (t + 1) / pieces; ++i) {
                const vid v = verts[i];
                vid q = s.ptr[i];
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                    const vid u = loc[g.adj[e]];
                    if (u >= 0) {
                        s.adj[q] = u;
                        s.ew[q] = g.ew[e];
                        ++q;
                    }
                }
            }
        });
    }
    for (vid v : verts) loc[v] = -1;
    return s;
}

inline vid edge_cut(const WGraph& g, const std::vector<vid>& where) {
    vid cut = 0;
    for (vid v = 0; v < g.n; ++v)
        for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e)
            if (where[g.adj[e]] != where[v]) cut += g.ew[e];
    return cut / 2;
}

class MaxHeap {
  public:
    explicit MaxHeap(vid n = 0) : pos_(static_cast<size_t>(n), -1) {}
    void reset(vid n) {
        h_.clear();
        pos_.assign(static_cast<size_t>(n), -1);
    }
    bool empty() const { return h_.empty(); }
    bool contains(vid v) const { return pos_[v] >= 0; }
    void clear() {
        for (const E& e : h_) pos_[e.v] = -1;
        h_.clear();
    }
    void insert(vid v, vid key) {
        pos_[v] = static_cast<vid>(h_.size());
        h_.push_back({key, v});
        up(h_.size() - 1);
    }
    void update(vid v, vid key) {
        size_t i = static_cast<size_t>(pos_[v]);
        vid old = h_[i].key;
        h_[i].key = key;
        if (key > old) up(i);
        else if (key < old) down(i);
    }
    void remove(vid v) {
        size_t i = static_cast<size_t>(pos_[v]);
        pos_[v] = -1;
        if (i + 1 == h_.size()) {
            h_.pop_back();
            return;
        }
        h_[i] = h_.back();
        h_.pop_back();
        pos_[h_[i].v] = static_cast<vid>(i);
        up(i);
        down(static_cast<size_t>(pos_[h_[i].v]));
    }
    vid top() const { return h_[0].v; }
    vid top_key() const { return h_[0].key; }
    vid pop() {
        vid v = h_[0].v;
        remove(v);
        return v;
    }

  private:
    struct E {
        vid key, v;
    };
    std::vector<E> h_;
    std::vector<vid> pos_;
    void place(size_t i, const E& e) {
        h_[i] = e;
        pos_[e.v] = static_cast<vid>(i);
    }
    void up(size_t i) {
        E e = h_[i];
        while (i > 0) {
            size_t p = (i - 1) / 2;
            if (h_[p].key >= e.key) break;
            place(i, h_[p]);
            i = p;
        }
        place(i, e);
    }
    void down(size_t i) {
        E e = h_[i];
        size_t n = h_.size();
        for (;;) {
            size_t c = 2 * i + 1;
            if (c >= n) break;
            if (c + 1 < n && h_[c + 1].key > h_[c].key) ++c;
            if (h_[c].key <= e.key) break;
            place(i, h_[c]);
            i = c;
        }
        place(i, e);
    }
};

struct Options {
    double ufactor = 30.0;
    vid niter = 10;
    vid ncuts = 1;
    std::uint64_t seed = 0;
    bool contig = false;
};

struct Hierarchy {
    std::vector<WGraph> coarse;
    std::vector<std::vector<vid>> cmap;
    const WGraph& level(const WGraph& fine, size_t l) const { return l == 0 ? fine : coarse[l - 1]; }
    size_t nlevels() const { return coarse.size() + 1; }
};

namespace detail {

constexpr vid kUnmatched = -1;

inline void two_hop(const WGraph& g, const std::vector<vid>& order, std::vector<vid>& match,
                    vid& nunmatched, vid maxdeg) {
    const vid n = g.n;
    std::vector<vid> cptr(static_cast<size_t>(n) + 1, 0);
    for (vid v = 0; v < n; ++v)
        if (match[v] == kUnmatched && g.deg(v) < maxdeg)
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) ++cptr[g.adj[e] + 1];
    for (vid v = 0; v < n; ++v) cptr[v + 1] += cptr[v];
    std::vector<vid> rows(static_cast<size_t>(cptr[n]));
    std::vector<vid> fill(cptr.begin(), cptr.end() - 1);
    for (vid v : order)
        if (match[v] == kUnmatched && g.deg(v) < maxdeg)
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) rows[fill[g.adj[e]]++] = v;
    for (vid hub : order) {
        vid lo = cptr[hub], hi = cptr[hub + 1] - 1;
        while (lo < hi) {
            while (lo < hi && match[rows[lo]] != kUnmatched) ++lo;
            while (lo < hi && match[rows[hi]] != kUnmatched) --hi;
            if (lo >= hi) break;
            vid a = rows[lo], b = rows[hi];
            match[a] = b;
            match[b] = a;
            nunmatched -= 2;
            ++lo;
            --hi;
        }
    }
}

inline void heavy_edge_matching(const WGraph& g, vid maxvw, Rng& rng, std::vector<vid>& match,
                                bool random_match = false) {
    const vid n = g.n;
    match.assign(static_cast<size_t>(n), kUnmatched);
    std::vector<vid> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), vid(0));
    rng.perturb(perm.begin(), perm.end(), n / 8);
    vid cap = std::max<vid>(1, 4 * (static_cast<vid>(g.adj.size()) / std::max<vid>(n, 1)));
    std::vector<vid> key(static_cast<size_t>(n));
    std::vector<vid> cnt(static_cast<size_t>(cap) + 2, 0);
    for (vid v = 0; v < n; ++v) {
        vid b = static_cast<vid>(std::sqrt(static_cast<double>(1 + g.deg(v))));
        key[v] = std::min(b, cap);
        ++cnt[key[v] + 1];
    }
    for (vid b = 0; b <= cap; ++b) cnt[b + 1] += cnt[b];
    std::vector<vid> order(static_cast<size_t>(n));
    for (vid v : perm) order[cnt[key[v]]++] = v;

    vid nunmatched = 0, last = 0;
    for (vid pi = 0; pi < n; ++pi) {
        const vid v = order[pi];
        if (match[v] != kUnmatched) continue;
        vid best = -1;
        bool keep_for_2hop = false;
        if (g.vw[v] < maxvw) {
            if (g.deg(v) == 0) {
                last = std::max(pi, last) + 1;
                for (; last < n; ++last)
                    if (match[order[last]] == kUnmatched) {
                        best = order[last];
                        break;
                    }
            } else {
                vid bestw = -1;
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                    vid u = g.adj[e];
                    if (match[u] != kUnmatched || g.vw[v] + g.vw[u] > maxvw) continue;
                    if (random_match) {
                        best = u;
                        break;
                    }
                    vid w = g.ew[e];
                    if (w > bestw || (w == bestw && (g.vw[u] < g.vw[best] ||
                                                     (g.vw[u] == g.vw[best] &&
                                                      g.deg(u) < g.deg(best))))) {
                        best = u;
                        bestw = w;
                    }
                }
                if (best < 0 && 2 * g.vw[v] < maxvw) keep_for_2hop = true;
            }
        }
        if (best >= 0) {
            match[v] = best;
            match[best] = v;
        } else if (keep_for_2hop) {
            ++nunmatched;
        } else {
            match[v] = v;
        }
    }
    if (nunmatched > n / 10) {
        two_hop(g, order, match, nunmatched, 2);
        if (nunmatched > 3 * n / 20) two_hop(g, order, match, nunmatched, 3);
        if (nunmatched > n / 5) two_hop(g, order, match, nunmatched, n + 1);
    }
    for (vid v = 0; v < n; ++v)
        if (match[v] == kUnmatched) match[v] = v;
}

inline WGraph contract(const WGraph& g, const std::vector<vid>& match, std::vector<vid>& cmap) {
    const vid n = g.n;
    cmap.assign(static_cast<size_t>(n), -1);
    vid cn = 0;
    for (vid v = 0; v < n; ++v)
        if (v <= match[v]) cmap[v] = cmap[match[v]] = cn++;
    WGraph c;
    c.n = cn;
    c.tvw = g.tvw;
    c.ptr.assign(static_cast<size_t>(cn) + 1, 0);
    c.vw.assign(static_cast<size_t>(cn), 0);
    const order::Par* par = current_par();
    const vid pieces = par && cn >= 16384 ? par->pieces(cn, 4096) : 1;
    // Builds the coarse rows [first, last) into adj/ew; ptr gets each row's end relative
    // to the start of the piece. Within a row, neighbours keep their first-seen order and
    // their weights are added in the order the fine edges are met. A short row finds its
    // entries by a linear scan; a long one uses a slot array, made once per piece on first
    // use. Both give the same row.
    auto rows = [&](const std::vector<vid>& rep, vid first, vid last, std::vector<vid>& adj,
                    std::vector<vid>& ew) {
        std::vector<vid> slot;
        for (vid cv = first; cv < last; ++cv) {
            const vid v = rep[cv], u = match[v];
            const vid start = static_cast<vid>(adj.size());
            c.vw[cv] = g.vw[v] + (u != v ? g.vw[u] : 0);
            const vid width = g.deg(v) + (u != v ? g.deg(u) : 0);
            const bool scan = width <= 32;
            if (!scan && slot.empty()) slot.assign(static_cast<size_t>(cn), -1);
            for (int t = 0; t < (u != v ? 2 : 1); ++t) {
                const vid w = t == 0 ? v : u;
                for (vid e = g.ptr[w]; e < g.ptr[w + 1]; ++e) {
                    const vid cx = cmap[g.adj[e]];
                    if (cx == cv) continue;
                    vid at = -1;
                    if (scan) {
                        for (vid q = start; q < static_cast<vid>(adj.size()); ++q)
                            if (adj[q] == cx) { at = q; break; }
                    } else if (slot[cx] >= start) {
                        at = slot[cx];
                    }
                    if (at >= 0) {
                        ew[at] += g.ew[e];
                    } else {
                        if (!scan) slot[cx] = static_cast<vid>(adj.size());
                        adj.push_back(cx);
                        ew.push_back(g.ew[e]);
                    }
                }
            }
            c.ptr[cv + 1] = static_cast<vid>(adj.size());
        }
    };
    std::vector<vid> rep(static_cast<size_t>(cn));
    for (vid v = 0; v < n; ++v)
        if (v <= match[v]) rep[cmap[v]] = v;
    if (pieces == 1) {
        c.adj.reserve(g.adj.size() / 2 + 1);
        c.ew.reserve(g.adj.size() / 2 + 1);
        rows(rep, 0, cn, c.adj, c.ew);
        return c;
    }
    std::vector<std::vector<vid>> adj(pieces), ew(pieces);
    par->run(pieces, [&](vid t) {
        const vid first = cn * t / pieces, last = cn * (t + 1) / pieces;
        size_t bound = 0;
        for (vid cv = first; cv < last; ++cv) {
            const vid v = rep[cv], u = match[v];
            bound += static_cast<size_t>(g.deg(v) + (u != v ? g.deg(u) : 0));
        }
        adj[t].reserve(bound);
        ew[t].reserve(bound);
        rows(rep, first, last, adj[t], ew[t]);
    });
    std::vector<vid> offset(pieces + 1, 0);
    for (vid t = 0; t < pieces; ++t) offset[t + 1] = offset[t] + static_cast<vid>(adj[t].size());
    c.adj.resize(static_cast<size_t>(offset[pieces]));
    c.ew.resize(static_cast<size_t>(offset[pieces]));
    par->run(pieces, [&](vid t) {
        for (vid cv = cn * t / pieces; cv < cn * (t + 1) / pieces; ++cv) c.ptr[cv + 1] += offset[t];
        std::copy(adj[t].begin(), adj[t].end(), c.adj.begin() + offset[t]);
        std::copy(ew[t].begin(), ew[t].end(), c.ew.begin() + offset[t]);
    });
    return c;
}

}  // namespace detail

inline Hierarchy coarsen(const WGraph& fine, vid coarsen_to, Rng& rng) {
    Hierarchy H;
    const vid maxvw = std::max<vid>(
        1, static_cast<vid>(1.5 * static_cast<double>(fine.tvw) / static_cast<double>(coarsen_to)));
    std::vector<vid> match;
    const WGraph* cur = &fine;
    bool eqew = true;
    for (size_t e = 1; e < fine.ew.size(); ++e)
        if (fine.ew[e] != fine.ew[0]) {
            eqew = false;
            break;
        }
    while (cur->n > coarsen_to) {
        detail::heavy_edge_matching(*cur, maxvw, rng, match, eqew && cur == &fine);
        std::vector<vid> cmap;
        WGraph c = detail::contract(*cur, match, cmap);
        const vid prev_n = cur->n;
        H.cmap.push_back(std::move(cmap));
        H.coarse.push_back(std::move(c));
        cur = &H.coarse.back();
        if (static_cast<double>(cur->n) >= 0.85 * static_cast<double>(prev_n)) break;
        if (static_cast<vid>(cur->adj.size()) <= cur->n / 2) break;
    }
    return H;
}

namespace detail {

struct TwoWay {
    std::vector<vid> where;
    std::vector<vid> id, ed;
    std::vector<vid> bnd, bpos;
    vid pw[2] = {0, 0};
    vid cut = 0;

    void bnd_insert(vid v) {
        bpos[v] = static_cast<vid>(bnd.size());
        bnd.push_back(v);
    }
    void bnd_remove(vid v) {
        vid i = bpos[v], last = bnd.back();
        bnd[i] = last;
        bpos[last] = i;
        bnd.pop_back();
        bpos[v] = -1;
    }
    static bool is_bnd(const WGraph& g, vid v, vid edv) { return edv > 0 || g.deg(v) == 0; }

    void compute(const WGraph& g) {
        const vid n = g.n;
        id.assign(static_cast<size_t>(n), 0);
        ed.assign(static_cast<size_t>(n), 0);
        bpos.assign(static_cast<size_t>(n), -1);
        bnd.clear();
        pw[0] = pw[1] = 0;
        cut = 0;
        for (vid v = 0; v < n; ++v) {
            pw[where[v]] += g.vw[v];
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                if (where[g.adj[e]] == where[v]) id[v] += g.ew[e];
                else ed[v] += g.ew[e];
            }
            cut += ed[v];
            if (is_bnd(g, v, ed[v])) bnd_insert(v);
        }
        cut /= 2;
    }

    void move(const WGraph& g, vid v, MaxHeap* heaps, const std::vector<char>* locked) {
        const vid from = where[v], to = 1 - from;
        cut -= ed[v] - id[v];
        pw[from] -= g.vw[v];
        pw[to] += g.vw[v];
        where[v] = to;
        std::swap(id[v], ed[v]);
        if (is_bnd(g, v, ed[v])) {
            if (bpos[v] < 0) bnd_insert(v);
        } else if (bpos[v] >= 0) {
            bnd_remove(v);
        }
        for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
            const vid u = g.adj[e];
            const vid w = where[u] == to ? g.ew[e] : -g.ew[e];
            id[u] += w;
            ed[u] -= w;
            const bool b = is_bnd(g, u, ed[u]);
            if (bpos[u] >= 0 && !b) {
                bnd_remove(u);
                if (heaps && heaps[where[u]].contains(u)) heaps[where[u]].remove(u);
            } else if (bpos[u] < 0 && b) {
                bnd_insert(u);
                if (heaps && !(*locked)[u]) {
                    if (heaps[where[u]].contains(u)) heaps[where[u]].update(u, ed[u] - id[u]);
                    else heaps[where[u]].insert(u, ed[u] - id[u]);
                }
            } else if (heaps && heaps[where[u]].contains(u)) {
                heaps[where[u]].update(u, ed[u] - id[u]);
            }
        }
    }
};

inline void fm_refine(const WGraph& g, TwoWay& S, const double tw[2], vid niter, Rng& rng) {
    const vid n = g.n;
    if (n == 0) return;
    MaxHeap heaps[2] = {MaxHeap(n), MaxHeap(n)};
    std::vector<char> locked(static_cast<size_t>(n), 0);
    std::vector<vid> swaps;
    const vid limit = std::min<vid>(std::max<vid>(n / 100, 15), 100);
    const double avgvw = std::min(static_cast<double>(g.tvw) / 20.0,
                                  2.0 * static_cast<double>(g.tvw) / static_cast<double>(n));
    const double origdiff = std::fabs(tw[0] - static_cast<double>(S.pw[0]));
    for (vid pass = 0; pass < niter; ++pass) {
        heaps[0].clear();
        heaps[1].clear();
        swaps.clear();
        const vid initcut = S.cut;
        vid mincut = S.cut, mincut_at = -1;
        double mindiff = std::fabs(tw[0] - static_cast<double>(S.pw[0]));
        std::vector<vid> b = S.bnd;
        rng.shuffle(b.begin(), b.end());
        for (vid v : b) heaps[S.where[v]].insert(v, S.ed[v] - S.id[v]);
        for (vid nswaps = 0; nswaps < n; ++nswaps) {
            const vid from = (tw[0] - S.pw[0] < tw[1] - S.pw[1]) ? 0 : 1;
            if (heaps[from].empty()) break;
            const vid v = heaps[from].pop();
            const vid newcut = S.cut - (S.ed[v] - S.id[v]);
            const double newdiff =
                std::fabs(tw[0] - static_cast<double>(S.pw[0] + (from == 0 ? -g.vw[v] : g.vw[v])));
            if ((newcut < mincut && newdiff <= origdiff + avgvw) ||
                (newcut == mincut && newdiff < mindiff)) {
                mincut = newcut;
                mindiff = newdiff;
                mincut_at = nswaps;
            } else if (nswaps - mincut_at > limit) {
                break;
            }
            locked[v] = 1;
            swaps.push_back(v);
            S.move(g, v, heaps, &locked);
        }
        for (vid i = static_cast<vid>(swaps.size()) - 1; i > mincut_at; --i)
            S.move(g, swaps[i], nullptr, nullptr);
        for (vid v : swaps) locked[v] = 0;
        if (mincut_at < 0 || mincut == initcut) break;
    }
}

inline void balance_2way(const WGraph& g, TwoWay& S, const double tw[2], double ub) {
    const vid n = g.n;
    if (n == 0) return;
    if (S.pw[0] <= ub * tw[0] && S.pw[1] <= ub * tw[1]) return;
    const double gran = 3.0 * static_cast<double>(g.tvw) / static_cast<double>(n);
    if (std::fabs(tw[0] - static_cast<double>(S.pw[0])) < gran) return;
    const vid from = (S.pw[0] - tw[0] > S.pw[1] - tw[1]) ? 0 : 1, to = 1 - from;
    MaxHeap heaps[2] = {MaxHeap(n), MaxHeap(n)};
    std::vector<char> locked(static_cast<size_t>(n), 0);
    for (int round = 0; round < 2; ++round) {
        heaps[0].clear();
        heaps[1].clear();
        if (round == 0) {
            for (vid v : S.bnd)
                if (S.where[v] == from && !locked[v]) heaps[from].insert(v, S.ed[v] - S.id[v]);
        } else {
            for (vid v = 0; v < n; ++v)
                if (S.where[v] == from && !locked[v]) heaps[from].insert(v, S.ed[v] - S.id[v]);
        }
        while (!heaps[from].empty()) {
            const vid v = heaps[from].pop();
            if (static_cast<double>(S.pw[to] + g.vw[v]) > tw[to]) break;
            if (static_cast<double>(S.pw[from]) <= ub * tw[from]) break;
            locked[v] = 1;
            S.move(g, v, heaps, &locked);
            heaps[to].clear();
        }
        if (static_cast<double>(S.pw[from]) <= ub * tw[from]) return;
    }
}

// Counts of untouched vertices in a Fenwick tree, so that the k-th untouched
// vertex is found in O(log n) rather than by a scan.
struct Untouched {
    std::vector<vid> t;
    vid n = 0, top = 1;
    void reset(vid size) {
        n = size;
        t.assign(static_cast<size_t>(n) + 1, 0);
        for (vid i = 1; i <= n; ++i) t[i] = i & -i;
        while (top * 2 <= n) top *= 2;
    }
    void remove(vid v) {
        for (vid i = v + 1; i <= n; i += i & -i) --t[i];
    }
    vid kth(vid k) const {
        vid pos = 0;
        for (vid step = top; step > 0; step /= 2)
            if (pos + step <= n && t[pos + step] <= k) {
                pos += step;
                k -= t[pos];
            }
        return pos;
    }
};

inline std::vector<vid> grow_bisection(const WGraph& g, const double tw[2], double ub,
                                       vid ntries, vid niter, Rng& rng, vid& bestcut) {
    const vid n = g.n;
    std::vector<vid> best;
    bestcut = -1;
    std::vector<char> touched(static_cast<size_t>(n));
    std::vector<vid> queue(static_cast<size_t>(n));
    Untouched pool;
    const double maxw1 = ub * tw[1], minw1 = tw[1] / ub;
    TwoWay S;
    for (vid t = 0; t < ntries; ++t) {
        S.where.assign(static_cast<size_t>(n), 1);
        std::fill(touched.begin(), touched.end(), 0);
        pool.reset(n);
        vid pw0 = 0, pw1 = g.tvw;
        vid first = 0, last = 1, nleft = n - 1;
        queue[0] = rng.below(n);
        touched[queue[0]] = 1;
        pool.remove(queue[0]);
        bool drain = false;
        for (;;) {
            if (first == last) {
                if (nleft == 0 || drain) break;
                const vid i = pool.kth(rng.below(nleft));
                queue[0] = i;
                touched[i] = 1;
                pool.remove(i);
                first = 0;
                last = 1;
                --nleft;
            }
            const vid v = queue[first++];
            if (pw0 > 0 && static_cast<double>(pw1 - g.vw[v]) < minw1) {
                drain = true;
                continue;
            }
            S.where[v] = 0;
            pw0 += g.vw[v];
            pw1 -= g.vw[v];
            if (static_cast<double>(pw1) <= maxw1) break;
            drain = false;
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid u = g.adj[e];
                if (!touched[u]) {
                    touched[u] = 1;
                    pool.remove(u);
                    queue[last++] = u;
                    --nleft;
                }
            }
        }
        if (n >= 2) {
            if (pw1 == 0) S.where[rng.below(n)] = 1;
            if (pw0 == 0) S.where[rng.below(n)] = 0;
        }
        S.compute(g);
        balance_2way(g, S, tw, ub);
        fm_refine(g, S, tw, niter, rng);
        if (bestcut < 0 || S.cut < bestcut) {
            bestcut = S.cut;
            best = S.where;
            if (bestcut == 0) break;
        }
    }
    return best;
}

}  // namespace detail

inline std::vector<vid> bisect(const WGraph& g, double frac0, double ub, const Options& opt,
                               Rng& rng, vid& cut_out) {
    const double tw[2] = {frac0 * static_cast<double>(g.tvw),
                          (1.0 - frac0) * static_cast<double>(g.tvw)};
    std::vector<vid> best;
    vid bestcut = -1;
    double bestbal = 0.0;
    for (vid run = 0; run < std::max<vid>(1, opt.ncuts); ++run) {
        Hierarchy H = coarsen(g, 20, rng);
        const size_t L = H.nlevels();
        const WGraph& cg = H.level(g, L - 1);
        vid c0 = 0;
        detail::TwoWay S;
        S.where = detail::grow_bisection(cg, tw, ub, cg.n <= 20 ? 5 : 7, opt.niter, rng, c0);
        for (size_t l = L - 1;; --l) {
            const WGraph& gl = H.level(g, l);
            S.compute(gl);
            detail::balance_2way(gl, S, tw, ub);
            detail::fm_refine(gl, S, tw, opt.niter, rng);
            if (l == 0) break;
            const std::vector<vid>& cm = H.cmap[l - 1];
            const WGraph& finer = H.level(g, l - 1);
            std::vector<vid> w(static_cast<size_t>(finer.n));
            for (vid v = 0; v < finer.n; ++v) w[v] = S.where[cm[v]];
            S.where.swap(w);
        }
        const double bal = std::max(S.pw[0] / std::max(tw[0], 1e-300), S.pw[1] / std::max(tw[1], 1e-300));
        const double excess = bal - ub;
        if (run == 0 || (excess <= 5e-4 && S.cut < bestcut) || (bestbal > 5e-4 && excess < bestbal)) {
            best = S.where;
            bestcut = S.cut;
            bestbal = std::max(0.0, excess);
        }
        if (bestcut == 0) break;
    }
    cut_out = bestcut;
    return best;
}

namespace detail {

inline void recursive_bisection(const WGraph& g, vid nparts, const double* tp,
                                const std::vector<vid>& label, vid first, double ub,
                                const Options& opt, Rng& rng, std::vector<vid>& out) {
    if (g.n == 0) return;
    if (nparts <= 1) {
        for (vid v = 0; v < g.n; ++v) out[label[v]] = first;
        return;
    }
    const vid nl = nparts / 2, nr = nparts - nl;
    double sl = 0.0, st = 0.0;
    for (vid i = 0; i < nparts; ++i) {
        st += tp[i];
        if (i < nl) sl += tp[i];
    }
    const double frac0 = st > 0 ? sl / st : 0.5;
    vid cut = 0;
    std::vector<vid> where = bisect(g, frac0, ub, opt, rng, cut);
    std::vector<vid> lv, rv;
    for (vid v = 0; v < g.n; ++v) (where[v] == 0 ? lv : rv).push_back(v);
    std::vector<vid> loc(static_cast<size_t>(g.n), -1);
    {
        WGraph lg = induced(g, lv, loc);
        std::vector<vid> ll(lv.size());
        for (size_t i = 0; i < lv.size(); ++i) ll[i] = label[lv[i]];
        lv.clear();
        lv.shrink_to_fit();
        recursive_bisection(lg, nl, tp, ll, first, ub, opt, rng, out);
    }
    {
        WGraph rg = induced(g, rv, loc);
        std::vector<vid> rl(rv.size());
        for (size_t i = 0; i < rv.size(); ++i) rl[i] = label[rv[i]];
        rv.clear();
        rv.shrink_to_fit();
        recursive_bisection(rg, nr, tp + nl, rl, first + nl, ub, opt, rng, out);
    }
}

}  // namespace detail

inline std::vector<vid> partition_recursive(const WGraph& g, vid k, double ub, const Options& opt,
                                            Rng& rng) {
    std::vector<vid> out(static_cast<size_t>(g.n), 0);
    if (k <= 1 || g.n == 0) return out;
    std::vector<double> tp(static_cast<size_t>(k), 1.0 / static_cast<double>(k));
    std::vector<vid> label(static_cast<size_t>(g.n));
    std::iota(label.begin(), label.end(), vid(0));
    detail::recursive_bisection(g, k, tp.data(), label, 0, ub, opt, rng, out);
    return out;
}

namespace detail {

struct KWay {
    vid k = 0;
    std::vector<vid> where, pw;
    std::vector<vid> conn, touched;

    void init(const WGraph& g, vid nparts) {
        k = nparts;
        pw.assign(static_cast<size_t>(k), 0);
        for (vid v = 0; v < g.n; ++v) pw[where[v]] += g.vw[v];
        conn.assign(static_cast<size_t>(k), 0);
        touched.clear();
    }
    vid gather(const WGraph& g, vid v) {
        const vid a = where[v];
        vid id = 0;
        touched.clear();
        for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
            const vid p = where[g.adj[e]];
            if (p == a) {
                id += g.ew[e];
            } else {
                if (conn[p] == 0) touched.push_back(p);
                conn[p] += g.ew[e];
            }
        }
        return id;
    }
    void release() {
        for (vid p : touched) conn[p] = 0;
        touched.clear();
    }
    bool on_boundary(const WGraph& g, vid v) const {
        const vid a = where[v];
        for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e)
            if (where[g.adj[e]] != a) return true;
        return false;
    }
};

inline double max_imbalance(const KWay& K, const std::vector<double>& tw) {
    double m = 0.0;
    for (vid p = 0; p < K.k; ++p) m = std::max(m, static_cast<double>(K.pw[p]) / tw[p]);
    return m;
}

inline vid refine_key(vid id, vid ed, vid nnbrs) {
    if (nnbrs == 0) return -1024 * id;
    return static_cast<vid>(std::floor(1024.0 * (static_cast<double>(ed) /
                                                 std::sqrt(static_cast<double>(nnbrs)) -
                                                 static_cast<double>(id))));
}

inline void kway_refine(const WGraph& g, KWay& K, const std::vector<double>& tw, double ub,
                        vid niter, double ffactor, Rng& rng) {
    const double ueff = std::max(ub, max_imbalance(K, tw));
    std::vector<double> maxw(static_cast<size_t>(K.k));
    for (vid p = 0; p < K.k; ++p) maxw[p] = ueff * tw[p];
    std::vector<vid> bnd;
    std::vector<char> done(static_cast<size_t>(g.n), 0);
    MaxHeap heap(g.n);
    auto key_of = [&](vid v) {
        const vid id = K.gather(g, v);
        vid ed = 0;
        for (vid p : K.touched) ed += K.conn[p];
        const vid nn = static_cast<vid>(K.touched.size());
        K.release();
        return std::make_pair(nn, refine_key(id, ed, nn));
    };
    for (vid pass = 0; pass < niter; ++pass) {
        bnd.clear();
        for (vid v = 0; v < g.n; ++v)
            if (K.on_boundary(g, v)) bnd.push_back(v);
        rng.shuffle(bnd.begin(), bnd.end());
        heap.clear();
        for (vid v : bnd) heap.insert(v, key_of(v).second);
        std::vector<vid> extracted;
        vid nmoved = 0, iii = 0;
        while (!heap.empty()) {
            const vid v = heap.pop();
            done[v] = 1;
            extracted.push_back(v);
            const vid a = K.where[v], w = g.vw[v];
            if (K.pw[a] == w) continue;
            const vid id = K.gather(g, v);
            if (K.touched.empty()) {
                K.release();
                continue;
            }
            vid best = -1;
            for (vid p : K.touched) {
                const vid gain = K.conn[p] - id;
                if (gain < 0 || K.pw[p] + w > maxw[p] + ffactor * static_cast<double>(gain)) continue;
                if (best < 0 || K.conn[p] > K.conn[best] ||
                    (K.conn[p] == K.conn[best] && K.pw[p] / tw[p] < K.pw[best] / tw[best]))
                    best = p;
            }
            if (best >= 0) {
                const vid gain = K.conn[best] - id;
                const bool accept =
                    gain > 0 ||
                    (gain == 0 && (K.pw[a] >= maxw[a] ||
                                   K.pw[a] / tw[a] > (K.pw[best] + w) / tw[best] ||
                                   (iii % 2 == 0)));
                if (!accept) best = -1;
            }
            ++iii;
            K.release();
            if (best < 0) continue;
            K.pw[a] -= w;
            K.pw[best] += w;
            K.where[v] = best;
            ++nmoved;
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid u = g.adj[e];
                if (done[u]) continue;
                auto nk = key_of(u);
                if (nk.first == 0) {
                    if (heap.contains(u)) heap.remove(u);
                } else if (heap.contains(u)) {
                    heap.update(u, nk.second);
                } else {
                    heap.insert(u, nk.second);
                }
            }
        }
        for (vid v : extracted) done[v] = 0;
        if (nmoved == 0) break;
    }
}

inline void kway_balance(const WGraph& g, KWay& K, const std::vector<double>& tw, double ub,
                         vid npasses) {
    auto capacity = [&](vid p) { return std::ceil(ub * tw[p]); };
    auto over = [&](vid p) { return static_cast<double>(K.pw[p]) > capacity(p); };
    auto any_over = [&]() {
        for (vid p = 0; p < K.k; ++p)
            if (over(p)) return true;
        return false;
    };
    MaxHeap heap(g.n);
    for (vid pass = 0; pass < npasses && any_over(); ++pass) {
        heap.clear();
        for (vid v = 0; v < g.n; ++v) {
            if (!over(K.where[v])) continue;
            const vid id = K.gather(g, v);
            vid best = -1;
            for (vid p : K.touched)
                if (best < 0 || K.conn[p] > K.conn[best]) best = p;
            if (best >= 0) heap.insert(v, K.conn[best] - id);
            K.release();
        }
        while (!heap.empty()) {
            const vid key = heap.top_key();
            const vid v = heap.pop();
            const vid a = K.where[v], w = g.vw[v];
            if (!over(a)) continue;
            const vid id = K.gather(g, v);
            vid best = -1;
            for (vid p : K.touched) {
                if (static_cast<double>(K.pw[p] + w) > capacity(p)) continue;
                if (best < 0 || K.conn[p] > K.conn[best] ||
                    (K.conn[p] == K.conn[best] && K.pw[p] / tw[p] < K.pw[best] / tw[best]))
                    best = p;
            }
            if (best < 0) {
                K.release();
                continue;
            }
            const vid gain = K.conn[best] - id;
            K.release();
            if (gain < key) {
                heap.insert(v, gain);
                continue;
            }
            K.pw[a] -= w;
            K.pw[best] += w;
            K.where[v] = best;
        }
        if (!any_over()) break;
        heap.clear();
        for (vid v = 0; v < g.n; ++v) {
            if (!over(K.where[v])) continue;
            const vid id = K.gather(g, v);
            K.release();
            heap.insert(v, -id);
        }
        while (!heap.empty() && any_over()) {
            const vid v = heap.pop();
            const vid a = K.where[v], w = g.vw[v];
            if (!over(a)) continue;
            vid light = 0;
            for (vid p = 1; p < K.k; ++p)
                if (K.pw[p] / tw[p] < K.pw[light] / tw[light]) light = p;
            if (light == a || static_cast<double>(K.pw[light] + w) > capacity(light)) continue;
            K.pw[a] -= w;
            K.pw[light] += w;
            K.where[v] = light;
        }
    }
}

inline void eliminate_components(const WGraph& g, KWay& K) {
    const vid n = g.n;
    std::vector<vid> comp(static_cast<size_t>(n), -1), queue;
    std::vector<vid> cstart{0}, cverts, cweight, cpart;
    queue.reserve(static_cast<size_t>(n));
    vid nc = 0;
    for (vid s = 0; s < n; ++s) {
        if (comp[s] >= 0) continue;
        const vid p = K.where[s];
        queue.clear();
        queue.push_back(s);
        comp[s] = nc;
        vid wsum = 0;
        for (size_t h = 0; h < queue.size(); ++h) {
            const vid v = queue[h];
            wsum += g.vw[v];
            cverts.push_back(v);
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid u = g.adj[e];
                if (comp[u] < 0 && K.where[u] == p) {
                    comp[u] = nc;
                    queue.push_back(u);
                }
            }
        }
        cstart.push_back(static_cast<vid>(cverts.size()));
        cweight.push_back(wsum);
        cpart.push_back(p);
        ++nc;
    }
    if (nc <= K.k) return;
    std::vector<vid> keep(static_cast<size_t>(K.k), -1);
    for (vid c = 0; c < nc; ++c) {
        vid p = cpart[c];
        if (keep[p] < 0 || cweight[c] > cweight[keep[p]]) keep[p] = c;
    }
    std::vector<vid> order;
    for (vid c = 0; c < nc; ++c)
        if (keep[cpart[c]] != c) order.push_back(c);
    std::stable_sort(order.begin(), order.end(),
                     [&](vid a, vid b) { return cweight[a] < cweight[b]; });
    for (vid c : order) {
        const vid p = cpart[c];
        K.touched.clear();
        for (vid i = cstart[c]; i < cstart[c + 1]; ++i) {
            const vid v = cverts[i];
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid q = K.where[g.adj[e]];
                if (q == p) continue;
                if (K.conn[q] == 0) K.touched.push_back(q);
                K.conn[q] += g.ew[e];
            }
        }
        vid best = -1;
        for (vid q : K.touched)
            if (best < 0 || K.conn[q] > K.conn[best] ||
                (K.conn[q] == K.conn[best] && K.pw[q] < K.pw[best]))
                best = q;
        K.release();
        if (best < 0) continue;
        for (vid i = cstart[c]; i < cstart[c + 1]; ++i) K.where[cverts[i]] = best;
        K.pw[p] -= cweight[c];
        K.pw[best] += cweight[c];
    }
}

}  // namespace detail

inline std::vector<vid> partition_kway(const WGraph& g, vid k, const Options& opt, Rng& rng) {
    const vid n = g.n;
    std::vector<vid> best(static_cast<size_t>(n), 0);
    if (k <= 1 || n == 0) return best;
    const double ub = 1.0 + opt.ufactor / 1000.0;
    const double lg = std::max(1.0, std::floor(std::log2(static_cast<double>(k))));
    const vid coarsen_to = std::max<vid>(static_cast<vid>(static_cast<double>(n) / (40.0 * lg)), 30 * k);
    std::vector<double> tw(static_cast<size_t>(k), static_cast<double>(g.tvw) / static_cast<double>(k));
    const double ub_init = std::pow(ub, 1.0 / std::log(static_cast<double>(k)));
    Options iopt = opt;
    iopt.ncuts = coarsen_to == 30 * k ? 4 : 5;
    vid bestcut = -1;
    double bestbal = 0.0;
    for (vid run = 0; run < std::max<vid>(1, opt.ncuts); ++run) {
        Hierarchy H = coarsen(g, coarsen_to, rng);
        const size_t L = H.nlevels();
        detail::KWay K;
        K.where = partition_recursive(H.level(g, L - 1), k, ub_init, iopt, rng);
        bool contig_done = false;
        for (size_t i = 0;; ++i) {
            const size_t l = L - 1 - i;
            const WGraph& gl = H.level(g, l);
            K.init(gl, k);
            if (opt.contig && !contig_done && i == (L - 1) / 2) {
                detail::eliminate_components(gl, K);
                contig_done = true;
            }
            if (2 * i >= L - 1 && detail::max_imbalance(K, tw) > ub * 1.02)
                detail::kway_balance(gl, K, tw, ub, 1);
            detail::kway_refine(gl, K, tw, ub, opt.niter, l == 0 ? 0.0 : 5.0, rng);
            if (l == 0) break;
            const std::vector<vid>& cm = H.cmap[l - 1];
            const WGraph& finer = H.level(g, l - 1);
            std::vector<vid> w(static_cast<size_t>(finer.n));
            for (vid v = 0; v < finer.n; ++v) w[v] = K.where[cm[v]];
            K.where.swap(w);
        }
        if (opt.contig) detail::eliminate_components(g, K);
        if (detail::max_imbalance(K, tw) > ub) {
            detail::kway_balance(g, K, tw, ub, 10);
            detail::kway_refine(g, K, tw, ub, opt.niter, 0.0, rng);
        }
        const vid cut = edge_cut(g, K.where);
        const double excess = std::max(0.0, detail::max_imbalance(K, tw) - ub);
        if (run == 0 || (excess <= 5e-4 && cut < bestcut) || (bestbal > 5e-4 && excess < bestbal)) {
            best = K.where;
            bestcut = cut;
            bestbal = excess;
        }
        if (bestcut == 0) break;
    }
    return best;
}

enum class Method { KWay = 0, Recursive = 1 };

inline std::vector<vid> partition(const WGraph& g, vid k, Method m, const Options& opt) {
    if (k < 1) throw std::invalid_argument("k must be >= 1");
    if (k >= g.n) {
        std::vector<vid> labels(static_cast<size_t>(g.n));
        std::iota(labels.begin(), labels.end(), vid(0));
        return labels;
    }
    Rng rng(opt.seed);
    if (m == Method::Recursive)
        return partition_recursive(g, k, 1.0 + opt.ufactor / 1000.0, opt, rng);
    return partition_kway(g, k, opt, rng);
}

struct MultilevelOrder {
    std::vector<vid> perm;
    std::vector<vid> lev_ptr;
    std::vector<vid> dom_ptr;
};

inline MultilevelOrder multilevel_order(const order::Graph& G, vid nlev, vid k, vid minsep, Method m,
                                        const Options& opt) {
    const vid n = G.n;
    MultilevelOrder out;
    out.perm.reserve(static_cast<size_t>(n));
    out.lev_ptr.push_back(0);
    out.dom_ptr.push_back(0);
    WGraph full = unit_weights(G);
    std::vector<vid> remaining(static_cast<size_t>(n));
    std::iota(remaining.begin(), remaining.end(), vid(0));
    std::vector<vid> loc(static_cast<size_t>(n), -1);
    minsep = std::max(minsep, k);
    for (vid level = 1; level < nlev && static_cast<vid>(remaining.size()) > minsep; ++level) {
        WGraph sub = induced(full, remaining, loc);
        Options lopt = opt;
        lopt.seed = opt.seed + static_cast<std::uint64_t>(level - 1) * 0x9E3779B97F4A7C15ULL;
        std::vector<vid> where = partition(sub, k, m, lopt);
        std::vector<vid> cnt(static_cast<size_t>(k) + 1, 0);
        std::vector<char> sep(static_cast<size_t>(sub.n), 0);
        vid ninterior = 0;
        for (vid v = 0; v < sub.n; ++v) {
            for (vid e = sub.ptr[v]; e < sub.ptr[v + 1]; ++e)
                if (where[sub.adj[e]] != where[v]) {
                    sep[v] = 1;
                    break;
                }
            if (!sep[v]) {
                ++cnt[where[v] + 1];
                ++ninterior;
            }
        }
        if (ninterior == 0) break;
        for (vid p = 0; p < k; ++p) cnt[p + 1] += cnt[p];
        const size_t base = out.perm.size();
        out.perm.resize(base + static_cast<size_t>(ninterior));
        if (ninterior < sub.n) {
            for (vid p = 0; p < k; ++p) out.dom_ptr.push_back(static_cast<vid>(base) + cnt[p + 1]);
        }
        std::vector<vid> next;
        for (vid v = 0; v < sub.n; ++v) {
            if (sep[v]) next.push_back(remaining[v]);
            else out.perm[base + static_cast<size_t>(cnt[where[v]]++)] = remaining[v];
        }
        out.lev_ptr.push_back(static_cast<vid>(out.perm.size()));
        remaining.swap(next);
    }
    for (vid v : remaining) out.perm.push_back(v);
    if (out.lev_ptr.back() != n || out.lev_ptr.size() == 1) out.lev_ptr.push_back(n);
    return out;
}

}  // namespace part
}  // namespace schurilu
