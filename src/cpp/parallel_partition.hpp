// SPDX-FileCopyrightText: 2026 Tianshi Xu
// SPDX-License-Identifier: LGPL-2.1-only

// Keeps ParGeMSLR's LGPL-2.1.
//
// Multilevel k-way partitioning on the Executor's threads, for schurilu.parallel.
//   G. Karypis, V. Kumar, "Parallel multilevel k-way partitioning scheme for
//   irregular graphs", SIAM Review 41(2), 1999.
// The outline is that of ParPartKway in ParGeMSLR
// (https://github.com/Hitenze/pargemslr), with threads in place of MPI ranks:
// coarsen in parallel, partition a small graph several times and keep the best
// result, then project it back and refine it in parallel.
//
// The partition depends on the graph and the seed, not on the number of threads:
// blocks that affect the result have a fixed size, and vertices that act at the
// same time only see the state before the step.
#pragma once

#include <atomic>
#include <limits>
#include <memory>

#include "execution.hpp"
#include "partition.hpp"

namespace schurilu {
namespace part {
namespace threaded {

// Smaller graphs go through the serial partitioner.
constexpr vid kMinVertices = 16384;
constexpr vid kMatchBlock = 4096;
constexpr vid kCoarsest = 2000;
constexpr vid kInitialTries = 2;

// Uninitialized storage, so that each thread first touches the pages it fills.
template <class T> struct Array {
    std::unique_ptr<T[]> p;
    vid n = 0;
    Array() = default;
    explicit Array(vid size) : p(new T[static_cast<size_t>(size)]), n(size) {}
    T& operator[](vid i) { return p[static_cast<size_t>(i)]; }
    const T& operator[](vid i) const { return p[static_cast<size_t>(i)]; }
    vid size() const { return n; }
};

class Team {
  public:
    explicit Team(const Executor& exec) : exec_(exec), threads_(exec ? exec.threads() : 1) {}
    vid threads() const { return threads_; }

    // f(i, worker) once for every i in [0, count); idle workers take the next i.
    template <class F> void each(vid count, const F& f) const {
        const vid workers = std::min(threads_, count);
        if (workers <= 1) {
            for (vid i = 0; i < count; ++i) f(i, vid(0));
            return;
        }
        std::atomic<vid> next{0};
        exec_.rows(workers, 1, [&](vid w) {
            for (vid i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) f(i, w);
        });
    }
    // f(first, last, block, worker) over [0, n) in blocks of the given size.
    template <class F> void blocks(vid n, vid size, const F& f) const {
        each(count(n, size), [&](vid b, vid w) { f(b * size, std::min(n, (b + 1) * size), b, w); });
    }
    static vid count(vid n, vid size) { return (n + size - 1) / size; }
    // Block size for loops whose result does not depend on the blocks.
    vid free_size(vid n) const { return std::max<vid>(2048, n / (8 * threads_) + 1); }

  private:
    Executor exec_;
    vid threads_;
};

// Turns the counts in p[1..n] into offsets.
template <class T> void prefix_sum(Array<T>& p, vid n) {
    p[0] = 0;
    for (vid i = 0; i < n; ++i) p[i + 1] += p[i];
}

// I holds vertex numbers and weights. Empty ew or vw means unit weights.
template <class I> struct Graph {
    vid n = 0, tvw = 0;
    Array<vid> ptr;
    Array<I> adj, ew, vw;
    vid deg(vid v) const { return ptr[v + 1] - ptr[v]; }
    vid edge(vid e) const { return ew.p ? vid(ew[e]) : 1; }
    vid weight(vid v) const { return vw.p ? vid(vw[v]) : 1; }
    vid nnz() const { return n ? ptr[n] : 0; }
};

// Pattern of A + A^T without the diagonal, each row in ascending order.
template <class I, class J>
Graph<I> symmetric_graph(const Team& team, vid n, const J* Ap, const J* Aj) {
    Graph<I> g;
    g.n = g.tvw = n;
    g.ptr = Array<vid>(n + 1);
    const vid size = team.free_size(n);
    // A symmetric pattern with sorted rows only loses its diagonal. The binary
    // searches need every row sorted, so that is settled first.
    std::atomic<bool> symmetric{true};
    team.blocks(n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) {
            if (!symmetric.load(std::memory_order_relaxed)) return;
            for (vid k = vid(Ap[i]) + 1; k < vid(Ap[i + 1]); ++k)
                if (Aj[k - 1] >= Aj[k]) symmetric.store(false, std::memory_order_relaxed);
        }
    });
    team.blocks(n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) {
            if (!symmetric.load(std::memory_order_relaxed)) return;
            vid len = 0;
            bool ok = true;
            for (J k = Ap[i]; k < Ap[i + 1]; ++k) {
                const J j = Aj[k];
                if (vid(j) == i) continue;
                ++len;
                const J *lo = Aj + Ap[j], *hi = Aj + Ap[j + 1];
                const J* at = std::lower_bound(lo, hi, J(i));
                ok = ok && at != hi && vid(*at) == i;
            }
            if (!ok) symmetric.store(false, std::memory_order_relaxed);
            g.ptr[i + 1] = len;
        }
    });
    if (symmetric.load()) {
        prefix_sum(g.ptr, n);
        g.adj = Array<I>(g.ptr[n]);
        team.blocks(n, size, [&](vid first, vid last, vid, vid) {
            for (vid i = first; i < last; ++i) {
                vid q = g.ptr[i];
                for (J k = Ap[i]; k < Ap[i + 1]; ++k)
                    if (vid(Aj[k]) != i) g.adj[q++] = I(Aj[k]);
            }
        });
        return g;
    }
    std::unique_ptr<std::atomic<vid>[]> pos(new std::atomic<vid>[static_cast<size_t>(n) + 1]);
    team.blocks(n + 1, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) pos[i].store(0, std::memory_order_relaxed);
    });
    auto entries = [&](const auto& f) {
        team.blocks(n, size, [&](vid first, vid last, vid, vid) {
            for (vid i = first; i < last; ++i)
                for (J k = Ap[i]; k < Ap[i + 1]; ++k)
                    if (vid(Aj[k]) != i) f(i, vid(Aj[k]));
        });
    };
    entries([&](vid i, vid j) {
        pos[i].fetch_add(1, std::memory_order_relaxed);
        pos[j].fetch_add(1, std::memory_order_relaxed);
    });
    Array<vid> start(n + 1);
    start[0] = 0;
    for (vid i = 0; i < n; ++i) {
        start[i + 1] = start[i] + pos[i].load(std::memory_order_relaxed);
        pos[i].store(start[i], std::memory_order_relaxed);
    }
    Array<I> raw(start[n]);
    entries([&](vid i, vid j) {
        raw[pos[i].fetch_add(1, std::memory_order_relaxed)] = I(j);
        raw[pos[j].fetch_add(1, std::memory_order_relaxed)] = I(i);
    });
    team.blocks(n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) {
            I *lo = raw.p.get() + start[i], *hi = raw.p.get() + start[i + 1];
            std::sort(lo, hi);
            g.ptr[i + 1] = std::unique(lo, hi) - lo;
        }
    });
    prefix_sum(g.ptr, n);
    g.adj = Array<I>(g.ptr[n]);
    team.blocks(n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i)
            std::copy_n(raw.p.get() + start[i], g.deg(i), g.adj.p.get() + g.ptr[i]);
    });
    return g;
}

// The subgraph on the ascending vertices verts; unit weights.
template <class I>
Graph<I> induced(const Team& team, const Graph<I>& g, const std::vector<vid>& verts) {
    Graph<I> s;
    s.n = s.tvw = static_cast<vid>(verts.size());
    s.ptr = Array<vid>(s.n + 1);
    Array<I> loc(g.n);
    team.blocks(g.n, team.free_size(g.n), [&](vid first, vid last, vid, vid) {
        std::fill(loc.p.get() + first, loc.p.get() + last, I(-1));
        auto it = std::lower_bound(verts.begin(), verts.end(), first);
        for (; it != verts.end() && *it < last; ++it) loc[*it] = I(it - verts.begin());
    });
    const vid size = team.free_size(s.n);
    team.blocks(s.n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) {
            vid len = 0;
            for (vid e = g.ptr[verts[i]]; e < g.ptr[verts[i] + 1]; ++e) len += loc[g.adj[e]] >= 0;
            s.ptr[i + 1] = len;
        }
    });
    prefix_sum(s.ptr, s.n);
    s.adj = Array<I>(s.ptr[s.n]);
    team.blocks(s.n, size, [&](vid first, vid last, vid, vid) {
        for (vid i = first; i < last; ++i) {
            vid q = s.ptr[i];
            for (vid e = g.ptr[verts[i]]; e < g.ptr[verts[i] + 1]; ++e)
                if (loc[g.adj[e]] >= 0) s.adj[q++] = loc[g.adj[e]];
        }
    });
    return s;
}

template <class I> WGraph to_serial(const Graph<I>& g) {
    WGraph w;
    w.n = g.n;
    w.tvw = g.tvw;
    w.ptr.assign(g.ptr.p.get(), g.ptr.p.get() + g.n + 1);
    w.adj.assign(g.adj.p.get(), g.adj.p.get() + g.nnz());
    w.ew.assign(static_cast<size_t>(g.nnz()), 1);
    if (g.ew.p) std::copy_n(g.ew.p.get(), g.nnz(), w.ew.begin());
    w.vw.assign(static_cast<size_t>(g.n), 1);
    if (g.vw.p) std::copy_n(g.vw.p.get(), g.n, w.vw.begin());
    return w;
}

inline std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Heavy-edge matching. Each block first matches its own vertices greedily. The
// vertices left over then propose to their heaviest free neighbour in any block,
// and mutual proposals match. mate[v] == v for a vertex that stays single.
template <class I>
void match(const Team& team, const Graph<I>& g, vid maxvw, std::uint64_t seed, Array<I>& mate) {
    const vid n = g.n, nb = Team::count(n, kMatchBlock);
    const vid cap = std::max<vid>(1, 4 * (g.nnz() / std::max<vid>(n, 1)));
    std::vector<std::vector<I>> left(static_cast<size_t>(nb));
    Array<I> prop(n);
    team.blocks(n, kMatchBlock, [&](vid lo, vid hi, vid b, vid) {
        Rng rng(mix(seed + static_cast<std::uint64_t>(b)));
        const vid m = hi - lo;
        std::vector<I> perm(static_cast<size_t>(m)), order(perm.size()), key(perm.size());
        std::iota(perm.begin(), perm.end(), I(lo));
        rng.perturb(perm.begin(), perm.end(), m / 8);
        std::vector<I> cnt(static_cast<size_t>(std::min(cap, vid(std::sqrt(double(n)) + 1))) + 2, 0);
        const vid top = static_cast<vid>(cnt.size()) - 2;
        for (vid v = lo; v < hi; ++v) {
            mate[v] = prop[v] = I(-1);
            key[v - lo] = I(std::min(vid(std::sqrt(double(1 + g.deg(v)))), top));
            ++cnt[key[v - lo] + 1];
        }
        std::partial_sum(cnt.begin(), cnt.end(), cnt.begin());
        for (I v : perm) order[cnt[key[v - lo]]++] = v;
        for (I v : order) {
            if (mate[v] >= 0) continue;
            const vid wv = g.weight(v);
            vid best = -1, bestw = -1;
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid u = g.adj[e];
                if (u < lo || u >= hi || mate[u] >= 0 || wv + g.weight(u) > maxvw) continue;
                if (!g.ew.p) {
                    best = u;
                    break;
                }
                const vid w = g.edge(e);
                if (w > bestw || (w == bestw && (g.weight(u) < g.weight(best) ||
                                                 (g.weight(u) == g.weight(best) &&
                                                  g.deg(u) < g.deg(best))))) {
                    best = u;
                    bestw = w;
                }
            }
            if (best >= 0) {
                mate[v] = I(best);
                mate[best] = v;
            } else if (g.deg(v) && wv < maxvw) {
                left[b].push_back(v);
            }
        }
    });

    auto remaining = [&] {
        vid r = 0;
        for (const auto& l : left) r += static_cast<vid>(l.size());
        return r;
    };
    // The order of the edges is the same from both ends, so the first edge among
    // the free vertices always matches.
    for (int round = 0; round < 8 && remaining() > n / 100; ++round) {
        team.each(nb, [&](vid b, vid) {
            auto& list = left[b];
            size_t kept = 0;
            for (I v : list) {
                prop[v] = I(-1);
                if (mate[v] >= 0) continue;
                vid best = -1, bestw = 0, bestv = 0;
                std::uint64_t besth = 0;
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                    const vid u = g.adj[e];
                    if (mate[u] >= 0 || g.weight(v) + g.weight(u) > maxvw) continue;
                    const vid w = g.edge(e), vw = g.weight(u);
                    const std::uint64_t h =
                        mix(seed ^ (static_cast<std::uint64_t>(std::min<vid>(u, v)) * 0x9E3779B97F4A7C15ULL +
                                    static_cast<std::uint64_t>(std::max<vid>(u, v))));
                    if (best < 0 || w > bestw ||
                        (w == bestw && (vw < bestv || (vw == bestv && (h > besth || (h == besth && u < best)))))) {
                        best = u;
                        bestw = w;
                        bestv = vw;
                        besth = h;
                    }
                }
                if (best < 0) continue;
                prop[v] = I(best);
                list[kept++] = v;
            }
            list.resize(kept);
        });
        team.each(nb, [&](vid b, vid) {
            for (I v : left[b])
                if (prop[prop[v]] == v) mate[v] = prop[v];
        });
    }

    // Two-hop matching: free vertices with a common neighbour, and isolated ones.
    std::vector<vid> free_count(static_cast<size_t>(nb), 0);
    team.blocks(n, kMatchBlock, [&](vid lo, vid hi, vid b, vid) {
        for (vid v = lo; v < hi; ++v) {
            if (mate[v] >= 0) continue;
            if (2 * g.weight(v) > maxvw) {
                mate[v] = I(v);
                continue;
            }
            ++free_count[b];
            vid hub = -1;
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const vid u = g.adj[e];
                if (hub < 0 || g.deg(u) > g.deg(hub)) hub = u;
            }
            prop[v] = I(hub);
        }
    });
    const vid nfree = std::accumulate(free_count.begin(), free_count.end(), vid(0));
    if (nfree == 0) return;
    if (nfree <= n / 10) {
        team.blocks(n, kMatchBlock, [&](vid lo, vid hi, vid, vid) {
            for (vid v = lo; v < hi; ++v)
                if (mate[v] < 0) mate[v] = I(v);
        });
        return;
    }
    std::vector<I> waiting(static_cast<size_t>(n) + 1, I(-1));  // slot 0 is for isolated vertices
    for (vid v = 0; v < n; ++v) {
        if (mate[v] >= 0) continue;
        I& w = waiting[static_cast<size_t>(prop[v]) + 1];
        mate[v] = I(v);
        if (w < 0) {
            w = I(v);
        } else {
            mate[v] = w;
            mate[w] = I(v);
            w = I(-1);
        }
    }
}

template <class I> struct Level {
    Graph<I> g;
    Array<I> cmap;  // vertex of the finer graph -> vertex of g
};

template <class I>
Level<I> contract(const Team& team, const Graph<I>& g, const Array<I>& mate) {
    const vid n = g.n, size = team.free_size(n), nb = Team::count(n, size);
    Level<I> out;
    out.cmap = Array<I>(n);
    std::vector<vid> lead(static_cast<size_t>(nb) + 1, 0), edges(lead.size(), 0);
    team.blocks(n, size, [&](vid lo, vid hi, vid b, vid) {
        vid c = 0;
        for (vid v = lo; v < hi; ++v) c += v <= mate[v];
        lead[b + 1] = c;
    });
    std::partial_sum(lead.begin(), lead.end(), lead.begin());
    const vid cn = lead[nb];
    team.blocks(n, size, [&](vid lo, vid hi, vid b, vid) {
        vid c = lead[b];
        for (vid v = lo; v < hi; ++v)
            if (v <= mate[v]) out.cmap[v] = I(c++);
    });
    team.blocks(n, size, [&](vid lo, vid hi, vid, vid) {
        for (vid v = lo; v < hi; ++v)
            if (v > mate[v]) out.cmap[v] = out.cmap[mate[v]];
    });
    Graph<I>& c = out.g;
    c.n = cn;
    c.tvw = g.tvw;
    c.ptr = Array<vid>(cn + 1);
    c.vw = Array<I>(cn);
    struct Row {
        Array<I> adj, ew;
    };
    std::vector<Row> part(static_cast<size_t>(nb));
    std::vector<std::vector<vid>> tables(static_cast<size_t>(team.threads()));
    team.blocks(n, size, [&](vid lo, vid hi, vid b, vid w) {
        vid bound = 0;
        for (vid v = lo; v < hi; ++v)
            if (v <= mate[v]) bound += g.deg(v) + (mate[v] != v ? g.deg(mate[v]) : 0);
        Row row{Array<I>(bound), Array<I>(bound)};
        I *adj = row.adj.p.get(), *ew = row.ew.p.get();
        auto& table = tables[w];
        vid q = 0;
        for (vid v = lo; v < hi; ++v) {
            const vid u = mate[v];
            if (v > u) continue;
            const vid cv = out.cmap[v], start = q;
            c.vw[cv] = I(g.weight(v) + (u != v ? g.weight(u) : 0));
            const bool scan = g.deg(v) + (u != v ? g.deg(u) : 0) <= 32;
            if (!scan && table.empty()) table.assign(static_cast<size_t>(cn), -1);
            for (vid x = v;; x = u) {
                for (vid e = g.ptr[x]; e < g.ptr[x + 1]; ++e) {
                    const I cx = out.cmap[g.adj[e]];
                    if (cx == cv) continue;
                    vid at = q;
                    if (scan) {
                        for (vid s = start; s < q; ++s)
                            if (adj[s] == cx) {
                                at = s;
                                break;
                            }
                    } else if (table[cx] >= 0) {
                        at = table[cx];
                    } else {
                        table[cx] = q;
                    }
                    if (at < q) {
                        ew[at] += I(g.edge(e));
                    } else {
                        adj[q] = cx;
                        ew[q++] = I(g.edge(e));
                    }
                }
                if (x == u) break;
            }
            if (!scan)
                for (vid s = start; s < q; ++s) table[adj[s]] = -1;
            c.ptr[cv + 1] = q;
        }
        edges[b + 1] = q;
        part[b] = std::move(row);
    });
    std::partial_sum(edges.begin(), edges.end(), edges.begin());
    c.ptr[0] = 0;
    c.adj = Array<I>(edges[nb]);
    c.ew = Array<I>(edges[nb]);
    team.each(nb, [&](vid b, vid) {
        for (vid v = lead[b]; v < lead[b + 1]; ++v) c.ptr[v + 1] += edges[b];
        const vid len = edges[b + 1] - edges[b];
        std::copy_n(part[b].adj.p.get(), len, c.adj.p.get() + edges[b]);
        std::copy_n(part[b].ew.p.get(), len, c.ew.p.get() + edges[b]);
        part[b] = Row();
    });
    return out;
}

template <class I> vid cut_of(const Team& team, const Graph<I>& g, const Array<I>& where) {
    const vid size = team.free_size(g.n);
    std::vector<vid> cut(static_cast<size_t>(Team::count(g.n, size)), 0);
    team.blocks(g.n, size, [&](vid lo, vid hi, vid b, vid) {
        vid c = 0;
        for (vid v = lo; v < hi; ++v)
            for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e)
                if (where[g.adj[e]] != where[v]) c += g.edge(e);
        cut[b] = c;
    });
    return std::accumulate(cut.begin(), cut.end(), vid(0)) / 2;
}

// Refinement by simultaneous moves, after M. Gilbert, K. Madduri, E. Boman,
// S. Rajamanickam, "Jet: multilevel graph partitioning on graphics processing
// units", SIAM J. Sci. Comput. 46(5), 2024. Every boundary vertex picks its best
// other part from the labels of the last round, also at a small loss. A pick is
// kept if it still pays off once the better picks among its neighbours are made.
// The best partition seen is restored at the end.
template <class I> class Refiner {
  public:
    std::vector<I> active;  // holds every boundary vertex

    Refiner(const Team& team, vid n, vid k, vid tvw, double ub, vid patience)
        : team_(team), k_(k), patience_(patience), flag_(new std::atomic<char>[static_cast<size_t>(n)]),
          dest_(n), to_(n), gain_(n), locked_(n), work_(static_cast<size_t>(team.threads())) {
        const double ideal = static_cast<double>(tvw) / static_cast<double>(k);
        maxw_ = static_cast<vid>(std::max(std::ceil(ideal), std::floor(ub * ideal)));
        team.blocks(n, team.free_size(n), [&](vid lo, vid hi, vid, vid) {
            for (vid v = lo; v < hi; ++v) {
                flag_[v].store(0, std::memory_order_relaxed);
                dest_[v] = to_[v] = I(-1);
                locked_[v] = 0;
            }
        });
        for (auto& w : work_) w.conn.assign(static_cast<size_t>(k), 0);
    }

    // slack: share of the connection to its own part that a vertex may lose.
    void run(const Graph<I>& g, Array<I>& where, std::vector<vid>& pw, vid& cut, double slack) {
        for (I v : active) flag_[v].store(1, std::memory_order_relaxed);
        std::vector<Move> undo;
        vid best = cut, mark = cut, over = excess(pw), best_over = over;
        for (vid stale = 0; stale < patience_;) {
            select(g, where, pw, slack);
            confirm(g, where, pw);
            admit(g, pw);
            if (moves_.empty()) break;
            cut += apply(g, where);
            undo.insert(undo.end(), moves_.begin(), moves_.end());
            over = excess(pw);
            ++stale;
            if (over < best_over || (over == best_over && cut < best)) {
                if (over < best_over || 1000 * (mark - cut) > mark) {
                    stale = 0;
                    mark = cut;
                }
                best = cut;
                best_over = over;
                undo.clear();
            }
        }
        for (size_t i = undo.size(); i-- > 0;) {
            const Move& m = undo[i];
            where[m.v] = m.from;
            pw[m.to] -= g.weight(m.v);
            pw[m.from] += g.weight(m.v);
            activate(m.v, active);
            for (vid e = g.ptr[m.v]; e < g.ptr[m.v + 1]; ++e) activate(g.adj[e], active);
        }
        cut = best;
        for (I v : active) {
            flag_[v].store(0, std::memory_order_relaxed);
            locked_[v] = 0;
        }
    }

  private:
    struct Move {
        I v, from, to;
        vid gain;
    };
    struct Work {
        std::vector<vid> conn, touched;
        std::vector<I> active, picks;
        std::vector<Move> moves;
        vid delta = 0;
    };
    static constexpr vid kChunk = 512;

    const Team& team_;
    vid k_, maxw_ = 0, patience_;
    std::unique_ptr<std::atomic<char>[]> flag_;  // set for the vertices in active
    Array<I> dest_, to_;                         // picked and admitted part, or -1
    Array<vid> gain_;
    Array<char> locked_;  // moved in the last round
    std::vector<Work> work_;
    std::vector<I> picks_;
    std::vector<Move> moves_;

    vid excess(const std::vector<vid>& pw) const {
        vid o = 0;
        for (vid p : pw) o += std::max<vid>(0, p - maxw_);
        return o;
    }
    void activate(vid v, std::vector<I>& list) {
        if (!flag_[v].load(std::memory_order_relaxed) &&
            !flag_[v].exchange(1, std::memory_order_relaxed))
            list.push_back(I(v));
    }
    template <class V> void gather(V& out, V Work::*from) {
        out.clear();
        for (auto& w : work_) {
            out.insert(out.end(), (w.*from).begin(), (w.*from).end());
            (w.*from).clear();
        }
    }

    void select(const Graph<I>& g, const Array<I>& where, const std::vector<vid>& pw, double slack) {
        team_.blocks(static_cast<vid>(active.size()), kChunk, [&](vid lo, vid hi, vid, vid worker) {
            Work& W = work_[worker];
            for (vid i = lo; i < hi; ++i) {
                const I v = active[i];
                const vid a = where[v], w = g.weight(v);
                vid own = 0;
                W.touched.clear();
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                    const vid p = where[g.adj[e]];
                    if (p == a) {
                        own += g.edge(e);
                    } else {
                        if (W.conn[p] == 0) W.touched.push_back(p);
                        W.conn[p] += g.edge(e);
                    }
                }
                const bool heavy = pw[a] > maxw_, locked = locked_[v] && !heavy;
                locked_[v] = 0;
                if (W.touched.empty()) {
                    flag_[v].store(0, std::memory_order_relaxed);
                    continue;
                }
                W.active.push_back(v);
                vid q = -1;
                for (vid p : W.touched)
                    if (pw[p] + w <= maxw_ &&
                        (q < 0 || W.conn[p] > W.conn[q] || (W.conn[p] == W.conn[q] && pw[p] < pw[q])))
                        q = p;
                const vid gain = q < 0 ? 0 : W.conn[q] - own;
                for (vid p : W.touched) W.conn[p] = 0;
                if (q < 0 || locked) continue;
                if (gain < 0 && !heavy && static_cast<double>(-gain) >= slack * static_cast<double>(own))
                    continue;
                dest_[v] = I(q);
                gain_[v] = gain;
                W.picks.push_back(v);
            }
        });
        gather(active, &Work::active);
        gather(picks_, &Work::picks);
    }

    void confirm(const Graph<I>& g, const Array<I>& where, const std::vector<vid>& pw) {
        team_.blocks(static_cast<vid>(picks_.size()), kChunk, [&](vid lo, vid hi, vid, vid worker) {
            for (vid i = lo; i < hi; ++i) {
                const I v = picks_[i];
                const vid a = where[v], q = dest_[v];
                vid gain = 0;
                for (vid e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                    const vid u = g.adj[e];
                    const bool before = dest_[u] >= 0 && (gain_[u] > gain_[v] ||
                                                          (gain_[u] == gain_[v] && u < v));
                    const vid p = before ? dest_[u] : where[u];
                    if (p == q) gain += g.edge(e);
                    else if (p == a) gain -= g.edge(e);
                }
                if (gain >= 0 || pw[a] > maxw_) work_[worker].moves.push_back({v, I(a), I(q), gain});
            }
        });
        gather(moves_, &Work::moves);
        for (I v : picks_) dest_[v] = I(-1);
    }

    // Best moves first, as long as they keep the balance and leave no part empty.
    void admit(const Graph<I>& g, std::vector<vid>& pw) {
        std::sort(moves_.begin(), moves_.end(), [](const Move& x, const Move& y) {
            return x.gain != y.gain ? x.gain > y.gain : x.v < y.v;
        });
        size_t kept = 0;
        for (const Move& m : moves_) {
            const vid w = g.weight(m.v);
            if (pw[m.to] + w > maxw_ || pw[m.from] == w || (m.gain < 0 && pw[m.from] <= maxw_)) continue;
            pw[m.to] += w;
            pw[m.from] -= w;
            to_[m.v] = m.to;
            moves_[kept++] = m;
        }
        moves_.resize(kept);
    }

    // Returns the change of the edge cut.
    vid apply(const Graph<I>& g, Array<I>& where) {
        team_.blocks(static_cast<vid>(moves_.size()), kChunk, [&](vid lo, vid hi, vid, vid worker) {
            Work& W = work_[worker];
            for (vid i = lo; i < hi; ++i) {
                const Move& m = moves_[i];
                activate(m.v, W.active);
                for (vid e = g.ptr[m.v]; e < g.ptr[m.v + 1]; ++e) {
                    const vid u = g.adj[e];
                    activate(u, W.active);
                    // An edge between two moved vertices is met twice.
                    const vid p = to_[u] >= 0 ? to_[u] : where[u];
                    W.delta += (vid(p != m.to) - vid(where[u] != m.from)) * g.edge(e) * (to_[u] >= 0 ? 1 : 2);
                }
            }
        });
        vid delta = 0;
        for (auto& w : work_) {
            active.insert(active.end(), w.active.begin(), w.active.end());
            w.active.clear();
            delta += w.delta;
            w.delta = 0;
        }
        for (const Move& m : moves_) {
            where[m.v] = m.to;
            to_[m.v] = I(-1);
            locked_[m.v] = 1;
        }
        return delta / 2;
    }
};

inline double excess(const std::vector<vid>& pw, vid tvw, double ub) {
    const double ideal = static_cast<double>(tvw) / static_cast<double>(pw.size());
    const double top = static_cast<double>(*std::max_element(pw.begin(), pw.end()));
    return std::max(0.0, top / ideal - ub);
}

template <class I>
Array<I> kway_once(const Team& team, const Graph<I>& g, vid k, Method method, const Options& opt,
                   std::uint64_t seed, double& bal, vid& cut) {
    const double ub = 1.0 + opt.ufactor / 1000.0;
    const vid target = std::max<vid>(kCoarsest, 50 * k);
    const vid maxvw = std::max<vid>(1, static_cast<vid>(1.5 * static_cast<double>(g.tvw) /
                                                        static_cast<double>(target)));
    std::vector<Level<I>> levels;
    auto graph = [&](size_t l) -> const Graph<I>& { return l ? levels[l - 1].g : g; };
    while (graph(levels.size()).n > target) {
        const Graph<I>& f = graph(levels.size());
        Array<I> mate(f.n);
        match(team, f, maxvw, mix(seed + 0x9E3779B97F4A7C15ULL * (levels.size() + 1)), mate);
        const vid fn = f.n;
        levels.push_back(contract(team, f, mate));
        if (static_cast<double>(levels.back().g.n) > 0.9 * static_cast<double>(fn)) break;
    }

    const size_t L = levels.size();
    const WGraph cg = to_serial(graph(L));
    std::vector<std::vector<vid>> tries(static_cast<size_t>(kInitialTries));
    std::vector<std::pair<double, vid>> score(tries.size());
    team.each(kInitialTries, [&](vid t, vid) {
        Options o = opt;
        o.ncuts = 1;
        o.contig = false;
        o.seed = mix(seed + static_cast<std::uint64_t>(t));
        tries[t] = partition(cg, k, method, o);
        std::vector<vid> pw(static_cast<size_t>(k), 0);
        for (vid v = 0; v < cg.n; ++v) pw[tries[t][v]] += cg.vw[v];
        score[t] = {excess(pw, cg.tvw, ub), edge_cut(cg, tries[t])};
    });
    const size_t pick = std::min_element(score.begin(), score.end()) - score.begin();
    const std::vector<vid>& first = tries[pick];
    Array<I> where(cg.n);
    std::vector<vid> pw(static_cast<size_t>(k), 0);
    Refiner<I> refiner(team, L ? g.n : 0, k, g.tvw, ub, std::max<vid>(1, opt.niter / 2));
    for (vid v = 0; v < cg.n; ++v) {
        where[v] = I(first[v]);
        pw[first[v]] += cg.vw[v];
        bool boundary = false;
        for (vid e = cg.ptr[v]; e < cg.ptr[v + 1]; ++e) boundary |= first[cg.adj[e]] != first[v];
        if (boundary) refiner.active.push_back(I(v));
    }
    cut = score[pick].second;
    for (size_t l = L; l-- > 0;) {
        const Graph<I>& f = graph(l);
        const Array<I>& cmap = levels[l].cmap;
        const vid cn = levels[l].g.n, size = team.free_size(f.n), nb = Team::count(f.n, size);
        Array<char> boundary(cn);
        std::fill_n(boundary.p.get(), cn, char(0));
        for (I v : refiner.active) boundary[v] = 1;
        Array<I> fine(f.n);
        std::vector<std::vector<I>> active(static_cast<size_t>(nb));
        team.blocks(f.n, size, [&](vid lo, vid hi, vid b, vid) {
            for (vid v = lo; v < hi; ++v) {
                fine[v] = where[cmap[v]];
                if (boundary[cmap[v]]) active[b].push_back(I(v));
            }
        });
        where = std::move(fine);
        refiner.active.clear();
        for (const auto& a : active) refiner.active.insert(refiner.active.end(), a.begin(), a.end());
        levels.pop_back();
        refiner.run(f, where, pw, cut, l ? 0.75 : 0.25);
    }
    bal = excess(pw, g.tvw, ub);
    if (opt.contig || bal > 0) {
        const WGraph w = to_serial(g);
        const std::vector<double> tw(static_cast<size_t>(k),
                                     static_cast<double>(g.tvw) / static_cast<double>(k));
        detail::KWay K;
        K.where.assign(where.p.get(), where.p.get() + g.n);
        K.init(w, k);
        Rng rng(seed);
        if (opt.contig) detail::eliminate_components(w, K);
        if (detail::max_imbalance(K, tw) > ub) {
            detail::kway_balance(w, K, tw, ub, 10);
            detail::kway_refine(w, K, tw, ub, opt.niter, 0.0, rng);
        }
        for (vid v = 0; v < g.n; ++v) where[v] = I(K.where[v]);
        bal = excess(K.pw, g.tvw, ub);
        cut = cut_of(team, g, where);
    }
    return where;
}

template <class I>
Array<I> kway(const Team& team, const Graph<I>& g, vid k, Method method, const Options& opt) {
    if (g.n < kMinVertices || k < 2 || k > g.n / 100) {
        const auto labels = partition(to_serial(g), k, method, opt);
        Array<I> where(g.n);
        std::copy(labels.begin(), labels.end(), where.p.get());
        return where;
    }
    Array<I> best;
    double bestbal = 0.0;
    vid bestcut = 0;
    for (vid run = 0; run < std::max<vid>(1, opt.ncuts); ++run) {
        double bal = 0.0;
        vid cut = 0;
        auto where = kway_once(team, g, k, method, opt, mix(opt.seed + 104729 * std::uint64_t(run)), bal, cut);
        if (run == 0 || std::make_pair(bal, cut) < std::make_pair(bestbal, bestcut)) {
            best = std::move(where);
            bestbal = bal;
            bestcut = cut;
        }
    }
    return best;
}

// Same layout as the serial multilevel_order.
template <class I>
MultilevelOrder multilevel_order(const Team& team, const Graph<I>& full, vid nlev, vid k, vid minsep,
                                 Method method, const Options& opt) {
    const vid n = full.n;
    MultilevelOrder out;
    out.lev_ptr.push_back(0);
    out.dom_ptr.push_back(0);
    out.perm.resize(static_cast<size_t>(n));
    vid done = 0;
    std::vector<vid> remaining;  // empty at level 1, which takes every vertex
    minsep = std::max(minsep, k);
    vid left = n;
    for (vid level = 1; level < nlev && left > minsep; ++level) {
        Graph<I> local;
        if (level > 1) local = induced(team, full, remaining);
        const Graph<I>& sub = level > 1 ? local : full;
        Options lopt = opt;
        lopt.seed = opt.seed + static_cast<std::uint64_t>(level - 1) * 0x9E3779B97F4A7C15ULL;
        const Array<I> where = kway(team, sub, k, method, lopt);
        auto vertex = [&](vid v) { return level > 1 ? remaining[v] : v; };
        // count(b, p): vertices of block b inside part p; p == k counts the separator.
        const vid size = std::max(team.free_size(sub.n), k + 1), nb = Team::count(sub.n, size);
        std::vector<vid> count(static_cast<size_t>(nb * (k + 1)), 0);
        Array<char> sep(sub.n);
        team.blocks(sub.n, size, [&](vid lo, vid hi, vid b, vid) {
            vid* c = count.data() + b * (k + 1);
            for (vid v = lo; v < hi; ++v) {
                char s = 0;
                for (vid e = sub.ptr[v]; e < sub.ptr[v + 1] && !s; ++e) s = where[sub.adj[e]] != where[v];
                sep[v] = s;
                ++c[s ? k : vid(where[v])];
            }
        });
        std::vector<vid> end(static_cast<size_t>(k) + 1);
        vid pos = 0;
        for (vid p = 0; p <= k; ++p) {
            if (p == k) pos = 0;
            for (vid b = 0; b < nb; ++b) {
                const vid c = count[b * (k + 1) + p];
                count[b * (k + 1) + p] = pos;
                pos += c;
            }
            end[p] = pos;
        }
        const vid interior = end[k - 1], nsep = end[k];
        if (interior == 0) break;
        std::vector<vid> next(static_cast<size_t>(nsep));
        team.blocks(sub.n, size, [&](vid lo, vid hi, vid b, vid) {
            vid* c = count.data() + b * (k + 1);
            for (vid v = lo; v < hi; ++v) {
                if (sep[v]) next[c[k]++] = vertex(v);
                else out.perm[done + c[where[v]]++] = vertex(v);
            }
        });
        if (interior < sub.n)
            for (vid p = 0; p < k; ++p) out.dom_ptr.push_back(done + end[p]);
        done += interior;
        out.lev_ptr.push_back(done);
        remaining.swap(next);
        left = nsep;
    }
    if (out.lev_ptr.size() == 1) std::iota(out.perm.begin(), out.perm.end(), vid(0));
    else std::copy(remaining.begin(), remaining.end(), out.perm.begin() + done);
    if (out.lev_ptr.back() != n || out.lev_ptr.size() == 1) out.lev_ptr.push_back(n);
    return out;
}

} // namespace threaded
} // namespace part
} // namespace schurilu
