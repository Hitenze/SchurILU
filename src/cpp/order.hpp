//   P. Amestoy, T. Davis, I. Duff, "An approximate minimum degree ordering
//   algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996.
//   A. George, J. Liu, "An automatic nested dissection algorithm for
//   irregular finite element problems", SIAM J. Numer. Anal. 15(5), 1978.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

namespace schurilu {
namespace order {

using vid = std::int64_t;

struct Graph {
    vid n = 0;
    std::vector<vid> ptr, adj;
    vid degree(vid i) const { return ptr[i + 1] - ptr[i]; }
};

// Optional parallel loop for the ordering and partitioning code: each(count, f) calls
// f(i) once for every i in [0, count), possibly on several threads. Without one (or with
// one thread) everything runs serially. Every use splits work into pieces whose results
// are combined in a fixed order, so the output never depends on the thread count.
struct Par {
    std::function<void(vid, const std::function<void(vid)>&)> each;
    vid threads = 1;

    bool active() const { return each && threads > 1; }
    template <class F> void run(vid count, const F& f) const {
        if (active() && count > 1) each(count, std::function<void(vid)>(f));
        else
            for (vid i = 0; i < count; ++i) f(i);
    }
    // Number of contiguous pieces to split `n` items into, at least `grain` items each.
    vid pieces(vid n, vid grain) const {
        if (!active()) return 1;
        return std::max<vid>(1, std::min<vid>(4 * threads, n / std::max<vid>(grain, 1)));
    }
};

template <class I>
Graph symmetric_pattern(vid n, const I* Ap, const I* Aj, const Par* par);

template <class I>
Graph symmetric_pattern(vid n, const I* Ap, const I* Aj) {
    std::vector<vid> count(n + 1, 0);
    for (vid i = 0; i < n; ++i)
        for (I k = Ap[i]; k < Ap[i + 1]; ++k) {
            vid j = static_cast<vid>(Aj[k]);
            if (j == i || j < 0 || j >= n) continue;
            ++count[i + 1];
            ++count[j + 1];
        }
    for (vid i = 0; i < n; ++i) count[i + 1] += count[i];
    std::vector<vid> raw(count[n]);
    std::vector<vid> pos(count.begin(), count.end() - 1);
    for (vid i = 0; i < n; ++i)
        for (I k = Ap[i]; k < Ap[i + 1]; ++k) {
            vid j = static_cast<vid>(Aj[k]);
            if (j == i || j < 0 || j >= n) continue;
            raw[pos[i]++] = j;
            raw[pos[j]++] = i;
        }
    Graph g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    g.adj.reserve(raw.size());
    std::vector<vid> mark(n, -1);
    for (vid i = 0; i < n; ++i) {
        for (vid k = count[i]; k < count[i + 1]; ++k) {
            vid j = raw[k];
            if (mark[j] != i) {
                mark[j] = i;
                g.adj.push_back(j);
            }
        }
        std::sort(g.adj.begin() + static_cast<std::ptrdiff_t>(g.ptr[i]), g.adj.end());
        g.ptr[i + 1] = static_cast<vid>(g.adj.size());
    }
    return g;
}

// Same graph as the serial version: each row's neighbours, without duplicates or the
// diagonal, in ascending order. The rows are sorted and deduplicated in parallel.
template <class I>
Graph symmetric_pattern(vid n, const I* Ap, const I* Aj, const Par* par) {
    if (!par || !par->active() || n < 16384) return symmetric_pattern<I>(n, Ap, Aj);
    std::vector<vid> count(n + 1, 0);
    for (vid i = 0; i < n; ++i)
        for (I k = Ap[i]; k < Ap[i + 1]; ++k) {
            vid j = static_cast<vid>(Aj[k]);
            if (j == i || j < 0 || j >= n) continue;
            ++count[i + 1];
            ++count[j + 1];
        }
    for (vid i = 0; i < n; ++i) count[i + 1] += count[i];
    std::vector<vid> raw(count[n]);
    std::vector<vid> pos(count.begin(), count.end() - 1);
    for (vid i = 0; i < n; ++i)
        for (I k = Ap[i]; k < Ap[i + 1]; ++k) {
            vid j = static_cast<vid>(Aj[k]);
            if (j == i || j < 0 || j >= n) continue;
            raw[pos[i]++] = j;
            raw[pos[j]++] = i;
        }
    std::vector<vid> length(n);
    const vid pieces = par->pieces(n, 4096);
    par->run(pieces, [&](vid t) {
        for (vid i = n * t / pieces; i < n * (t + 1) / pieces; ++i) {
            auto first = raw.begin() + static_cast<std::ptrdiff_t>(count[i]);
            auto last = raw.begin() + static_cast<std::ptrdiff_t>(count[i + 1]);
            std::sort(first, last);
            length[i] = static_cast<vid>(std::unique(first, last) - first);
        }
    });
    Graph g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    for (vid i = 0; i < n; ++i) g.ptr[i + 1] = g.ptr[i] + length[i];
    g.adj.resize(static_cast<size_t>(g.ptr[n]));
    par->run(pieces, [&](vid t) {
        for (vid i = n * t / pieces; i < n * (t + 1) / pieces; ++i)
            std::copy_n(raw.begin() + static_cast<std::ptrdiff_t>(count[i]), length[i],
                        g.adj.begin() + static_cast<std::ptrdiff_t>(g.ptr[i]));
    });
    return g;
}

inline std::vector<vid> rcm(const Graph& g) {
    std::vector<vid> seeds(g.n), perm, queue, level(g.n, -1);
    std::vector<unsigned char> numbered(g.n);
    perm.reserve(g.n);
    queue.reserve(g.n);
    auto by_degree = [&](vid u, vid v) {
        return g.degree(u) == g.degree(v) ? u < v : g.degree(u) < g.degree(v);
    };
    std::vector<vid> offsets(g.n + 1);
    for (vid v = 0; v < g.n; ++v) ++offsets[g.degree(v) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    for (vid v = 0; v < g.n; ++v) seeds[offsets[g.degree(v)]++] = v;
    for (vid root : seeds) {
        if (numbered[root]) continue;
        vid previous = -1;
        while (true) {
            queue.clear();
            queue.push_back(root);
            level[root] = 0;
            for (size_t head = 0; head < queue.size(); ++head) {
                vid u = queue[head];
                for (vid k = g.ptr[u]; k < g.ptr[u + 1]; ++k) {
                    vid v = g.adj[k];
                    if (level[v] >= 0) continue;
                    level[v] = level[u] + 1;
                    queue.push_back(v);
                }
            }
            vid last = level[queue.back()], next = queue.back();
            for (auto i = queue.rbegin(); i != queue.rend() && level[*i] == last; ++i)
                if (by_degree(*i, next)) next = *i;
            for (vid v : queue) level[v] = -1;
            if (last <= previous || last == 0) break;
            root = next;
            previous = last;
        }

        size_t first = perm.size();
        numbered[root] = true;
        perm.push_back(root);
        for (size_t head = first; head < perm.size(); ++head) {
            vid u = perm[head];
            size_t begin = perm.size();
            for (vid k = g.ptr[u]; k < g.ptr[u + 1]; ++k) {
                vid v = g.adj[k];
                if (numbered[v]) continue;
                numbered[v] = true;
                perm.push_back(v);
            }
            std::sort(perm.begin() + begin, perm.end(), by_degree);
        }
        std::reverse(perm.begin() + first, perm.end());
    }
    return perm;
}

class Amd {
  public:
    static std::vector<vid> run(const Graph& g, double dense_factor = 10.0) {
        Amd a(g, dense_factor);
        return a.order();
    }

  private:
    enum Status : char { VARIABLE, ELEMENT, ABSORBED, MERGED, DENSE };

    vid n_;
    std::vector<std::vector<vid>> A_;
    std::vector<std::vector<vid>> E_;
    std::vector<std::vector<vid>> L_;
    std::vector<vid> nv_;
    std::vector<vid> deg_;
    std::vector<vid> next_member_;
    std::vector<vid> last_member_;
    std::vector<Status> status_;
    std::vector<vid> head_, next_, prev_;
    vid mindeg_ = 0;
    std::vector<vid> w_;
    std::vector<vid> wstamp_;
    std::vector<vid> mark_;
    vid stamp_ = 0;
    std::vector<vid> dense_;

    Amd(const Graph& g, double dense_factor)
        : n_(g.n), A_(g.n), E_(g.n), L_(g.n), nv_(g.n, 1), deg_(g.n, 0),
          next_member_(g.n, -1), last_member_(g.n), status_(g.n, VARIABLE),
          head_(g.n + 1, -1), next_(g.n, -1), prev_(g.n, -1), w_(g.n, 0),
          wstamp_(g.n, -1), mark_(g.n, -1) {
        vid dense_limit = static_cast<vid>(
            std::max(16.0, dense_factor * std::sqrt(static_cast<double>(g.n))));
        if (dense_limit > g.n - 2) dense_limit = g.n;
        for (vid i = 0; i < n_; ++i) {
            last_member_[i] = i;
            if (g.degree(i) > dense_limit) {
                status_[i] = DENSE;
                nv_[i] = 0;
                dense_.push_back(i);
            }
        }
        for (vid i = 0; i < n_; ++i) {
            if (status_[i] == DENSE) continue;
            auto& a = A_[i];
            for (vid k = g.ptr[i]; k < g.ptr[i + 1]; ++k)
                if (status_[g.adj[k]] != DENSE) a.push_back(g.adj[k]);
            deg_[i] = static_cast<vid>(a.size());
            insert(i);
        }
    }

    void insert(vid i) {
        vid d = deg_[i];
        next_[i] = head_[d];
        prev_[i] = -1;
        if (head_[d] >= 0) prev_[head_[d]] = i;
        head_[d] = i;
        if (d < mindeg_) mindeg_ = d;
    }
    void remove(vid i) {
        if (prev_[i] >= 0) next_[prev_[i]] = next_[i];
        else head_[deg_[i]] = next_[i];
        if (next_[i] >= 0) prev_[next_[i]] = prev_[i];
    }
    vid new_stamp() {
        if (++stamp_ == INT64_MAX) {
            std::fill(mark_.begin(), mark_.end(), -1);
            std::fill(wstamp_.begin(), wstamp_.end(), -1);
            stamp_ = 0;
        }
        return stamp_;
    }

    std::vector<vid> order() {
        std::vector<vid> perm;
        perm.reserve(n_);
        vid remaining = 0;
        for (vid i = 0; i < n_; ++i) remaining += nv_[i];
        std::vector<vid> Lp;
        while (remaining > 0) {
            while (mindeg_ <= n_ && head_[mindeg_] < 0) ++mindeg_;
            vid p = head_[mindeg_];
            remove(p);
            vid nvp = nv_[p];
            remaining -= nvp;
            for (vid v = p; v >= 0; v = next_member_[v]) perm.push_back(v);

            vid s = new_stamp();
            mark_[p] = s;
            Lp.clear();
            vid lp_weight = 0;
            auto take = [&](vid v) {
                if (mark_[v] == s || status_[v] != VARIABLE || nv_[v] == 0) return;
                mark_[v] = s;
                Lp.push_back(v);
                lp_weight += nv_[v];
            };
            for (vid e : E_[p]) {
                if (status_[e] != ELEMENT) continue;
                for (vid v : L_[e]) take(v);
                status_[e] = ABSORBED;
                std::vector<vid>().swap(L_[e]);
            }
            for (vid v : A_[p]) take(v);
            std::vector<vid>().swap(A_[p]);
            std::vector<vid>().swap(E_[p]);
            status_[p] = ELEMENT;
            nv_[p] = 0;

            vid ws = new_stamp();
            for (vid i : Lp) {
                remove(i);
                for (vid e : E_[i]) {
                    if (status_[e] != ELEMENT) continue;
                    if (wstamp_[e] != ws) {
                        wstamp_[e] = ws;
                        vid t = 0;
                        for (vid v : L_[e])
                            if (status_[v] == VARIABLE) t += nv_[v];
                        w_[e] = t;
                    }
                    w_[e] -= nv_[i];
                }
            }

            for (vid i : Lp) {
                auto& Ei = E_[i];
                vid esum = 0;
                std::size_t out = 0;
                for (vid e : Ei) {
                    if (status_[e] != ELEMENT) continue;
                    if (wstamp_[e] == ws && w_[e] == 0) {
                        status_[e] = ABSORBED;
                        std::vector<vid>().swap(L_[e]);
                        continue;
                    }
                    if (wstamp_[e] == ws) esum += w_[e];
                    Ei[out++] = e;
                }
                Ei.resize(out);
                Ei.push_back(p);
                auto& Ai = A_[i];
                vid asum = 0;
                out = 0;
                for (vid v : Ai) {
                    if (status_[v] != VARIABLE || nv_[v] == 0 || mark_[v] == s) continue;
                    asum += nv_[v];
                    Ai[out++] = v;
                }
                Ai.resize(out);
                vid others = lp_weight - nv_[i];
                vid d = std::min({remaining - nv_[i], deg_[i] + others, asum + others + esum});
                deg_[i] = std::max<vid>(d, 0);
            }

            detect_supervariables(Lp);

            std::vector<vid> kept;
            kept.reserve(Lp.size());
            for (vid i : Lp) {
                if (nv_[i] == 0) continue;
                kept.push_back(i);
                if (deg_[i] < mindeg_) mindeg_ = deg_[i];
                insert(i);
            }
            L_[p] = std::move(kept);
        }
        for (vid d : dense_) perm.push_back(d);
        return perm;
    }

    void detect_supervariables(const std::vector<vid>& Lp) {
        if (Lp.size() < 2) return;
        std::vector<std::pair<std::uint64_t, vid>> keys;
        keys.reserve(Lp.size());
        for (vid i : Lp) {
            std::uint64_t h = 0;
            for (vid e : E_[i]) h += static_cast<std::uint64_t>(e) * 0x9E3779B97F4A7C15ULL + 1;
            for (vid v : A_[i]) h += static_cast<std::uint64_t>(v) * 0xC2B2AE3D27D4EB4FULL + 7;
            h ^= (E_[i].size() << 32) ^ A_[i].size();
            keys.emplace_back(h, i);
        }
        std::sort(keys.begin(), keys.end());
        std::size_t a = 0;
        while (a < keys.size()) {
            std::size_t b = a + 1;
            while (b < keys.size() && keys[b].first == keys[a].first) ++b;
            for (std::size_t x = a; x < b; ++x) {
                vid i = keys[x].second;
                if (nv_[i] == 0) continue;
                for (std::size_t y = x + 1; y < b; ++y) {
                    vid j = keys[y].second;
                    if (nv_[j] == 0) continue;
                    if (!same_lists(i, j)) continue;
                    nv_[i] += nv_[j];
                    deg_[i] -= nv_[j];
                    if (deg_[i] < 0) deg_[i] = 0;
                    nv_[j] = 0;
                    status_[j] = MERGED;
                    next_member_[last_member_[i]] = j;
                    last_member_[i] = last_member_[j];
                    std::vector<vid>().swap(A_[j]);
                    std::vector<vid>().swap(E_[j]);
                }
            }
            a = b;
        }
    }

    bool same_lists(vid i, vid j) {
        if (E_[i].size() != E_[j].size() || A_[i].size() != A_[j].size()) return false;
        vid s = new_stamp();
        for (vid e : E_[i]) mark_[e] = s;
        for (vid e : E_[j])
            if (mark_[e] != s) return false;
        s = new_stamp();
        for (vid v : A_[i]) mark_[v] = s;
        for (vid v : A_[j])
            if (mark_[v] != s) return false;
        return true;
    }
};

// Nested dissection. Pieces separated by a separator share no edge, so they can be
// ordered independently: `run` with a parallel `for_each` splits the top pieces
// breadth-first, one task per piece and round, then orders each remaining piece in its
// own task. Every piece's ordering is the same as in a serial run, and the pieces are
// concatenated in the serial order (first part, ..., last part, separator), so the
// permutation does not depend on the number of threads.
class NestedDissection {
  public:
    static std::vector<vid> run(const Graph& g, vid leaf_size = 256) {
        return run(g, leaf_size, 1, [](vid count, auto&& f) {
            for (vid i = 0; i < count; ++i) f(i);
        });
    }

    // for_each(count, f) calls f(i) once for every i in [0, count), possibly in parallel.
    // Splitting goes breadth-first until there are about 4 * tasks pending pieces.
    template <class ForEach>
    static std::vector<vid> run(const Graph& g, vid leaf_size, vid tasks, ForEach for_each) {
        NestedDissection nd(g, leaf_size);
        return nd.order(std::max<vid>(tasks, 1), for_each);
    }

  private:
    struct Node {
        std::vector<vid> verts;           // the piece; after a split, its separator
        std::vector<vid> perm;            // ordering of a finished piece
        std::vector<std::size_t> parts;   // child nodes of a split piece, in order
        bool split = false;
    };

    const Graph& g_;
    vid leaf_;
    // Indexed by vertex; a piece only touches its own vertices (and reads where_ of
    // neighbours, which belong to the same piece or to an earlier separator).
    std::vector<vid> where_;
    std::vector<vid> level_;
    std::vector<vid> local_;
    std::atomic<vid> piece_counter_{0};

    NestedDissection(const Graph& g, vid leaf)
        : g_(g), leaf_(std::max<vid>(leaf, 8)), where_(g.n, 0), level_(g.n, -1),
          local_(g.n, -1) {}

    vid new_id() { return piece_counter_.fetch_add(1, std::memory_order_relaxed) + 1; }

    vid bfs(vid root, vid id, vid& count, std::vector<vid>& queue) {
        count = 0;
        queue[count++] = root;
        level_[root] = 0;
        vid head = 0, nlev = 1;
        while (head < count) {
            vid v = queue[head++];
            for (vid k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) {
                vid u = g_.adj[k];
                if (where_[u] != id || level_[u] >= 0) continue;
                level_[u] = level_[v] + 1;
                nlev = std::max(nlev, level_[u] + 1);
                queue[count++] = u;
            }
        }
        return nlev;
    }
    void clear_levels(vid count, const std::vector<vid>& queue) {
        for (vid k = 0; k < count; ++k) level_[queue[k]] = -1;
    }
    vid piece_degree(vid v, vid id) const {
        vid d = 0;
        for (vid k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) d += where_[g_.adj[k]] == id;
        return d;
    }

    // One step on a piece: order it if it is a leaf (or cannot be split), else split it
    // into parts and a separator. Returns true when the piece was split.
    bool step(const std::vector<vid>& verts, std::vector<std::vector<vid>>& parts,
              std::vector<vid>& sep, std::vector<vid>& perm) {
        if (verts.empty()) return false;
        const vid id = new_id();
        for (vid v : verts) where_[v] = id;
        if (static_cast<vid>(verts.size()) <= leaf_ || !split(verts, id, parts, sep)) {
            parts.clear();
            sep.clear();
            perm = order_leaf(verts, id);
            return false;
        }
        return true;
    }

    // Depth-first ordering of one piece: parts in order, then the separator.
    std::vector<vid> order_piece(std::vector<vid> verts) {
        struct Entry {
            bool emit;
            std::vector<vid> verts;
        };
        std::vector<Entry> stack;
        stack.push_back({false, std::move(verts)});
        std::vector<vid> perm;
        while (!stack.empty()) {
            Entry e = std::move(stack.back());
            stack.pop_back();
            if (e.verts.empty()) continue;
            if (e.emit) {
                perm.insert(perm.end(), e.verts.begin(), e.verts.end());
                continue;
            }
            std::vector<std::vector<vid>> parts;
            std::vector<vid> sep, leaf;
            if (!step(e.verts, parts, sep, leaf)) {
                perm.insert(perm.end(), leaf.begin(), leaf.end());
                continue;
            }
            stack.push_back({true, std::move(sep)});
            for (auto it = parts.rbegin(); it != parts.rend(); ++it)
                stack.push_back({false, std::move(*it)});
        }
        return perm;
    }

    template <class ForEach> std::vector<vid> order(vid tasks, ForEach for_each) {
        std::vector<Node> nodes(1);
        nodes[0].verts.resize(g_.n);
        std::iota(nodes[0].verts.begin(), nodes[0].verts.end(), 0);
        std::vector<std::size_t> pending{0};
        if (tasks > 1) {
            // Breadth-first rounds while there are too few pieces to keep the tasks busy.
            while (!pending.empty() && static_cast<vid>(pending.size()) < 4 * tasks) {
                const vid count = static_cast<vid>(pending.size());
                std::vector<std::vector<std::vector<vid>>> parts(count);
                std::vector<std::vector<vid>> seps(count);
                for_each(count, [&](vid t) {
                    Node& node = nodes[pending[t]];
                    if (step(node.verts, parts[t], seps[t], node.perm)) node.split = true;
                });
                std::vector<std::size_t> next;
                for (vid t = 0; t < count; ++t) {
                    const std::size_t at = pending[t];
                    if (!nodes[at].split) continue;
                    nodes[at].verts = std::move(seps[t]);
                    for (auto& part : parts[t]) {
                        if (part.empty()) continue;
                        nodes[at].parts.push_back(nodes.size());
                        next.push_back(nodes.size());
                        nodes.emplace_back();
                        nodes.back().verts = std::move(part);
                    }
                }
                pending = std::move(next);
            }
        }
        for_each(static_cast<vid>(pending.size()), [&](vid t) {
            Node& node = nodes[pending[t]];
            node.perm = order_piece(std::move(node.verts));
            node.verts.clear();
            node.split = false;
        });
        std::vector<vid> perm;
        perm.reserve(g_.n);
        // Concatenate depth-first, as order_piece would have.
        std::vector<std::pair<std::size_t, bool>> stack{{0, false}};
        while (!stack.empty()) {
            auto [at, emit] = stack.back();
            stack.pop_back();
            Node& node = nodes[at];
            if (!node.split) {
                perm.insert(perm.end(), node.perm.begin(), node.perm.end());
            } else if (emit) {
                perm.insert(perm.end(), node.verts.begin(), node.verts.end());
            } else {
                stack.push_back({at, true});
                for (auto it = node.parts.rbegin(); it != node.parts.rend(); ++it)
                    stack.push_back({*it, false});
            }
        }
        return perm;
    }

    bool split(const std::vector<vid>& verts, vid id, std::vector<std::vector<vid>>& parts,
               std::vector<vid>& sep) {
        std::vector<vid> queue(verts.size());
        vid size = static_cast<vid>(verts.size());
        vid root = verts[0];
        vid best = piece_degree(root, id);
        for (vid v : verts) {
            vid d = piece_degree(v, id);
            if (d < best) { best = d; root = v; }
        }
        vid count = 0;
        vid nlev = bfs(root, id, count, queue);
        for (int iter = 0; iter < 8; ++iter) {
            vid cand = -1, cd = 0;
            for (vid k = count - 1; k >= 0 && level_[queue[k]] == nlev - 1; --k) {
                vid d = piece_degree(queue[k], id);
                if (cand < 0 || d < cd) { cand = queue[k]; cd = d; }
            }
            clear_levels(count, queue);
            vid c2 = 0;
            vid nl2 = bfs(cand, id, c2, queue);
            if (nl2 > nlev && c2 == count) {
                root = cand;
                nlev = nl2;
                count = c2;
                continue;
            }
            clear_levels(c2, queue);
            count = 0;
            nlev = bfs(root, id, count, queue);
            break;
        }
        if (count < size) {
            clear_levels(count, queue);
            for (vid v : verts) {
                if (level_[v] >= 0) continue;
                vid c = 0;
                bfs(v, id, c, queue);
                parts.emplace_back(queue.begin(), queue.begin() + c);
            }
            for (auto& part : parts)
                for (vid v : part) level_[v] = -1;
            return true;
        }
        if (nlev < 3) {
            clear_levels(count, queue);
            return false;
        }
        std::vector<vid> lev_count(nlev, 0);
        for (vid k = 0; k < count; ++k) ++lev_count[level_[queue[k]]];
        vid cum = 0, mid = 1;
        for (vid l = 0; l < nlev; ++l) {
            cum += lev_count[l];
            if (2 * cum >= size) { mid = l; break; }
        }
        mid = std::min(std::max<vid>(mid, 1), nlev - 2);
        parts.resize(2);
        auto& part1 = parts[0];
        auto& part2 = parts[1];
        for (vid k = 0; k < count; ++k) {
            vid v = queue[k];
            vid l = level_[v];
            if (l < mid) part1.push_back(v);
            else if (l > mid) part2.push_back(v);
            else {
                bool touches = false;
                for (vid q = g_.ptr[v]; q < g_.ptr[v + 1]; ++q) {
                    vid u = g_.adj[q];
                    if (where_[u] == id && level_[u] == mid + 1) { touches = true; break; }
                }
                if (touches) sep.push_back(v);
                else part1.push_back(v);
            }
        }
        clear_levels(count, queue);
        return !sep.empty();
    }

    std::vector<vid> order_leaf(const std::vector<vid>& verts, vid id) {
        vid m = static_cast<vid>(verts.size());
        for (vid k = 0; k < m; ++k) local_[verts[k]] = k;
        Graph sub;
        sub.n = m;
        sub.ptr.assign(m + 1, 0);
        for (vid k = 0; k < m; ++k) {
            vid v = verts[k];
            for (vid q = g_.ptr[v]; q < g_.ptr[v + 1]; ++q) {
                vid u = g_.adj[q];
                if (where_[u] == id) sub.adj.push_back(local_[u]);
            }
            sub.ptr[k + 1] = static_cast<vid>(sub.adj.size());
        }
        std::vector<vid> p = Amd::run(sub);
        std::vector<vid> out(m);
        for (vid k = 0; k < m; ++k) out[k] = verts[p[k]];
        for (vid v : verts) {
            local_[v] = -1;
            where_[v] = -1;
        }
        return out;
    }
};

}  // namespace order
}  // namespace schurilu
