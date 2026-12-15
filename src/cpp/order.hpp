// Fill-reducing orderings: approximate minimum degree (AMD) and nested
// dissection (ND) on the pattern of A + A^T.
//
// Written for schurilu from the published algorithms:
//   P. Amestoy, T. Davis, I. Duff, "An approximate minimum degree ordering
//   algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996.
//   A. George, J. Liu, "An automatic nested dissection algorithm for
//   irregular finite element problems", SIAM J. Numer. Anal. 15(5), 1978.
//
// All orderings return perm with perm[k] = old index of the k-th row, so the
// reordered matrix is A[perm][:, perm].
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace schurilu {
namespace order {

using vid = std::int64_t;

// Undirected graph in CSR form, no self loops, no duplicate edges.
struct Graph {
    vid n = 0;
    std::vector<vid> ptr, adj;
    vid degree(vid i) const { return ptr[i + 1] - ptr[i]; }
};

// Pattern of A + A^T without the diagonal. Explicit zeros count as entries,
// as they do in the factorizations.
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

// George-Liu pseudo-peripheral starts, one reversal per component.
inline std::vector<vid> rcm(const Graph& g) {
    std::vector<vid> seeds(g.n), perm, queue, level(g.n, -1);
    std::vector<unsigned char> numbered(g.n);
    perm.reserve(g.n);
    queue.reserve(g.n);
    auto by_degree = [&](vid u, vid v) {
        return g.degree(u) == g.degree(v) ? u < v : g.degree(u) < g.degree(v);
    };
    // A counting sort keeps index order within each degree bucket.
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

// Approximate minimum degree on a quotient graph.
class Amd {
  public:
    // Orders the vertices of g; returns perm (new -> old).
    static std::vector<vid> run(const Graph& g, double dense_factor = 10.0) {
        Amd a(g, dense_factor);
        return a.order();
    }

  private:
    enum Status : char { VARIABLE, ELEMENT, ABSORBED, MERGED, DENSE };

    vid n_;
    std::vector<std::vector<vid>> A_;  // variable neighbours (variables)
    std::vector<std::vector<vid>> E_;  // variable neighbours (elements)
    std::vector<std::vector<vid>> L_;  // element lists (variables)
    std::vector<vid> nv_;              // supervariable weight (0 if merged)
    std::vector<vid> deg_;             // approximate external degree
    std::vector<vid> next_member_;
    std::vector<vid> last_member_;
    std::vector<Status> status_;
    // Degree buckets: doubly linked lists.
    std::vector<vid> head_, next_, prev_;
    vid mindeg_ = 0;
    // Workspace.
    std::vector<vid> w_;      // |Le \ Lp| for elements
    std::vector<vid> wstamp_; // stamp for w_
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
        if (dense_limit > g.n - 2) dense_limit = g.n;  // tiny graphs: none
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
        vid remaining = 0;  // total weight of uneliminated variables
        for (vid i = 0; i < n_; ++i) remaining += nv_[i];
        std::vector<vid> Lp;
        while (remaining > 0) {
            while (mindeg_ <= n_ && head_[mindeg_] < 0) ++mindeg_;
            vid p = head_[mindeg_];
            remove(p);
            vid nvp = nv_[p];
            remaining -= nvp;
            // Output p and its merged members.
            for (vid v = p; v >= 0; v = next_member_[v]) perm.push_back(v);

            // Build Lp = (A_p U Le for e in E_p) \ {p}, live variables only.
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

            // Pass 1: w(e) = |Le \ Lp| for elements next to Lp.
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

            // Pass 2: prune lists and update degrees.
            for (vid i : Lp) {
                auto& Ei = E_[i];
                vid esum = 0;
                std::size_t out = 0;
                for (vid e : Ei) {
                    if (status_[e] != ELEMENT) continue;
                    if (wstamp_[e] == ws && w_[e] == 0) {
                        // Aggressive absorption: Le is inside Lp.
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

            // Supervariable detection among Lp.
            detect_supervariables(Lp);

            // Re-insert, store element list.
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
                    // Merge j into i.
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

// Nested dissection by level structures, AMD on the small pieces.
class NestedDissection {
  public:
    static std::vector<vid> run(const Graph& g, vid leaf_size = 256) {
        NestedDissection nd(g, leaf_size);
        return nd.order();
    }

  private:
    const Graph& g_;
    vid leaf_;
    std::vector<vid> where_;  // current piece id of each vertex, -1 when ordered
    std::vector<vid> level_;
    std::vector<vid> queue_;
    std::vector<vid> local_;  // global -> local index for leaf ordering
    vid piece_counter_ = 0;

    NestedDissection(const Graph& g, vid leaf)
        : g_(g), leaf_(std::max<vid>(leaf, 8)), where_(g.n, 0), level_(g.n, -1),
          queue_(g.n), local_(g.n, -1) {}

    // BFS inside piece `id` from root; returns number of levels.
    // Visited vertices are stored in queue_[0..count).
    vid bfs(vid root, vid id, vid& count) {
        count = 0;
        queue_[count++] = root;
        level_[root] = 0;
        vid head = 0, nlev = 1;
        while (head < count) {
            vid v = queue_[head++];
            for (vid k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) {
                vid u = g_.adj[k];
                if (where_[u] != id || level_[u] >= 0) continue;
                level_[u] = level_[v] + 1;
                nlev = std::max(nlev, level_[u] + 1);
                queue_[count++] = u;
            }
        }
        return nlev;
    }
    void clear_levels(vid count) {
        for (vid k = 0; k < count; ++k) level_[queue_[k]] = -1;
    }
    vid piece_degree(vid v, vid id) const {
        vid d = 0;
        for (vid k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) d += where_[g_.adj[k]] == id;
        return d;
    }

    std::vector<vid> order() {
        // Depth-first: a piece is replaced on the stack by its separator (to
        // be emitted after both parts) and its two parts, so the final order
        // is part 1, part 2, separator at every level.
        struct Entry {
            bool emit;
            std::vector<vid> verts;
        };
        std::vector<Entry> stack;
        std::vector<vid> all(g_.n);
        std::iota(all.begin(), all.end(), 0);
        stack.push_back({false, std::move(all)});
        std::vector<vid> perm;
        perm.reserve(g_.n);
        auto emit = [&](const std::vector<vid>& b) { perm.insert(perm.end(), b.begin(), b.end()); };
        while (!stack.empty()) {
            Entry e = std::move(stack.back());
            stack.pop_back();
            if (e.verts.empty()) continue;
            if (e.emit) {
                emit(e.verts);
                continue;
            }
            vid id = ++piece_counter_;
            for (vid v : e.verts) where_[v] = id;
            if (static_cast<vid>(e.verts.size()) <= leaf_) {
                emit(order_leaf(e.verts, id));
                continue;
            }
            std::vector<std::vector<vid>> parts;
            std::vector<vid> sep;
            if (!split(e.verts, id, parts, sep)) {
                emit(order_leaf(e.verts, id));
                continue;
            }
            stack.push_back({true, std::move(sep)});
            for (auto it = parts.rbegin(); it != parts.rend(); ++it)
                stack.push_back({false, std::move(*it)});
        }
        return perm;
    }

    // Splits a piece into two parts and a vertex separator. A piece that is
    // not connected is split along its components instead (no separator).
    bool split(const std::vector<vid>& verts, vid id, std::vector<std::vector<vid>>& parts,
               std::vector<vid>& sep) {
        vid size = static_cast<vid>(verts.size());
        // Pseudo-peripheral root: start from a vertex of minimum degree.
        vid root = verts[0];
        vid best = piece_degree(root, id);
        for (vid v : verts) {
            vid d = piece_degree(v, id);
            if (d < best) { best = d; root = v; }
        }
        vid count = 0;
        vid nlev = bfs(root, id, count);
        for (int iter = 0; iter < 8; ++iter) {
            // Candidate: vertex of minimum degree in the last level.
            vid cand = -1, cd = 0;
            for (vid k = count - 1; k >= 0 && level_[queue_[k]] == nlev - 1; --k) {
                vid d = piece_degree(queue_[k], id);
                if (cand < 0 || d < cd) { cand = queue_[k]; cd = d; }
            }
            clear_levels(count);
            vid c2 = 0;
            vid nl2 = bfs(cand, id, c2);
            if (nl2 > nlev && c2 == count) {
                root = cand;
                nlev = nl2;
                count = c2;
                continue;
            }
            clear_levels(c2);
            count = 0;
            nlev = bfs(root, id, count);
            break;
        }
        if (count < size) {
            // Not connected: each component becomes its own piece.
            clear_levels(count);
            for (vid v : verts) {
                if (level_[v] >= 0) continue;
                vid c = 0;
                bfs(v, id, c);
                parts.emplace_back(queue_.begin(), queue_.begin() + c);
            }
            for (auto& part : parts)
                for (vid v : part) level_[v] = -1;
            return true;
        }
        if (nlev < 3) {
            clear_levels(count);
            return false;
        }
        // Middle level: first level where the cumulative count reaches half.
        std::vector<vid> lev_count(nlev, 0);
        for (vid k = 0; k < count; ++k) ++lev_count[level_[queue_[k]]];
        vid cum = 0, mid = 1;
        for (vid l = 0; l < nlev; ++l) {
            cum += lev_count[l];
            if (2 * cum >= size) { mid = l; break; }
        }
        mid = std::min(std::max<vid>(mid, 1), nlev - 2);
        // Separator: vertices in level mid that touch level mid + 1.
        parts.resize(2);
        auto& part1 = parts[0];
        auto& part2 = parts[1];
        for (vid k = 0; k < count; ++k) {
            vid v = queue_[k];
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
        clear_levels(count);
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
