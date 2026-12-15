"""Quotient-graph AMD and level-set nested dissection."""

from math import sqrt

import numpy as np


def graph(A):
    """Sorted adjacency lists of the undirected structural graph."""
    S = A.copy()
    S.data = np.ones(S.nnz, dtype=bool)
    S = (S + S.T).tocsr()
    S.setdiag(False)
    S.eliminate_zeros()
    S.sort_indices()
    return [S.indices[i:j].tolist() for i, j in zip(S.indptr, S.indptr[1:])]


def minimum_degree(adj, dense=10.):
    n = len(adj)
    threshold = max(16, int(dense * sqrt(n)))
    if threshold > n - 2:
        threshold = n
    deferred = [v for v, row in enumerate(adj) if len(row) > threshold]
    weight = [1] * n
    for v in deferred:
        weight[v] = 0

    neighbors = [[v for v in row if weight[v]] for row in adj]
    degree = [len(row) for row in neighbors]
    buckets = [{} for _ in range(n + 1)]
    members = [[v] for v in range(n)]
    incident = [[] for _ in range(n)]
    elements = {}
    for v in range(n):
        if weight[v]:
            buckets[degree[v]][v] = None
    result = []
    remaining = n - len(deferred)
    best = 0

    while remaining:
        while not buckets[best]:
            best += 1
        p, _ = buckets[best].popitem()
        result.extend(members[p])
        remaining -= weight[p]
        weight[p] = 0

        # Absorb elements incident on p into the new element.
        front = {}
        for e in incident[p]:
            front.update(dict.fromkeys(v for v in elements.pop(e, ()) if weight[v]))
        front.update(dict.fromkeys(v for v in neighbors[p] if weight[v]))
        total = sum(weight[v] for v in front)
        external = {}
        for v in front:
            del buckets[degree[v]][v]
            for e in incident[v]:
                if e in elements:
                    if e not in external:
                        external[e] = sum(weight[u] for u in elements[e])
                    external[e] -= weight[v]
        for e, count in external.items():
            if count == 0:
                del elements[e]

        for v in front:
            edges = [e for e in incident[v] if e in elements]
            row = [u for u in neighbors[v] if weight[u] and u not in front]
            outside = sum(external[e] for e in edges) + sum(weight[u] for u in row)
            others = total - weight[v]
            degree[v] = min(remaining - weight[v], others + min(degree[v], outside))
            incident[v] = edges + [p]
            neighbors[v] = row

        # Variables with identical quotient-graph adjacency form one supervariable.
        representatives = {}
        for v in sorted(front):
            key = frozenset(incident[v]), frozenset(neighbors[v])
            u = representatives.setdefault(key, v)
            if u != v:
                members[u].extend(members[v])
                weight[u] += weight[v]
                degree[u] = max(0, degree[u] - weight[v])
                weight[v] = 0
        elements[p] = [v for v in front if weight[v]]
        for v in elements[p]:
            best = min(best, degree[v])
            buckets[degree[v]][v] = None

    return result + deferred


def _levels(adj, root, vertices):
    levels, seen = [[root]], {root}
    while True:
        layer = []
        for v in levels[-1]:
            for u in adj[v]:
                if u in vertices and u not in seen:
                    seen.add(u)
                    layer.append(u)
        if not layer:
            return levels, seen
        levels.append(layer)


def _split(adj, nodes):
    vertices = set(nodes)

    def degree(v):
        return sum(u in vertices for u in adj[v])

    levels, seen = _levels(adj, min(nodes, key=degree), vertices)
    if len(seen) < len(nodes):
        parts = []
        for v in nodes:
            if v in vertices:
                component, seen = _levels(adj, v, vertices)
                parts.append([u for layer in component for u in layer])
                vertices.difference_update(seen)
        return parts, []

    for _ in range(8):
        root = min(reversed(levels[-1]), key=degree)
        candidate, _ = _levels(adj, root, vertices)
        if len(candidate) <= len(levels):
            break
        levels = candidate
    if len(levels) < 3:
        return [], []

    mid, size = 0, len(levels[0])
    while 2 * size < len(nodes):
        mid += 1
        size += len(levels[mid])
    mid = max(1, min(mid, len(levels) - 2))
    left = [v for layer in levels[:mid] for v in layer]
    right = [v for layer in levels[mid + 1:] for v in layer]
    boundary = set(levels[mid + 1])
    separator = []
    for v in levels[mid]:
        (separator if not boundary.isdisjoint(adj[v]) else left).append(v)
    return [left, right], separator


def dissect(adj, leaf_size):
    stack = [(False, list(range(len(adj))))]
    result = []
    while stack:
        emit, nodes = stack.pop()
        if emit:
            result.extend(nodes)
            continue
        if len(nodes) > max(8, leaf_size):
            parts, sep = _split(adj, nodes)
            if parts:
                stack.append((True, sep))
                stack.extend((False, part) for part in reversed(parts))
                continue
        local = {v: i for i, v in enumerate(nodes)}
        subgraph = [[local[u] for u in adj[v] if u in local] for v in nodes]
        result.extend(nodes[i] for i in minimum_degree(subgraph))
    return result
