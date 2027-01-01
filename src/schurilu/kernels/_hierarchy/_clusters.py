"""Balanced Morton clusters with local point sets and shared bounding boxes."""
from __future__ import annotations

import numpy as np

from schurilu._params import check_int
from ._exchange import IndexExchange, Route, Team


def _morton(team, Z):
    high, low = team.maximum(team.checked("point range", lambda: np.stack(
        [np.max(Z, axis=0, initial=-np.inf), np.max(-Z, axis=0, initial=-np.inf)])))
    low = -low

    def interleave():
        span = high - low
        # Ignore constant dimensions. Interleave at most the sixteen widest
        # coordinates so that every selected axis gets at least three bits.
        dims = np.argsort(-span, kind="stable")[:16]
        dims = np.sort(dims[span[dims] > 0.])
        keys = np.zeros(len(Z), dtype=np.uint64)
        if len(dims):
            bits = min(52, 63//len(dims))
            # One unit for all axes keeps the clusters compact.
            scale = (Z[:, dims] - low[dims])/span.max()
            grid = (scale*((1 << bits)-1)).astype(np.uint64)
            for bit in range(bits):
                for d in range(len(dims)):
                    keys |= ((grid[:, d] >> bit) & 1) << (bit*len(dims) + d)
        return keys
    return team.checked("Morton keys", interleave)


def _cuts(count, parts):
    return np.arange(1, parts, dtype=np.intp)*count//parts


def _ordered_ids(team, Z, start, offsets):
    """Distributed regular-sample sort followed by exact leaf balancing."""
    morton = _morton(team, Z)
    p = team.size

    def sort():
        records = np.empty(len(Z), dtype=[("key", "u8"), ("index", "i8")])
        records["key"], records["index"] = morton, start + np.arange(len(Z))
        records.sort()
        take = np.unique(_cuts(len(records), p)) if len(records) else np.empty(0, dtype=int)
        return records, records[take]
    records, sample = team.checked("sorted keys", sort)
    if p == 1:
        return records["index"].copy()

    def split(parts):
        samples = np.sort(np.concatenate(parts))
        pivots = samples[_cuts(len(samples), p)]
        return np.split(records, np.searchsorted(records, pivots, side="right"))

    def merge(parts):
        return np.sort(np.concatenate(parts))
    pieces = team.checked("sorted keys", split, team.all(sample))
    bucket = team.checked("sorted keys", merge, team.exchange(pieces))
    begin = sum(team.all(len(bucket))[:team.rank])

    def balance():
        cuts = np.clip(np.asarray(offsets[1:-1]) - begin, 0, len(bucket))
        return np.split(bucket["index"], cuts)
    return team.checked("sorted keys", np.concatenate,
                        team.exchange(team.checked("sorted keys", balance)))


class ClusterTree:
    """Complete binary tree. Node 1 is the root. Children are 2t and 2t+1.

    A process owns whole leaves and every ancestor for which it owns the
    leftmost leaf. Only small geometry and topology descriptors are replicated.
    """

    def __init__(self, K, leaf_size):
        team = self.team = Team(getattr(K, "layout", None))

        def options():
            if not K.is_self or K.shape[0] < 1:
                raise ValueError("hierarchies require a nonempty self-covariance")
            return K.shape[0], K.X.shape[1], check_int(leaf_size, "leaf_size", 2)
        self.n, d, self.leaf_size = team.checked("tree dimensions", options)
        team.same((self.n, d, self.leaf_size), "tree dimensions")
        self.depth = ((self.n-1)//self.leaf_size).bit_length()
        L = self.leaves = 1 << self.depth
        cuts = team.checked("tree topology", lambda: np.arange(L+1, dtype=np.int64)*self.n//L)
        bound = (np.arange(team.size+1, dtype=np.int64)*L + team.size-1)//team.size
        self.offsets = tuple(map(int, cuts[bound]))
        start = 0 if team.rows is None else team.rows.start
        offsets = (0, self.n) if team.rows is None else team.rows.offsets
        self.scales = np.asarray(K.length_scale, dtype=float)
        self.ids = _ordered_ids(team, self._geometry(K.X), start, self.offsets)
        self.perm = IndexExchange(team, offsets, self.ids)
        self.X = self.perm.pull(K.X)
        self.start = self.offsets[team.rank]
        self.stop = self.offsets[team.rank+1]

        def topology():
            self.lo = np.zeros(2*L, dtype=np.int64)
            self.hi = np.zeros_like(self.lo)
            self.owners = np.zeros_like(self.lo)
            self.lo[L:], self.hi[L:] = cuts[:-1], cuts[1:]
            self.owners[L:] = np.arange(L)*team.size//L
            for t in reversed(range(1, L)):
                self.lo[t], self.hi[t] = self.lo[2*t], self.hi[2*t+1]
                self.owners[t] = self.owners[2*t]
            self.boxes = np.zeros((2*L, 2, d))
            return [tuple(t for t in range(1 << j, 2 << j) if self.owners[t] == team.rank)
                    for j in range(self.depth+1)]
        self.levels = team.checked("tree topology", topology)
        self.children = [Route(team, self.owners, (c for t in level for c in (2*t, 2*t+1)))
                         for level in self.levels[:-1]]
        self._bounds()

    def _geometry(self, X):
        """Coordinates in the metric of the kernel, up to a common power of two."""
        def scaled():
            Z = np.asarray(X, dtype=float)
            if self.scales.ndim:
                # The kernel depends on distances after division by these scales.
                fraction, exponent = np.frexp(self.scales)
                Z = np.ldexp(Z/fraction, exponent.min() - exponent)
            return Z, float(np.max(np.abs(Z), initial=0.))
        Z, largest = self.team.checked("cluster coordinates", scaled)
        largest = self.team.maximum(largest)
        return self.team.checked("cluster coordinates", np.ldexp, Z,
                                 -int(np.frexp(largest)[1]))

    def _bounds(self):
        team = self.team
        scaled = self._geometry(self.X)

        def leaf_bounds():
            boxes = np.empty((len(self.levels[-1]), 2, self.X.shape[1]))
            faces = np.empty(boxes.shape, dtype=np.int64)
            for j, leaf in enumerate(self.levels[-1]):
                values = scaled[self.slice(leaf)]
                boxes[j] = values.min(axis=0), values.max(axis=0)
                faces[j] = values.argmin(axis=0), values.argmax(axis=0)
                faces[j] += self.lo[leaf]
            return boxes, faces
        parts = team.all(team.checked("leaf bounding boxes", leaf_bounds))

        def merge():
            self.boxes[self.leaves:] = np.concatenate([b for b, _ in parts])
            self.faces = np.zeros(self.boxes.shape, dtype=np.int64)
            self.faces[self.leaves:] = np.concatenate([f for _, f in parts])
            for t in reversed(range(1, self.leaves)):
                a, b = self.boxes[2*t], self.boxes[2*t+1]
                self.boxes[t] = np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
                c, d = self.faces[2*t], self.faces[2*t+1]
                self.faces[t] = np.where(a[0] <= b[0], c[0], d[0]), np.where(a[1] >= b[1], c[1], d[1])
        team.checked("bounding boxes", merge)

    def slice(self, node):
        return slice(self.lo[node] - self.start, self.hi[node] - self.start)

    def samples(self, ordered_ids):
        """Return only specified Morton-ordered points to this rank."""
        return IndexExchange(self.team, self.offsets, ordered_ids).pull(self.X)

    def separated(self, t, s, eta):
        a, b = self.boxes[t], self.boxes[s]
        gap = np.maximum(0., np.maximum(a[0]-b[1], b[0]-a[1]))
        diam = max(np.linalg.norm(a[1]-a[0]), np.linalg.norm(b[1]-b[0]))
        dist = np.linalg.norm(gap)
        # Coincident points interact through one number.
        return not diam or dist > 0. and dist >= eta*diam

    def graded(self, t, partners):
        """Split partners until each part is a leaf or lies at least its own diameter from t."""
        box, parts = self.boxes[t], []
        nodes = np.asarray(partners, dtype=np.int64)
        while len(nodes):
            low, high = self.boxes[nodes, 0], self.boxes[nodes, 1]
            gap = np.maximum(0., np.maximum(box[0]-high, low-box[1]))
            size = np.linalg.norm(high-low, axis=1)
            dist = np.linalg.norm(gap, axis=1)
            done = (nodes >= self.leaves) | (size == 0.) | ((dist > 0.) & (dist >= size))
            parts.append(nodes[done])
            nodes = nodes[~done]
            nodes = np.concatenate((2*nodes, 2*nodes+1))
        return np.sort(np.concatenate(parts)) if parts else nodes

    @property
    def nbytes(self):
        return self.perm.nbytes + sum(a.nbytes for a in
            (self.ids, self.X, self.lo, self.hi, self.owners, self.boxes, self.faces,
             self.scales))
