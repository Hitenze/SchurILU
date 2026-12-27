"""Reusable exact predecessor neighborhoods for triangular kernel approximations."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from schurilu._params import check_int
from ._nystrom import _checked, _same


def _freeze(array):
    x = np.asarray(array)
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def _metric(K, metric):
    if metric not in ("euclidean", "scaled"):
        raise ValueError("metric must be 'euclidean' or 'scaled'")
    if metric == "scaled" and np.ndim(K.length_scale):
        return np.asarray(K.length_scale, dtype=float)
    return np.ones(K.X.shape[1])


def _options(K, neighbors, landmarks, metric, workers):
    if not getattr(K, "is_self", False) or not getattr(K, "is_symmetric", False):
        raise ValueError("expected a symmetric self-covariance")
    if not K.shape[0]:
        raise ValueError("a nonempty kernel is required")
    ids = np.asarray([] if landmarks is None else landmarks)
    if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu") or
            np.any(ids < 0) or np.any(ids >= K.shape[0]) or len(np.unique(ids)) != len(ids)):
        raise ValueError("landmarks must be distinct global indices")
    return (check_int(neighbors, "neighbors"), ids.astype(np.intp), metric,
            _metric(K, metric), check_int(workers, "workers", 1))


def _merge(best, nearest, start, d, ids):
    """Lexicographic top k. The global ID breaks all equal-distance ties."""
    end = start + len(d)
    values = np.concatenate((best[start:end], d), axis=1)
    columns = np.concatenate((nearest[start:end], np.broadcast_to(ids, d.shape)), axis=1)
    take = np.lexsort((columns, values), axis=1)[:, :best.shape[1]]
    best[start:end] = np.take_along_axis(values, take, axis=1)
    nearest[start:end] = np.take_along_axis(columns, take, axis=1)


def _origin(rows, X, landmarks, start):
    """Center narrow coordinate intervals before applying anisotropic scales."""
    def extrema():
        points = X
        if len(landmarks):
            points = X[~np.isin(np.arange(start, start + len(X)), landmarks)]
        return np.array([np.max(points, axis=0, initial=-np.inf),
                         -np.min(points, axis=0, initial=np.inf)], dtype=float)

    bounds = _checked(rows, "neighborhood bounds", extrema)
    high, negative_low = bounds if rows is None else rows.max(bounds)
    low = -negative_low
    # Subtraction is exact when both endpoints have the same sign and
    # differ by at most a factor of two. Leave wider intervals unchanged.
    with np.errstate(under="ignore"):
        return np.where(low >= .5*high, low, np.where(high <= .5*low, high, 0.))


def _search(X, ids, k, workers, scales=None):
    """Search normalized points, or use raw coordinates with explicit scales."""
    best = np.full((len(X), k), np.inf, dtype=float if scales is None else np.longdouble)
    nearest = np.full((len(X), k), -1, dtype=np.intp)

    def distances(q, points):
        if scales is None:
            return cdist(q, points)
        # No common scaling keeps the squared differences in FP64 range.
        # Take differences before dividing and avoid squaring tiny values.
        d = np.zeros((len(q), len(points)), dtype=np.longdouble)
        with np.errstate(over="raise", under="raise"):
            for axis, scale in enumerate(scales):
                dx = np.subtract(q[:, None, axis], points[None, :, axis], dtype=np.longdouble)
                np.hypot(d, dx / scale, out=d)
        return d

    def earlier(points, keys, begin=0, end=len(X)):
        if not k or not len(points) or begin == end:
            return
        if scales is not None:
            for start in range(begin, end, 96):
                q = X[start:min(end, start+96)]
                for i in range(0, len(points), 96):
                    d = distances(q, points[i:i+96])
                    _merge(best, nearest, start, d, keys[i:i+96])
            return
        tree = cKDTree(points)
        count = min(len(points), k+1)
        for start in range(begin, end, 512):
            q = X[start:min(end, start+512)]
            d, ix = tree.query(q, k=count, workers=workers)
            d = np.asarray(d).reshape(len(q), count)
            ix = np.asarray(ix).reshape(d.shape)
            if not np.isfinite(d).all():
                raise FloatingPointError("rescale coordinates for neighbor search")
            if count > k:
                # cKDTree can return an arbitrary subset on a tied boundary.
                # Resolve just these ties, one query at a time to bound storage.
                for j in np.flatnonzero(d[:, k-1] == d[:, k]):
                    radius = np.nextafter(d[j, k], np.inf)
                    tie = np.asarray(tree.query_ball_point(q[j], radius), dtype=np.intp)
                    lengths = cdist(q[j:j+1], points[tie])[0]
                    pick = np.lexsort((keys[tie], lengths))[:count]
                    ix[j], d[j] = tie[pick], lengths[pick]
            _merge(best, nearest, start, d, keys[ix])

    def local(begin, end):
        if end - begin <= 1 or not k:
            return
        if end - begin <= 96:
            points = X[begin:end]
            d = distances(points, points)
            if not np.isfinite(d).all():
                raise FloatingPointError("rescale coordinates for neighbor search")
            d[np.triu_indices(len(points))] = np.inf
            _merge(best, nearest, begin, d, ids[begin:end])
            return
        mid = (begin + end)//2
        earlier(X[begin:mid], ids[begin:mid], mid, end)
        local(begin, mid)
        local(mid, end)

    local(0, len(X))
    return best, nearest, earlier


class NeighborPattern:
    """Global support for local triangular rows. Padding uses -1 on the left.

    Each non-landmark row contains up to `neighbors` earlier non-landmark
    samples followed by its own global ID. Landmark rows are empty. Changing
    a length scale preserves the Euclidean geometry. A scaled metric binds
    its anisotropic scales as well.
    """

    def __init__(self, K, neighbors=16, *, landmarks=None, metric="euclidean", workers=1):
        rows = self.layout = getattr(K, "layout", None)
        args = _checked(rows, "neighborhood options", _options,
                        K, neighbors, landmarks, metric, workers)
        _same(rows, args, "neighborhood options")
        self.neighbors, landmarks, self.metric, scales, self.workers = args
        self.landmarks = _freeze(landmarks)
        self._scales = _freeze(scales)
        self.X = K.X
        n = self.n = K.shape[0]
        self.start = 0 if rows is None else rows.start
        k = min(self.neighbors, max(0, n-len(landmarks)-1))
        # A rounded division can map distinct nearby points to the same
        # coordinate when their common offset is large.
        origin = None
        if k and np.any(scales != 1.):
            origin = _origin(rows, self.X, landmarks, self.start)

        def select(start, size):
            ids = np.arange(start, start+size, dtype=np.intp)
            return ids[~np.isin(ids, landmarks)]

        def prepare():
            ids = select(self.start, len(self.X))
            raw = np.asarray(self.X, dtype=float)
            if len(landmarks):
                local = landmarks[(landmarks >= self.start) & (landmarks < self.start + len(raw))]
                raw = raw.copy()
                raw[local-self.start] = 0. if origin is None else origin
            if origin is not None:
                raw = raw - origin
            with np.errstate(over="ignore", under="ignore"):
                coords = raw / scales
            magnitude = np.abs(coords)
            largest = np.max(magnitude, initial=0.)
            if np.any((coords == 0.) & (raw != 0.)):
                largest = np.inf
            smallest = np.min(magnitude, where=magnitude != 0., initial=np.finfo(float).max)
            return ids, coords, np.array([largest, -smallest])
        ids, points, bounds = _checked(rows, "neighborhood coordinates", prepare)
        if rows is not None:
            bounds = rows.max(bounds)
        # Leave headroom for summing squared coordinates and for the square
        # of a one-ulp gap at the smallest nonzero coordinate. All partitions
        # must use the same units, including those with no rows.
        high, low = np.frexp(bounds)[1]
        power = min(int(high), int(low) + 450)
        fallback = not np.isfinite(bounds[0]) or high - power > 480
        points = self.X if fallback else np.ldexp(points, -power)
        best, closest, visit = _checked(rows, "local neighborhoods", _search,
                                        points[ids-self.start], ids, k, workers,
                                        scales if fallback else None)
        if rows is not None and k:
            from ._distributed import _ring

            def incoming(owner, coords):
                if owner < rows.rank and ids.size:
                    offset = rows.offsets[owner]
                    earlier = select(offset, len(coords))
                    visit(coords[earlier-offset], earlier)
            _ring(rows, points, incoming)

        def finish():
            closest[~np.isfinite(best)] = -1
            out = np.full((len(self.X), k+1), -1, dtype=np.intp)
            out[ids-self.start, :-1] = np.sort(closest, axis=1)
            out[ids-self.start, -1] = ids
            return _freeze(out), _freeze(np.sum(out >= 0, axis=1))
        self.indices, self.counts = _checked(rows, "neighborhood support", finish)

    @property
    def pattern_bytes(self) -> int:
        """Local index and scale storage, excluding the shared coordinate snapshot."""
        return sum(x.nbytes for x in (self.landmarks, self.indices, self.counts, self._scales))

    def check(self, K: Any):
        """Collectively reject a point, layout or metric mismatch before factorization."""
        def validate():
            layout = getattr(K, "layout", None)
            if self.layout is not layout and (self.layout is None or not self.layout.compatible(layout)):
                raise ValueError("kernel layout does not match the pattern")
            if (not K.is_self or not K.is_symmetric or self.n != K.shape[0] or
                    not np.array_equal(K.X, self.X)):
                raise ValueError("kernel coordinates do not match the pattern")
            if not np.array_equal(_metric(K, self.metric), self._scales):
                raise ValueError("scaled metric changed, rebuild the pattern")
        _checked(self.layout, "pattern compatibility", validate)


def neighbor_pattern(K: Any, neighbors: int = 16, *, landmarks=None,
                     metric: str = "euclidean", workers: int = 1) -> NeighborPattern:
    """Choose exact k-nearest predecessors without requesting a global distance matrix."""
    return NeighborPattern(K, neighbors, landmarks=landmarks, metric=metric, workers=workers)
