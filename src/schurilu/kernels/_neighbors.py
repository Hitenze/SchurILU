"""Reusable exact predecessor neighborhoods for triangular kernel approximations."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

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


def _search(X, ids, k, workers, scales, units=None):
    """Nearest earlier points of raw coordinates with explicit scales.

    `units` is the origin and the power of two that normalize the scaled
    coordinates for a tree. Without it all distances are formed, in a wider type.
    """
    best = np.full((len(X), k), np.inf, dtype=float if units else np.longdouble)
    nearest = np.full((len(X), k), -1, dtype=np.intp)
    dim = X.shape[1]
    if units:
        origin, power = units
        mantissa, exponent = np.frexp(scales)
        exponent = -(exponent + power)

    def normalized(points):
        with np.errstate(under="ignore"):
            return np.ldexp((points - origin) / scales, -power)

    def lengths(q, points):
        """Distances from differences of the raw coordinates, with broadcasting."""
        d = np.zeros(np.broadcast(q[..., 0], points[..., 0]).shape)
        for axis in range(dim):
            dx = np.ldexp(q[..., axis] - points[..., axis], exponent[axis]) / mantissa[axis]
            d += dx * dx
        return np.sqrt(d)

    def distances(q, points):
        if units:
            return lengths(q[:, None], points[None])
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
        if not units:
            for start in range(begin, end, 96):
                q = X[start:min(end, start+96)]
                for i in range(0, len(points), 96):
                    d = distances(q, points[i:i+96])
                    _merge(best, nearest, start, d, keys[i:i+96])
            return
        scaled = normalized(points)
        tree = cKDTree(scaled)
        largest, eps = np.abs(scaled).max(initial=0.), np.finfo(float).eps
        count = min(len(points), k+1)
        for start in range(begin, end, 512):
            raw = X[start:min(end, start+512)]
            q = normalized(raw)
            d, ix = tree.query(q, k=count, workers=workers)
            d = np.asarray(d).reshape(len(q), count)
            ix = np.asarray(ix).reshape(d.shape)
            if not np.isfinite(d).all():
                raise FloatingPointError("rescale coordinates for neighbor search")
            exact = lengths(raw[:, None], points[ix])
            if count > k:
                # The tree sees rounded coordinates and returns an arbitrary
                # subset on a tied boundary. Resolve just these ties, one query
                # at a time to bound storage.
                size = max(largest, np.abs(q).max(initial=0.))
                error = eps * (8*dim**.5 * size + (dim + 8) * d[:, k-1])
                for j in np.flatnonzero(d[:, k] <= d[:, k-1] + 2*error):
                    tie = np.asarray(tree.query_ball_point(q[j], d[j, k-1] + 3*error[j]),
                                     dtype=np.intp)
                    values = lengths(raw[j], points[tie])
                    pick = np.lexsort((keys[tie], values))[:k]
                    ix[j, :k], exact[j, :k] = tie[pick], values[pick]
                ix, exact = ix[:, :k], exact[:, :k]
            _merge(best, nearest, start, exact, keys[ix])

    parts = [(0, len(X))] if k else []
    while parts:
        begin, end = parts.pop()
        if end - begin > 96:
            mid = (begin + end)//2
            earlier(X[begin:mid], ids[begin:mid], mid, end)
            parts += [(begin, mid), (mid, end)]
        elif end - begin > 1:
            points = X[begin:end]
            d = distances(points, points)
            if not np.isfinite(d).all():
                raise FloatingPointError("rescale coordinates for neighbor search")
            d[np.triu_indices(len(points))] = np.inf
            _merge(best, nearest, begin, d, ids[begin:end])
    return best, nearest, earlier


class NeighborPattern:
    """Global support for local triangular rows. Padding uses -1 on the left.

    Each non-landmark row contains up to `neighbors` earlier non-landmark
    samples followed by its own global ID. Landmark rows are empty. The
    default metric divides each coordinate by its length scale. A pattern can
    serve other length scales, but its points are then no longer the nearest.
    """

    def __init__(self, K, neighbors=16, *, landmarks=None, metric="scaled", workers=1):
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
            if np.any((coords == 0.) & (raw != 0.)) or np.abs(raw).max(initial=0.) > 2.**1022:
                largest = np.inf
            smallest = np.min(magnitude, where=magnitude != 0., initial=np.finfo(float).max)
            return ids, np.array([largest, -smallest])
        ids, bounds = _checked(rows, "neighborhood coordinates", prepare)
        if rows is not None:
            bounds = rows.max(bounds)
        # Leave headroom for summing squared coordinates and for the square
        # of a one-ulp gap at the smallest nonzero coordinate. All partitions
        # must use the same units, including those with no rows.
        high, low = np.frexp(bounds)[1]
        power = min(int(high), int(low) + 450)
        fallback = not np.isfinite(bounds[0]) or high - power > 480

        def nearest():
            units = None if fallback else (0. if origin is None else origin, power)
            return _search(np.asarray(self.X[ids-self.start], dtype=float), ids, k, workers,
                           scales, units)
        best, closest, visit = _checked(rows, "local neighborhoods", nearest)
        if rows is not None and k:
            from ._distributed import _ring

            def incoming(owner, coords):
                if owner < rows.rank and ids.size:
                    offset = rows.offsets[owner]
                    earlier = select(offset, len(coords))
                    visit(np.asarray(coords[earlier-offset], dtype=float), earlier)
            _ring(rows, self.X, incoming)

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
        """Collectively reject a point or layout mismatch before factorization."""
        def validate():
            layout = getattr(K, "layout", None)
            if self.layout is not layout and (self.layout is None
                                              or not self.layout.compatible(layout)):
                raise ValueError("kernel layout does not match the pattern")
            if (not K.is_self or not K.is_symmetric or self.n != K.shape[0] or
                    not np.array_equal(K.X, self.X)):
                raise ValueError("kernel coordinates do not match the pattern")
        _checked(self.layout, "pattern compatibility", validate)


def neighbor_pattern(K: Any, neighbors: int = 16, *, landmarks=None,
                     metric: str = "scaled", workers: int = 1) -> NeighborPattern:
    """Choose exact k-nearest predecessors without requesting a global distance matrix."""
    return NeighborPattern(K, neighbors, landmarks=landmarks, metric=metric, workers=workers)
