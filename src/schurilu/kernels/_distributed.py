"""Distributed kernel products using local point sets and bounded ring buffers."""
from __future__ import annotations

import hashlib
from typing import Any, Optional, Tuple

import numpy as np

from schurilu._params import check_int
from schurilu.distributed import RowLayout, RowOperator, _messages
from schurilu.distributed._halo import private_comm
from ._custom import CustomKernel
from ._matrix import KernelOperator, _indices, _ParameterSnapshot


def _starts(counts):
    return np.concatenate(([0], np.cumsum(counts)[:-1]))


def _fetch(layout, points, idx):
    """Fetch just the requested global points. Lists can differ on each rank."""
    comm, me = private_comm(layout.comm), layout.rank

    # Allocate before each exchange. A rank that ran out of memory inside one
    # would leave the others waiting.
    def requests():
        owner = np.searchsorted(layout.offsets, idx, side="right") - 1
        order = np.argsort(owner, kind="stable")
        ids = (idx - np.asarray(layout.offsets, dtype=np.intp)[owner])[order]
        need = np.bincount(owner, minlength=layout.size)
        return order, ids, need, np.empty_like(need)
    order, ids, need, give = layout.checked("point requests", requests)
    comm.Alltoall(need, give)

    def buffers():
        # Local points stay out of the exchange.
        first = _starts(need)[me]
        mine = slice(first, first + need[me])
        ask = np.delete(ids, mine)
        need[me] = give[me] = 0
        tail = points.shape[1:]
        return (mine, ask, np.empty(give.sum(), ids.dtype),
                np.empty((give.sum(), *tail), points.dtype),
                np.empty((len(ask), *tail), points.dtype),
                np.empty((len(idx), *tail), points.dtype),
                (need, _starts(need)), (give, _starts(give)))
    mine, ask, asked, send, received, out, needs, gives = layout.checked("point buffers", buffers)
    # Counts are in rows, so that they stay below 2**31.
    with _messages.row_type(1, ids.itemsize) as kind:
        comm.Alltoallv([ask, needs, kind], [asked, gives, kind])
    layout.checked("point replies", lambda: np.take(points, asked, axis=0, out=send, mode="clip"))
    with _messages.row_type(points.shape[1], points.itemsize) as kind:
        comm.Alltoallv([send, gives, kind], [received, needs, kind])

    def unpack():
        out[order[mine]] = points[ids[mine]]
        out[np.delete(order, mine)] = received
        return out
    return layout.checked("unpack points", unpack)


def _ring(source, packet, visit):
    """Forward even after a local computation failure so no peer is stranded."""
    shape = (max(source.counts), packet.shape[1])
    a, b = source.checked("ring buffers", lambda: (np.empty(shape, packet.dtype),
                                                    np.empty(shape, packet.dtype)))
    a[:len(packet)] = packet
    rank, p = source.rank, source.size
    comm = private_comm(source.comm)
    error = None
    with _messages.row_type(shape[1], packet.itemsize) as kind:
        for step in range(p):
            owner = (rank - step) % p
            n = source.counts[owner]
            if n and error is None:
                try:
                    visit(owner, a[:n])
                except Exception as exc:
                    error = exc
            if step + 1 < p:
                m = source.counts[(owner - 1) % p]
                comm.Sendrecv([a[:n], n, kind], dest=(rank + 1) % p,
                              sendtag=_messages.TAG, recvbuf=[b[:m], m, kind],
                              source=(rank - 1) % p, recvtag=_messages.TAG)
                a, b = b, a
    try:
        source.agree(error, "kernel ring")
    finally:
        del error    # its traceback refers to this frame


def _digest(spec, facts):
    """Equal on all ranks for the same kernel parameters."""
    values = [(k, np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
              for k, v in sorted(spec.items())]
    return hashlib.blake2b(repr((values, facts)).encode(), digest_size=16).digest()


class DistributedKernel(_ParameterSnapshot, RowOperator):
    """A CPU kernel with global shape and local right-hand sides.

    Each process stores just its target and source points. The default ring
    moves one source block and the matching RHS rows at a time. A local
    matrix cache, or replication in the allgather mode, is opt-in.
    """

    def __init__(self, X, Y=None, *, layout, column_layout=None, exchange="ring",
                 _max_bytes=None, _derivative=None, _axis=None, **options):
        rows = layout
        if not isinstance(rows, RowLayout):
            raise TypeError("layout must be a RowLayout")

        def setup():
            cols = rows if column_layout is None else column_layout
            if column_layout is not None and Y is None:
                raise ValueError("column_layout describes the points Y, which are missing")
            if not isinstance(cols, RowLayout):
                raise TypeError("column_layout must be a RowLayout")
            if cols.comm != rows.comm:
                raise ValueError("row and column layouts must use the same communicator")
            if exchange not in ("ring", "allgather"):
                raise ValueError("exchange must be 'ring' or 'allgather'")
            local = KernelOperator(X, Y, **options)
            if local.shape != (rows.nloc, cols.nloc):
                raise ValueError("point counts must match the local layout")
            if _derivative is not None:
                local = local.derivative(_derivative, **({} if _axis is None else {"axis": _axis}))
            if _max_bytes is not None:
                needed = rows.nloc * cols.n * local.dtype.itemsize
                if needed > check_int(_max_bytes, "max_bytes"):
                    raise MemoryError(f"local kernel cache requires {needed} bytes")
            return local, cols

        local, cols = rows.checked("kernel setup", setup)
        self.X, self.Y = local.X, local.Y
        self.is_self, self.is_symmetric = local.is_self, local.is_symmetric
        self.kind, self.engine, self.block_size = local.kind, local.engine, local.block_size
        self.amplitude, self.noise = local.amplitude, local.noise
        self.length_scale, self.nu = local.length_scale, local.nu
        self.compile = local.compile
        self.derivative_name, self.derivative_axis = local.derivative_name, local.derivative_axis
        self.derivative_names = local.derivative_names
        self.storage = "blocked" if _max_bytes is None else "cached"
        self.exchange = exchange
        self._opts = local._options()
        self._local = local
        self._cache: Optional[np.ndarray] = None
        # Compare declared capabilities. Never serialize closures or tensor state.
        spec = self._opts.copy()
        if isinstance(self.kind, CustomKernel):
            k = self.kind
            spec["kind"] = (k.name, k.engine, k.symmetric, k.smoothness,
                            k.dtypes, tuple(sorted(k.derivatives)))
        # The usual causes are a rank without points or without Y.
        rows.require_same((self.X.shape[1], local.dtype.str, self.is_self),
                          "coordinates per point, dtype and presence of Y")
        facts = (cols.counts, self.storage, exchange, self.derivative_name, self.derivative_axis)
        rows.require_same((spec,) + facts, "distributed kernel parameters")
        super().__init__(rows, self._forward, matmat=self._forward, rmatvec=self._reverse,
                         rmatmat=self._reverse, column_layout=cols, dtype=local.dtype)
        # Bound methods stored in the object would keep it, and its cache,
        # alive after its last reference.
        del self._mv, self._mm, self._rmv, self._rmm
        self._key = _digest(spec, facts)
        if self.storage == "cached":
            self._cache = self._build_cache()

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Share the read-only snapshots of the local operator again.
        local = self._local
        self.__dict__.update(X=local.X, Y=local.Y, length_scale=local.length_scale,
                             _opts=local._options())
        if self._cache is not None:
            self._cache.setflags(write=False)

    @property
    def cache_bytes(self) -> int:
        return 0 if self._cache is None else self._cache.nbytes

    def _new(self, X, Y, rows, cols, *, changes=None, derivative=None, max_bytes=None):
        def parameters():
            params = dict(self._opts, exchange=self.exchange)
            if changes:
                # Reject conflicts with constructor arguments before any
                # process enters collective setup of the new operator.
                for key in changes:
                    if key not in params:
                        raise TypeError(f"unexpected kernel parameter {key!r}")
                if changes.get("engine") == "scipy":
                    params.update(compile=False, direct=None)
                if changes.get("kind", self.kind) != "matern":
                    params.update(nu=None)
                params.update(changes)
            name, axis = self.derivative_name, self.derivative_axis
            if derivative is not None:
                if name is not None:
                    raise ValueError("higher parameter derivatives are unavailable")
                name, axis = derivative
                if not isinstance(name, str):
                    raise ValueError(f"unsupported derivative {name!r}")
            return dict(params, _derivative=name, _axis=axis, _max_bytes=max_bytes)

        params = rows.checked("kernel parameters", parameters)
        return type(self)(X, Y, layout=rows, column_layout=None if self.is_self else cols,
                          **params)

    def derivative(self, name: str, *, axis=None):
        """Collectively build a derivative operator without retaining a matrix cache."""
        return self._new(self.X, None if self.is_self else self.Y, self.layout, self.column_layout,
                         derivative=(name, axis))

    def with_params(self, **changes):
        return self._new(self.X, None if self.is_self else self.Y, self.layout, self.column_layout,
                         changes=changes)

    def cached(self, *, max_bytes: int):
        limit = self.layout.checked("kernel cache", lambda: check_int(max_bytes, "max_bytes"))
        if self._cache is not None and all(self.layout.comm.allgather(limit >= self.cache_bytes)):
            return self
        return self._new(self.X, None if self.is_self else self.Y, self.layout, self.column_layout,
                         max_bytes=limit)

    def redistribute(self, layout: RowLayout):
        """Collectively redistribute self-covariances to a full layout per slice group."""
        def validate():
            if not self.is_self or not isinstance(layout, RowLayout) or layout.n != self.shape[0]:
                raise ValueError("redistribute requires a full layout for a self-covariance")
            group = layout.comm.group
            members = type(group).Translate_ranks(group, None, self.layout.comm.group)
            return np.arange(layout.start, layout.stop, dtype=np.intp), list(members)
        ids, members = self.layout.checked("kernel redistribution", validate)
        groups = self.layout.comm.allgather(members)

        def partition():
            size = self.layout.size
            if any(rank not in g or any(not 0 <= r < size or groups[r] != g for r in g)
                   for rank, g in enumerate(groups)):
                raise ValueError("the new layouts must split the processes into groups")
        self.layout.checked("kernel redistribution", partition)
        X = _fetch(self.layout, self.X, ids)
        error = result = None
        try:
            result = self._new(X, None, layout, layout)
        except Exception as exc:
            error = exc
        self.layout.agree(error, "subgroup kernel")
        return result

    def _pair(self, x, y):
        params: dict[str, Any] = dict(self._opts, noise=0.)
        op = KernelOperator(x, y, **params)
        if self.derivative_name is not None:
            kw = {} if self.derivative_axis is None else {"axis": self.derivative_axis}
            op = op.derivative(self.derivative_name, **kw)
        return op

    @property
    def _shift(self):
        return self._local._diagonal_shift

    def _noise_block(self, i, j, include_noise):
        """Index the identity (self) or zero (cross) without gathering points."""
        if self.is_self and include_noise:
            return (i[..., :, None] == j[..., None, :]).astype(self.dtype)
        return np.zeros((*i.shape, j.shape[-1]), dtype=self.dtype)

    def diag(self):
        """Return the locally owned part of the global main diagonal."""
        cache = self._cache
        if cache is not None:
            def stored():
                i = np.arange(max(0, min(self.layout.stop, self.shape[1]) - self.layout.start))
                return cache[i, self.layout.start + i]
            return self.layout.checked("kernel diagonal", stored)
        if self.is_self:
            return self.layout.checked("kernel diagonal", self._local.diag)
        end = min(self.layout.stop, self.column_layout.n)
        idx = self.layout.checked("cross diagonal", np.arange, self.layout.start, end,
                                  dtype=np.intp)
        if self.derivative_name == "noise":
            return self.layout.checked("cross noise diagonal", np.zeros, idx.size, self.dtype)
        y = _fetch(self.column_layout, self.Y, idx)
        return self.layout.checked("cross diagonal",
                                   lambda: self._pair(self.X[:idx.size], y).diag())

    def block(self, rows, cols, *, include_noise=True):
        """Collective Cartesian block by global indices, which may differ across ranks."""
        start, stop, cache = self.layout.start, self.layout.stop, self._cache

        def request():
            i, j = _indices(rows, self.shape[0]), _indices(cols, self.shape[1])
            stored = (cache is not None and (include_noise or not self._shift)
                      and (not i.size or (i.min() >= start and i.max() < stop)))
            return i, j, bool(stored)
        i, j, stored = self.layout.checked("kernel indices", request)
        if self.derivative_name == "noise":
            return self.layout.checked("noise block", self._noise_block, i, j, include_noise)
        if cache is not None and all(self.layout.comm.allgather(stored)):
            return self.layout.checked("kernel block", lambda: cache[np.ix_(i - start, j)])

        def unique():
            return np.unique(i, return_inverse=True), np.unique(j, return_inverse=True)
        (left, ri), (right, cj) = self.layout.checked("kernel indices", unique)
        x = _fetch(self.layout, self.X, left)
        y = _fetch(self.column_layout, self.Y, right)

        def compute():
            v = self._pair(x[ri], y[cj]).block(slice(None), slice(None))
            if include_noise and self._shift:
                v[i[:, None] == j[None, :]] += self._shift
            return v
        return self.layout.checked("kernel block", compute)

    def block_with_derivative(self, rows, cols, name: str = "length_scale", *, axis=None,
                              include_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Collectively fetch one set of points for a block and its partial.

        Indices are global and may differ by rank. All ranks must agree on
        the derivative, axis and inclusion of observation noise.
        """
        def prepare():
            if not isinstance(name, str):
                raise ValueError(f"unsupported derivative {name!r}")
            options = name, self._local._validate_derivative(name, axis), bool(include_noise)
            i, j = _indices(rows, self.shape[0]), _indices(cols, self.shape[1])
            if self.is_self:
                ids, pos = np.unique(np.concatenate((i, j)), return_inverse=True)
                return options, (i, ids, pos[:len(i)]), (j, None, pos[len(i):])
            left, ri = np.unique(i, return_inverse=True)
            right, cj = np.unique(j, return_inverse=True)
            return options, (i, left, ri), (j, right, cj)

        options, (i, left, ri), (j, right, cj) = self.layout.checked(
            "kernel block derivative request", prepare)
        self.layout.require_same(options, "kernel block derivative options")
        x = _fetch(self.layout, self.X, left)
        y = x if right is None else _fetch(self.column_layout, self.Y, right)

        def compute():
            _, ax, noise = options
            pair = self._pair(x[ri], y[cj])
            value, partial = pair.block_with_derivative(slice(None), slice(None), name,
                                                        axis=ax, include_noise=False)
            # The temporary pair is rectangular. Only global indices can
            # distinguish repeated observations from coincident coordinates.
            if noise and self.is_self and (self._shift or name == "noise"):
                match = i[:, None] == j[None, :]
                if self._shift:
                    value[match] += self._shift
                if name == "noise":
                    partial[match] = 1.
            return value, partial
        return self.layout.checked("kernel block with derivative", compute)

    def local_blocks(self, indices, *, include_noise=False):
        """Collect neighborhood blocks in global numbering, with one exchange.

        Each rank may request a different (batch, width), including an empty
        batch. Repeated neighbor IDs are fetched only once per requester.
        """
        def prepare():
            if not self.is_self:
                raise ValueError("local_blocks requires a self-covariance")
            ids = np.asarray(indices)
            if ids.ndim != 2 or ids.dtype.kind not in "iu":
                raise IndexError("indices must be a two-dimensional integer array")
            ids = _indices(ids.ravel(), self.shape[0]).reshape(ids.shape)
            local = not ids.size or (ids.min() >= self.layout.start
                                     and ids.max() < self.layout.stop)
            return ids, bool(local)
        ids, local = self.layout.checked("neighborhood requests", prepare)
        if self.derivative_name == "noise":
            return self.layout.checked("noise blocks", self._noise_block, ids, ids, include_noise)
        # Every rank must enter the exchange if even one rank needs remote data.
        if all(self.layout.comm.allgather(local)):
            return self.layout.checked(
                "local neighborhood blocks",
                lambda: self._local.local_blocks(ids - self.layout.start,
                                                 include_noise=include_noise))

        points, where = self.layout.checked("unique neighbors", np.unique, ids.ravel(),
                                            return_inverse=True)
        X = _fetch(self.layout, self.X, points)

        def evaluate():
            op = KernelOperator(X, **self._opts)
            if self.derivative_name is not None:
                op = op.derivative(self.derivative_name, axis=self.derivative_axis)
            return op.local_blocks(where.reshape(ids.shape), include_noise=include_noise)
        return self.layout.checked("neighborhood blocks", evaluate)

    def _build_cache(self):
        cols = self.column_layout
        out = self.layout.checked("kernel cache", np.empty, (self.layout.nloc, cols.n), self.dtype)

        def fill(owner, points):
            a, b = cols.offsets[owner:owner+2]
            # Limit working storage even if a process owns a large portion of X.
            pair = self._local if owner == cols.rank else self._pair(self.X, points)
            block = out[:, a:b]
            for i, j, tile in pair._tiles():
                block[i, j] = tile
                if pair.is_symmetric and i != j:
                    block[j, i] = tile.T
        if self.derivative_name == "noise":
            def identity():
                out.fill(0.)
                if self.is_self:
                    np.fill_diagonal(out[:, cols.rows], 1.)
            self.layout.checked("kernel cache", identity)
        else:
            _ring(cols, self.Y, fill)
        out.setflags(write=False)
        return out

    def _forward(self, rhs):
        return self._product(rhs, False)

    def _reverse(self, rhs):
        return self._product(rhs, not self.is_symmetric)

    _mv = _mm = _forward
    _rmv = _rmm = _reverse

    def _cached_transpose(self, rhs):
        """Reduce to each column owner without keeping a complete result on any rank."""
        cols = self.column_layout
        out = cols.checked("transpose result", np.empty, (cols.nloc, rhs.shape[1]), rhs.dtype)
        assert self._cache is not None
        data = self._cache
        for owner, n in enumerate(cols.counts):
            if n:
                a, b = cols.offsets[owner:owner+2]
                local = cols.checked("transpose cache product",
                                     lambda: np.ascontiguousarray(data[:, a:b].T @ rhs))
                cols.comm.Reduce(local, out if cols.rank == owner else None, root=owner)
        return out

    def _product(self, rhs, reverse):
        source, target = self.column_layout, self.layout
        points = self.Y
        if reverse:
            source, target = target, source
            points = self.X
        # RowOperator already agrees on shape and dtype and copies the output.
        if self.derivative_name == "noise":
            return rhs if self.is_self else np.zeros((target.nloc,) + rhs.shape[1:], rhs.dtype)
        B = rhs[:, None] if rhs.ndim == 1 else rhs
        if self._cache is not None and reverse:
            out = self._cached_transpose(B)
            return out[:, 0] if rhs.ndim == 1 else out

        def prepare():
            packet = B if self._cache is not None else np.column_stack((points, B))
            out = np.zeros((target.nloc, B.shape[1]), dtype=B.dtype)
            return packet, out
        packet, out = source.checked("kernel product", prepare)

        def visit(owner, values):
            if target.nloc == 0:
                return
            if self._cache is not None:
                a, b = source.offsets[owner:owner+2]
                out[:] += self._cache[:, a:b] @ values
                return
            if owner == source.rank:
                # The local snapshot includes the diagonal shift and can
                # exploit symmetric tiles. Remote packets are always cross terms.
                out[:] += self._local.rmatmat(B) if reverse else self._local.matmat(B)
                return
            d = points.shape[1]
            x = values[:, :d].real
            block = values[:, d:]
            if reverse:
                out[:] += self._pair(x, self.Y).rmatmat(block)
            else:
                out[:] += self._pair(self.X, x).matmat(block)

        if self.exchange == "ring":
            _ring(source, packet, visit)
        else:
            whole = source.allgather(packet)
            for owner, count in enumerate(source.counts):
                if count:
                    a, b = source.offsets[owner:owner+2]
                    visit(owner, whole[a:b])
        return out[:, 0] if rhs.ndim == 1 else out
