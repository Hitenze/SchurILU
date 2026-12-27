"""Optional Torch CPU evaluation. Imported only after engine selection."""

from __future__ import annotations

import inspect
import math
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import torch

from ._radial import _derivative_scale, _tiny_coordinates, signal


def _scaled_delta(x, y, length, axis, extreme):
    a, b = x[..., axis, :, None], y[..., axis, None, :]
    scale = length[axis] if length.ndim else length
    if extreme > 0:
        # Half scaling avoids overflow at opposite dtype extrema.
        return torch.where(scale > 1., (a * .5 - b * .5) / (scale * .5), (a - b) / scale)
    return (a - b) / scale


def _distance2(x, y, length, direct, extreme):
    """Normalized squared distances. Coordinates are contiguous along points."""
    d = x.shape[-2]
    if extreme or (direct and length.ndim):
        # Pre-normalize for anisotropic or extreme length scales.
        total = None
        for j in range(d):
            term = _scaled_delta(x, y, length, j, extreme).square_()
            total = term if total is None else total.add_(term)
        return total
    # Only specialize ordinary, fully compiled tiles. Batches can contain
    # many neighborhoods and eager execution should keep bounded workspace.
    compiled_tile = d > 3 and x.ndim == 2 and torch.compiler.is_compiling()
    if not direct:
        same = x is y
        if length.ndim:
            x = x / length[:, None]
            y = x if same else y / length[:, None]
        xx = x.square().sum(dim=-2)
        yy = xx if same else y.square().sum(dim=-2)
        # Keep the norm sum in the same order for a pair and its transpose.
        if compiled_tile:
            # Inductor can fuse the two broadcasts and the subtraction
            # with the profile following GEMM. An in-place addmm would
            # first require writing the entire matrix of norm sums.
            dot = x.mT @ y
            d2 = (xx[:, None] + yy[None, :]) - 2. * dot
        else:
            d2 = xx[..., :, None] + yy[..., None, :]
            if x.ndim == 2:
                d2.addmm_(x.mT, y, alpha=-2.)
            else:
                d2.baddbmm_(x.mT, y, alpha=-2.)
        d2.clamp_min_(0)
    elif d > 3 and not (compiled_tile and d <= 16):
        # Limit unrolling to avoid large graphs for long coordinate vectors.
        d2 = torch.cdist(x.mT, y.mT, compute_mode="donot_use_mm_for_euclid_dist").square_()
    else:
        d2 = (x[..., 0, :, None] - y[..., 0, None, :]).square_()
        for j in range(1, d):
            delta = x[..., j, :, None] - y[..., j, None, :]
            d2.addcmul_(delta, delta)
    return d2 if length.ndim else d2.div_(length.square())


def _partial(x, y, length, r2, kind, extreme, derivative, axis):
    """Regular first and mixed partials, including the zero-distance limit."""
    r = r2.sqrt()
    if kind == "gaussian":
        h = (-.5 * r2).exp_()
        q = h * r2
    elif kind == "matern32":
        t = math.sqrt(3.) * r
        h = 3. * (-t).exp_()
        q = h * t
    else:
        t = math.sqrt(5.) * r
        e = (5. / 3.) * (-t).exp_()
        h, q = e * (1. + t), e * t * t
    i = axis[0] if derivative == "xy" else axis
    di = _scaled_delta(x, y, length, i, extreme).clamp_(-1.e4, 1.e4)
    if derivative == "length_scale":
        return h * di.square()
    if derivative == "xy":
        j = axis[1]
        dj = di if i == j else _scaled_delta(x, y, length, j, extreme).clamp_(-1.e4, 1.e4)
        divisor = torch.where(r == 0., 1., r)
        return (h if i == j else 0.) - q * (di / divisor) * (dj / divisor)
    return (-h if derivative == "x" else h) * di


def _value_and_length(r, kind, factors):
    """Two independent outputs, with one exponential of the shared distance."""
    if kind == "gaussian":
        value = (-.5 * r).exp_()
        partial = r.mul_(value)
    else:
        r.sqrt_().mul_(math.sqrt(3. if kind == "matern32" else 5.))
        e = (-r).exp_()
        if kind == "matern32":
            value = 1. + r
            partial = r.square_()
        else:
            value = torch.addcmul(1. + r, r, r, value=1. / 3.)
            partial = (1. + r).mul_(r.square_()).div_(3.)
        value.mul_(e)
        partial.mul_(e)
    return value.mul_(factors[0]), partial.mul_(factors[1])


@lru_cache(maxsize=64)
def _evaluator(kind, direct, extreme, derivative, axis, batch, signature):
    """Keep scalar parameters as tensor inputs so they can change between calls."""
    def evaluate(x, y, length, factor):
        if batch:
            y = x
        r = _distance2(x, y, length, direct, extreme).clamp_max_(1.e8)
        if derivative == "value_and_length":
            return _value_and_length(r, kind, factor)
        if axis is not None:
            return _partial(x, y, length, r, kind, extreme, derivative, axis).mul_(factor)
        gradient = derivative == "length_scale"
        if kind == "gaussian":
            if gradient:
                k = (-.5 * r).exp_().mul_(r)
            else:
                k = r.mul_(-.5).exp_()
        else:
            r.sqrt_().mul_(math.sqrt(3. if kind == "matern32" else 5.))
            e = (-r).exp_()
            if kind == "matern32":
                k = (r.square_() if gradient else 1. + r).mul_(e)
            elif gradient:
                k = (1. + r).mul_(r.square_()).div_(3.).mul_(e)
            else:
                k = torch.addcmul(1. + r, r, r, value=1. / 3.).mul_(e)
        return k.mul_(factor)

    if signature:
        # Dynamo counts recompiles by code object. A single shared counter
        # reaches its default limit after just a few kernel/shape variants.
        # Keep each specialization independent without changing global limits.
        options: dict[str, Any] = dict(fullgraph=True, dynamic=False)
        if "isolate_recompiles" in inspect.signature(torch.compile).parameters:
            options["isolate_recompiles"] = True
        else:
            # Older Torch releases lack that keyword. Give the closure its own
            # code identity, preserving the instructions and source location.
            evaluate.__code__ = evaluate.__code__.replace()
        return torch.compile(evaluate, **options)
    return evaluate


def _coordinates(X, Y, length, direct, extreme):
    """Use a common center for the dot-product identity, or take direct differences."""
    d = X.shape[1]
    if direct or d <= 3 or extreme or not len(X) or not len(Y):
        return X, Y, True
    low = np.minimum(X.min(axis=0), Y.min(axis=0)).astype(float)
    high = np.maximum(X.max(axis=0), Y.max(axis=0)).astype(float)
    origin = low * .5 + high * .5
    with np.errstate(over="ignore", invalid="ignore"):
        x = (X - origin).astype(X.dtype, copy=False)
        y = x if X is Y else (Y - origin).astype(Y.dtype, copy=False)
        # Bound the squared-distance cancellation error relative to length².
        radius2 = np.dot(high - origin, high - origin)
        eps = np.finfo(X.dtype).eps
        # ARD divides each coordinate by its length before the Gram product.
        # Its squared norm must fit even for direct=False.
        limit = float(np.finfo(X.dtype).max) / 8 * min(1., length)**2
        if not np.isfinite(radius2) or d * radius2 >= limit:
            return X, Y, True
        if direct is None and math.sqrt(eps) * d * radius2 > length * length:
            return X, Y, True
    return x, y, False


def _contiguous(a, dtype):
    return torch.from_numpy(np.require(a, dtype=dtype, requirements=("C", "W")))


def _coincident(X, Y):
    """Label exact ties before rounding to centered coordinates, without a pair table."""
    same = X is Y
    first = X[:, 0] if same else np.concatenate((X[:, 0], Y[:, 0]))
    if len(np.unique(first)) == len(first):
        return None
    # Packed keys avoid one structured field per coordinate. Canonicalize
    # signed zeros so a byte comparison agrees with real equality.
    points = X.copy() if same else np.concatenate((X, Y))
    points[points == 0.] = 0.
    keys = points.view(np.dtype((np.void, points.dtype.itemsize * points.shape[1])))
    distinct, inverse = np.unique(keys, return_inverse=True)
    if len(distinct) == len(points):
        return None
    labels = inverse.reshape(-1)
    return labels[:len(X)], labels if same else labels[len(X):]


def _sparse_pairs(labels, same):
    """A row-sorted list for sparse ties. Dense clusters use tile-local masks."""
    if labels is None:
        return None
    left, right = labels
    order = np.argsort(right)
    keys = right[order]
    start = np.searchsorted(keys, left)
    counts = np.searchsorted(keys, left, side="right") - start
    ends = counts.cumsum()
    if ends[-1] > 4 * (len(left) + len(right)):
        return None
    # Expand each matching interval without iterating over samples.
    i = np.repeat(np.arange(len(left)), counts)
    j = order[np.arange(len(i)) + (start + counts - ends)[i]]
    if same:
        # The evaluator already restores the diagonal of square tiles.
        keep = i != j
        i, j = i[keep], j[keep]
    return i, j


class TorchEvaluator:
    def __init__(self, op, direct):
        precision = np.finfo(op.dtype)
        length = op.length_scale
        smallest = float(np.min(length))
        # Square after normalization when raw differences can underflow
        # or overflow. Reserve the entire radius range used by _evaluator
        # (r² <= 1e8). Even a difference of ten lengths may overflow
        # when squared, while the Matérn profile is still appreciable.
        self.extreme = (1 if np.max(length) > math.sqrt(precision.max) / 1.e4
                        else -1 if smallest < math.sqrt(precision.eps) else 0)
        x, y, self.direct = _coordinates(op.X, op.Y, smallest, direct, self.extreme)
        self._labels = None if self.direct else _coincident(op.X, op.Y)
        self._pairs = _sparse_pairs(self._labels, op.X is op.Y)
        self.x = _contiguous(x.T, op.dtype)
        self.y = self.x if y is x else _contiguous(y.T, op.dtype)
        self.length = self.x.new_tensor(length)
        self.scale = self.x.new_tensor(op.amplitude ** 2)
        self.d_amplitude = self.x.new_tensor(2. * op.amplitude)
        self._parameters = op.amplitude, length, op.dtype
        self._partials: dict[Any, Any] = {}
        self._small_limit: Optional[float] = None
        self._unshifted: Optional[TorchEvaluator] = None
        self.kind = op.kind
        self.compile = op.compile
        self.block_size = op.block_size

    def for_partials(self, op):
        # Centering can round distinct coordinates to the same value.
        # Keep the uncentered tensors only when a derivative needs them
        # and share this layout across all partials of the same operator.
        if self.direct:
            return self
        if self._unshifted is None:
            self._unshifted = TorchEvaluator(op, direct=True)
        return self._unshifted

    def _small_separations(self, x, y):
        if self._small_limit is None:
            # Only partials need this scan. If normalization precedes
            # squaring, only normalized differences need to be guarded.
            _, length, dtype = self._parameters
            unit = float(np.max(length))
            if not self.extreme and not np.ndim(length):
                unit = max(1., unit)
            info = np.finfo(dtype)
            limit = unit * (4. * math.sqrt(info.tiny) / float(info.eps))
            needed = _tiny_coordinates(self.x.numpy(), self.y.numpy(), limit)
            self._small_limit = limit if needed else 0.
        # A single tiny coordinate need not slow down unrelated blocks.
        return self._small_limit > 0. and _tiny_coordinates(x.numpy(), y.numpy(), self._small_limit)

    def _evaluate(self, x, y, derivative, axis, *, batch=False):
        factor = self.d_amplitude if derivative == "amplitude" else self.scale
        if derivative == "noise":
            shape = x.shape[:-2] + (x.size(-1), y.size(-1))
            return x.new_zeros(shape)
        if (derivative in ("length_scale", "xy", "value_and_length")
                and self._small_separations(x, y)):
            # Keep the product in Torch, but use the exponent-aware CPU
            # reference for a partial whose distance square could vanish.
            amplitude, length, dtype = self._parameters
            name = "length_scale" if derivative == "value_and_length" else derivative
            partial = torch.from_numpy(signal(x.mT.numpy(), y.mT.numpy(), self.kind,
                                              length, amplitude, name, dtype, axis=axis))
            if derivative == "value_and_length":
                return self._evaluate(x, y, None, None, batch=batch), partial
            return partial
        power = 0
        if derivative not in (None, "amplitude"):
            if axis not in self._partials:
                amplitude, length, dtype = self._parameters
                coefficient, exponent = _derivative_scale(amplitude, length, axis, dtype)
                self._partials[axis] = self.x.new_tensor(coefficient), exponent
            factor, power = self._partials[axis]
        # Incomplete boundary tiles stay eager to avoid compiling each tail.
        same = x is y
        signature = None
        if self.compile and (batch or x.size(-1) == y.size(-1) == self.block_size):
            # The leading stride of an input slice can be a different source
            # partition length on each MPI visit. Keep graph keys tile-local.
            x = x.contiguous().view_as(x)
            y = x.view_as(x) if same else y.contiguous().view_as(y)
            signature = x.shape, x.stride(), y.shape, y.stride(), x.dtype, self.length.shape
        mode = None if derivative == "amplitude" else derivative
        fn = _evaluator(self.kind, self.direct, self.extreme, mode, axis, batch, signature)
        joint = mode == "value_and_length"
        out = fn(x, y, self.length, (self.scale, factor) if joint else factor)
        if power:
            # Apply representable powers to preserve zero entries even
            # when the coefficient alone exceeds the working dtype.
            partial = out[1] if joint else out
            step = 126 if partial.dtype == torch.float32 else 1022
            while power:
                piece = max(-step, min(step, power))
                partial.mul_(math.ldexp(1., piece))
                power -= piece
            if not torch.isfinite(partial).all():
                raise FloatingPointError("kernel derivative exceeds the working precision")
        if axis is None and (batch or (same and not self.direct)):
            out.diagonal(dim1=-2, dim2=-1).fill_(0. if mode == "length_scale" else factor)
        return out

    def signal_with_length(self, rows, cols):
        """Use the original, uncentered coordinates for both scalar profiles."""
        x = self.x.index_select(1, torch.from_numpy(rows))
        y = self.y.index_select(1, torch.from_numpy(cols))
        value, partial = self._evaluate(x, y, "value_and_length", None)
        return value.numpy(), partial.numpy()

    def signal(self, rows, cols, derivative, axis):
        if isinstance(rows, slice):
            # The product loop passes two slices, with matching ranges
            # only on diagonal tiles of a self-covariance.
            x = self.x[:, rows]
            y = x if self.x is self.y and rows == cols else self.y[:, cols]
        else:
            # block() has already converted both index sets to intp arrays
            # and resolved any negative indices. Gather along one axis.
            x = self.x.index_select(1, torch.from_numpy(rows))
            y = self.y.index_select(1, torch.from_numpy(cols))
        out = self._evaluate(x, y, derivative, axis).numpy()
        if not self.direct and derivative in (None, "amplitude"):
            # Gram subtraction can leave a positive distance even at
            # identical points, including duplicates in different tiles.
            if self._pairs is not None and isinstance(rows, slice) and isinstance(cols, slice):
                # The product loop uses contiguous, aligned tiles. Search
                # in the row list before touching the output.
                r, stop, _ = rows.indices(self.x.size(-1))
                c = cols.indices(self.y.size(-1))[0]
                i, j = self._pairs
                lo, hi = np.searchsorted(i, (r, stop))
                if hi != lo:
                    ii, jj = i[lo:hi] - r, j[lo:hi] - c
                    keep = (jj >= 0) & (jj < out.shape[1])
                    out[ii[keep], jj[keep]] = self._coincident_value(derivative)
            elif self._labels is not None:
                self._set_coincident(out, self._labels[0][rows], self._labels[1][cols], derivative)
            elif self.x is self.y and not isinstance(rows, slice):
                self._set_coincident(out, rows, cols, derivative)
        return out

    def _coincident_value(self, derivative):
        amplitude = self._parameters[0]
        return 2. * amplitude if derivative == "amplitude" else amplitude ** 2

    def _set_coincident(self, out, rows, cols, derivative):
        out[rows[..., :, None] == cols[..., None, :]] = self._coincident_value(derivative)

    def local_blocks(self, indices, derivative, axis):
        # Index before compilation. A different number of unique source
        # points per neighborhood exchange must not trigger a new graph.
        idx = torch.from_numpy(indices).reshape(-1)
        gathered = self.x.index_select(1, idx).view(self.x.size(0), *indices.shape)
        x = gathered.transpose(0, 1).contiguous()
        out = self._evaluate(x, x, derivative, axis, batch=True).numpy()
        if not self.direct and derivative in (None, "amplitude"):
            ids = indices if self._labels is None else self._labels[0][indices]
            self._set_coincident(out, ids, ids, derivative)
        return out

    @staticmethod
    def product(op, b, dtype, transpose):
        rhs = _contiguous(b, dtype)
        if op._cache is not None and dtype == op.dtype:
            k = torch.from_numpy(op._cache)
            return ((k.T if transpose else k) @ rhs).numpy()
        out = rhs.new_zeros((op.shape[int(transpose)], b.shape[1]))
        if b.size:
            for i, j, tile in op._tiles():
                k = torch.from_numpy(tile).to(rhs.dtype)
                if transpose:
                    i, j, k = j, i, k.T
                out[i].addmm_(k, rhs[j])
                if op.is_symmetric and i != j:
                    out[j].addmm_(k.T, rhs[i])
        return out.numpy()
