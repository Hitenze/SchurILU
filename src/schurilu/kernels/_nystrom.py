"""Landmark Nyström with small replicated factors and local low-rank rows."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.linalg import eigh

from schurilu._params import check_int, check_real
import schurilu


def _checked(layout, stage, fn, *args):
    return fn(*args) if layout is None else layout.checked(stage, fn, *args)


def _sum(layout, value):
    return value if layout is None else layout.sum(value)


def _messages(layout):
    """The functions for objects of any size, and a communicator of our own."""
    distributed = schurilu.distributed
    return distributed._messages, distributed._halo.private_comm(layout.comm)


def _same(layout, value, stage):
    if layout is not None:
        layout.require_same(value, stage)


def _selection(K, rank, landmarks, seed, jitter, rtol):
    if not getattr(K, "is_self", False) or not getattr(K, "is_symmetric", False):
        raise ValueError("Nyström requires a symmetric self-covariance")
    if K.derivative_name is not None:
        raise ValueError("Nyström requires a covariance, got a derivative")
    if K.noise <= 0:
        raise ValueError("Nyström requires strictly positive observation noise")
    n = K.shape[0]
    if n < 1:
        raise ValueError("Nyström requires at least one point")
    seed = check_int(seed, "seed")
    if rank is not None:
        rank = check_int(rank, "rank", 1)
        if rank > n:
            raise ValueError("rank exceeds the number of samples")
    if landmarks is None:
        if rank is None:
            raise ValueError("supply rank or explicit landmarks")
        ids = np.random.default_rng(seed).choice(n, rank, replace=False)
    else:
        ids = np.asarray(landmarks)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or
                np.any(ids < 0) or np.any(ids >= n) or len(np.unique(ids)) != len(ids)):
            raise ValueError("landmarks must be distinct global sample indices")
        if rank is not None and rank != ids.size:
            raise ValueError("rank must match the number of landmarks")
    cutoff = (len(ids) * np.finfo(K.dtype).eps if rtol is None else check_real(rtol, "rtol"))
    if cutoff >= 1.:
        raise ValueError("rtol must be smaller than one")
    return np.array(ids, dtype=np.intp, copy=True), check_real(jitter, "jitter"), float(cutoff)


def _symmetric(matrix):
    """Symmetrize matrix batches without overflowing on large finite entries."""
    transpose = matrix.swapaxes(-1, -2)
    with np.errstate(over="ignore"):
        result = matrix + transpose
    overflow = np.isinf(result)
    result *= .5
    if overflow.any():
        # Halving all entries first would erase subnormal diagonal shifts.
        result[overflow] = .5 * matrix[overflow] + .5 * transpose[overflow]
    return result


def _eigh(layout, matrix):
    # All owners must use the same orientation, including on repeated roots.
    def decompose():
        if layout is None or layout.rank == 0:
            return eigh(_symmetric(matrix))
        return None
    pair = _checked(layout, "small symmetric eigenproblem", decompose)
    return pair if layout is None else schurilu.distributed._messages.bcast(layout.comm, pair)


def _thin_svd(layout, U):
    """Orthonormal local rows, squared singular values and right vectors of a tall matrix."""
    q, r = _checked(layout, "Nyström orthogonalization", np.linalg.qr, U)
    if layout is not None:
        messages, comm = _messages(layout)
    parts = [r] if layout is None else messages.gather(comm, r)

    def reduce():
        if layout is not None and layout.rank != 0:
            return None
        left, sigma, right = np.linalg.svd(np.vstack(parts), full_matrices=False)
        cuts = np.cumsum([len(x) for x in parts])[:-1]
        return np.split(left, cuts), sigma, right.T

    result = _checked(layout, "Nyström orthogonalization", reduce)
    if layout is None:
        pieces, sigma, right = result
        return q @ pieces[0], sigma*sigma, right
    rows, shared = (None, None) if result is None else (result[0], result[1:])
    sigma, right = messages.bcast(comm, shared)
    piece = messages.scatter(comm, rows)
    return q @ piece, sigma*sigma, right


def _rhs(layout, nloc, b, dtype):
    def convert():
        x = np.asarray(b)
        if x.ndim not in (1, 2) or x.shape[0] != nloc:
            raise ValueError(f"expected {nloc} rows in a vector or block")
        if x.dtype.kind not in "fiuc" or not np.isfinite(x).all():
            raise ValueError("expected a finite numeric right-hand side")
        return x, np.result_type(dtype, x.dtype)
    x, result_dtype = _checked(layout, "preconditioner input", convert)
    _same(layout, (x.shape[1:], result_dtype.str), "preconditioner RHS")
    return x, result_dtype


class Nystrom:
    """P = s I + C (W + jitter I)^+ C.T for the signal columns C.

    `solve` applies the inverse. `factor` applies the symmetric
    square root or its inverse. `@` applies P itself. All are collective
    when K uses a RowLayout. Indices are global and independent of rank count.
    """

    accepts_blocks = True

    def __init__(self, K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
                 jitter: float = 0., rtol: Optional[float] = None):
        layout = self.layout = getattr(K, "layout", None)
        ids, self.jitter, self.rtol = _checked(layout, "Nyström options", _selection,
                                                K, rank, landmarks, seed, jitter, rtol)
        _same(layout, (ids, self.jitter, self.rtol), "Nyström options")
        self.shape = K.shape
        self.dtype = np.dtype(K.dtype)
        self.noise = float(K.noise)
        self.kernel = K
        self.rank = len(ids)
        self.landmarks = np.frombuffer(ids.tobytes(), dtype=ids.dtype)
        self._rows = slice(None) if layout is None else layout.rows
        W = np.array(K.block(ids, ids, include_noise=False), dtype=float, copy=True)
        W.flat[::len(ids) + 1] += self.jitter
        values, V = _eigh(layout, W)
        cutoff = self.rtol * max(values[-1], 0.)
        # A negative eigenvalue shows how large the errors of the entries are.
        error = max(-values[0], 0.)
        if error <= 100*len(ids)*np.finfo(K.dtype).eps * abs(values[-1]):
            cutoff = max(cutoff, error)
        elif error > cutoff:
            raise ValueError("landmark covariance is indefinite. For compressed kernels, "
                             "use the original signal operator or specify landmark jitter")
        keep = values > cutoff
        self.effective_rank = int(keep.sum())
        self._cutoff = cutoff
        self._eigenvalues = values
        # Use FP64 for both small factorizations and the cancellation in P^-1.
        whitening = V[:, keep] / np.sqrt(values[keep])
        C = K.block(self._rows, ids, include_noise=False)
        # The derivative of a truncated inverse includes rotations between
        # retained and discarded eigenspaces. Only keep these when needed.
        self._truncation: Any = None
        if 0 < self.effective_rank < self.rank:
            self._truncation = (V, _checked(layout, "discarded columns", lambda: C @ V[:, ~keep]))
        U = _checked(layout, "Nyström columns", lambda: C @ whitening)
        # Orthonormal columns keep both parts of P^-1 accurate when the noise
        # is far below the signal, where Woodbury subtracts equal numbers.
        self._u, self._spectrum, right = _thin_svd(layout, U)
        self._weights = (whitening @ right) * np.sqrt(self._spectrum)
        # One projection leaves eps ||b|| in the span, which the noise divides.
        self._project_twice = bool(self.noise < 1.e-4 * self._spectrum.max(initial=0.))

    @property
    def factor_bytes(self) -> int:
        """Bytes of local numerical factors, excluding K and temporary arrays."""
        data = (self._u, self._weights, self._spectrum, self.landmarks, self._eigenvalues)
        return sum(a.nbytes for a in data + (self._truncation or ()))

    def _apply(self, b, mode):
        x, dtype = _rhs(self.layout, self._u.shape[0], b, self.dtype)
        _same(self.layout, mode, "Nyström action")

        def project():
            # Multiplying a Python scalar by a low-precision array can
            # overflow before the FP64 term is added.
            block = x[:, None] if x.ndim == 1 else x
            X = block.astype(np.result_type(dtype, float), copy=False)
            return X, self._u.T @ X

        x2, local = _checked(self.layout, "Nyström projection", project)
        small = _sum(self.layout, local)
        s, d = self.noise, self._spectrum[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            t = np.sqrt(d + s)
            if mode == "product":
                out = s * x2 + self._u @ (small * d)
            elif mode == "factor":
                # The increment sqrt(s + d) - sqrt(s), rationalized to avoid cancellation.
                out = np.sqrt(s) * x2 + self._u @ (small * (d / (np.sqrt(s) + t)))
            else:
                scale, rest = (d + s, s) if mode == "solve" else (t, np.sqrt(s))
                out = self._u @ (small / scale)
                if self.effective_rank < self.shape[0]:
                    w = x2 - self._u @ small
                    if self._project_twice:
                        w -= self._u @ _sum(self.layout, self._u.T @ w)
                    out += w / rest
            y = np.asarray(out, dtype=dtype)
        def finish():
            if not np.isfinite(y).all():
                raise FloatingPointError("Nyström action overflowed the working precision")
            return y[:, 0] if x.ndim == 1 else y
        return _checked(self.layout, "Nyström output", finish)

    def __matmul__(self, b):
        return self._apply(b, "product")

    def solve(self, b):
        """Apply P^-1 to a vector or block of columns."""
        return self._apply(b, "solve")

    def factor(self, b, *, inverse_transpose: bool = False):
        """Apply F or F^-T with symmetric F and P = F F.T."""
        return self._apply(b, "inverse" if inverse_transpose else "factor")

    def logdet(self) -> float:
        """Log determinant of the preconditioner, including observation noise."""
        return float((self.shape[0] - self.effective_rank) * np.log(self.noise)
                     + np.sum(np.log(self.noise + self._spectrum)))

    def derivative(self, name: str, *, axis=None) -> NystromDerivative:
        """Return the differential of P at fixed landmarks, jitter and retained rank."""
        return NystromDerivative(self, name, axis)

    def gradient_trace(self, name: str, *, axis=None) -> float:
        """Compute tr(P^-1 dP), the derivative of the approximate log determinant."""
        return self.derivative(name, axis=axis).logdet_derivative()


class NystromDerivative:
    """A reusable dP represented as two thin factors, or the identity for noise."""

    def __init__(self, P: Nystrom, name: str, axis=None):
        K, ids, layout = P.kernel, P.landmarks, P.layout
        self.shape, self.dtype, self.layout = P.shape, P.dtype, layout
        self._nloc = P._u.shape[0]
        _same(layout, (name, axis), "Nyström derivative")
        if name not in K.derivative_names or name in ("x", "y", "xy"):
            raise ValueError("expected a kernel parameter derivative")
        if axis is not None and name != "length_scale":
            raise ValueError("only length_scale takes a coordinate axis")
        self._identity = name == "noise"
        if self._identity:
            self._trace = float((P.shape[0] - P.effective_rank) / P.noise
                                + np.sum(1 / (P.noise + P._spectrum)))
            return
        dK = K.derivative(name) if axis is None else K.derivative(name, axis=axis)
        dW = dK.block(ids, ids, include_noise=False).astype(float)
        dC = dK.block(P._rows, ids, include_noise=False).astype(float)
        eigen = P._eigenvalues
        # The relative hard cutoff is discontinuous at a crossing. Exact
        # structural zeros below the default roundoff threshold are fine.
        if P._cutoff > 0 and np.any(np.abs(eigen - P._cutoff) <= 4*np.spacing(P._cutoff)):
            raise ValueError("landmark eigenvalue lies on the truncation threshold")

        def factors():
            Z = P._u @ P._weights.T
            B = dC - .5 * (Z @ dW)
            if P._truncation is not None:
                V, residual = P._truncation
                split = P.rank - P.effective_rank
                lo, hi = V[:, :split], V[:, split:]
                gap = eigen[None, split:] - eigen[:split, None]
                mixing = (lo.T @ dW @ hi) / gap
                B += residual @ (mixing @ hi.T)
            # P^-1 Z uses the orthogonalized low-rank columns directly.
            iZ = (P._u / (P.noise + P._spectrum)) @ P._weights.T
            return Z, B, 2*float(np.sum(iZ*B))

        self._Z, self._B, partial = _checked(layout, "Nyström differential", factors)
        self._trace = float(_sum(layout, partial))
        if not np.isfinite(self._trace):
            raise FloatingPointError("Nyström log determinant derivative overflowed")

    def logdet_derivative(self) -> float:
        """Analytic tr(P^-1 dP) at the same parameter value."""
        return self._trace

    def __matmul__(self, b):
        x, dtype = _rhs(self.layout, self._nloc, b, self.dtype)
        if self._identity:
            return x.astype(dtype, copy=True)
        X = x if x.ndim == 2 else x[:, None]
        small = _checked(self.layout, "dP projection",
                         lambda: np.stack([self._Z.T @ X, self._B.T @ X]))
        u, v = _sum(self.layout, small)

        def finish():
            result = np.asarray(self._B @ u + self._Z @ v, dtype=dtype)
            if not np.isfinite(result).all():
                raise FloatingPointError("Nyström derivative overflowed")
            return result if x.ndim == 2 else result[:, 0]
        return _checked(self.layout, "dP action", finish)


def nystrom(K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
            jitter: float = 0., rtol: Optional[float] = None) -> Nystrom:
    """Choose landmarks or pass global indices explicitly. See `Nystrom`."""
    return Nystrom(K, rank, landmarks=landmarks, seed=seed, jitter=jitter, rtol=rtol)
