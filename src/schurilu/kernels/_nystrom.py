"""Landmark Nyström with small replicated factors and local low-rank rows."""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator

from schurilu._params import check_int, check_real
import schurilu
from ._matrix import on_matrices, on_vectors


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
    if rtol is not None:
        rtol = float(check_real(rtol, "rtol"))
        if rtol >= 1.:
            raise ValueError("rtol must be smaller than one")
    return np.array(ids, dtype=np.intp, copy=True), check_real(jitter, "jitter"), rtol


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
        return q @ pieces[0], sigma, right
    rows, shared = (None, None) if result is None else (result[0], result[1:])
    sigma, right = messages.bcast(comm, shared)
    piece = messages.scatter(comm, rows)
    return _checked(layout, "Nyström orthogonalization", lambda: q @ piece), sigma, right


def _rhs(layout, nloc, b, dtype, stage):
    """The input, the dtype of the result, and the columns in double precision."""
    def convert():
        x = np.asarray(b)
        if x.ndim not in (1, 2) or x.shape[0] != nloc:
            raise ValueError(f"expected {nloc} rows in a vector or block")
        if x.dtype.kind not in "fiuc" or not np.isfinite(x).all():
            raise ValueError("expected a finite numeric right-hand side")
        X = x if x.ndim == 2 else x[:, None]
        with np.errstate(over="ignore"):
            # Where long double is double, a cast without a copy keeps its type.
            work = np.dtype(complex if x.dtype.kind == "c" else float)
            X = X.astype(work, copy=X.dtype.char != work.char)
        return x, np.result_type(dtype, x.dtype), X
    x, result_dtype, X = _checked(layout, "preconditioner input", convert)
    _same(layout, (x.shape[1:], result_dtype.str, stage), "preconditioner input")
    return x, result_dtype, X


class _Solver:
    """What the solve methods of the kernel factorizations share."""

    accepts_blocks = True
    layout: Any
    shape: Any
    dtype: Any

    def __call__(self, B):
        return self.solve(B)

    def solve(self, B):
        raise NotImplementedError

    def to_linear_operator(self) -> LinearOperator:
        """The inverse for SciPy solvers, on one process."""
        if self.layout is not None:
            raise ValueError("SciPy solvers need all rows in one process, use schurilu.pcg")
        def vectors(x):
            return on_vectors(self.solve, self.shape[0], x)

        def matrices(X):
            return on_matrices(self.solve, X)
        return LinearOperator(self.shape, matvec=vectors, matmat=matrices, rmatvec=vectors,
                              rmatmat=matrices, dtype=self.dtype)


class _Preconditioner(_Solver):
    """A factorization that can be differentiated."""

    noise: float
    effective_rank: int

    def derivative(self, name: str, *, axis=None):
        raise NotImplementedError

    def gradient_trace(self, name: str, *, axis=None) -> float:
        """Compute tr(P^-1 dP), the derivative of log det P."""
        return self.derivative(name, axis=axis).logdet_derivative()


def _cutoff(K, W, values, rtol):
    """The eigenvalues of W up to the first number are dropped. The second is their error."""
    m, eps = len(values), np.finfo(K.dtype).eps
    largest = max(values[-1], 0.)
    # Squared distances from products of coordinates are accurate to about 1e-14.
    entry = max(eps, 2e-15) * np.abs(W.diagonal()).max()
    error = 2*(m**.5 * entry + np.finfo(float).eps * largest)
    if rtol is None:
        # An eigenvalue just above its error has few correct digits, which the
        # derivative divides by. Drop more where the noise hides the difference.
        cutoff = max(error, min(1e3*error, 1e-9*K.noise))
    else:
        cutoff = rtol * largest
    # A negative eigenvalue shows how large the errors really are.
    negative = max(-values[0], 0.)
    if negative <= 100*m*eps * abs(values[-1]):
        cutoff = max(cutoff, negative)
    elif negative > cutoff:
        raise ValueError("landmark covariance is indefinite, "
                         "specify landmark jitter")
    return cutoff, max(error, negative)


class Nystrom(_Preconditioner):
    """P = s I + C (W + jitter I)^+ C.T for the signal columns C.

    `solve` applies the inverse. `factor` applies the symmetric
    square root or its inverse. `@` applies P itself. All are collective
    when K uses a RowLayout. Indices are global and independent of rank count.
    """

    def __init__(self, K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
                 jitter: float = 0., rtol: Optional[float] = None):
        if getattr(K, "storage", None) in ("h2", "hss"):
            # Its derivatives are compressed on their own and do not fit its entries.
            K = K.source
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
        block = K.block(ids, ids, include_noise=False)

        def landmark_block():
            W = np.array(block, dtype=float, copy=True)
            W.flat[::len(ids) + 1] += self.jitter
            return W
        W = _checked(layout, "landmark covariance", landmark_block)
        values, V = _eigh(layout, W)

        def truncate():
            cutoff, error = _cutoff(K, W, values, self.rtol)
            keep = values > cutoff
            return cutoff, error, keep, int(keep.sum())
        self._cutoff, self._error, keep, self.effective_rank = _checked(
            layout, "Nyström truncation", truncate)
        self._eigenvalues, self._vectors = values, V
        C = K.block(self._rows, ids, include_noise=False)

        def columns(C):
            # Use FP64 for both small factorizations and the cancellation in P^-1.
            whitening = V[:, keep] / np.sqrt(values[keep])
            # The derivative of a truncated inverse includes rotations between
            # retained and discarded eigenspaces. Only keep these when needed.
            dropped = C @ V[:, ~keep] if 0 < self.effective_rank < self.rank else None
            return whitening, C @ whitening, dropped
        whitening, U, dropped = _checked(layout, "Nyström columns", columns, C)
        del C
        self._dropped: Any = dropped
        # Orthonormal columns keep both parts of P^-1 accurate when the noise
        # is far below the signal, where Woodbury subtracts equal numbers.
        self._u, sigma, right = _thin_svd(layout, U)

        def spectrum():
            with np.errstate(over="ignore"):
                values = sigma*sigma
                largest = self.noise + values.max(initial=0.)
            if not np.isfinite(largest):
                raise FloatingPointError("Nyström spectrum exceeds double precision, "
                                         "rescale the kernel")
            return values, (whitening @ right) * sigma
        self._spectrum, self._weights = _checked(layout, "Nyström weights", spectrum)
        # One projection leaves eps ||b|| in the span, which the noise divides.
        self._project_twice = bool(self.noise < 1.e-4 * self._spectrum.max(initial=0.))

    def __repr__(self) -> str:
        return (f"Nystrom(n={self.shape[0]}, rank={self.rank}, "
                f"effective_rank={self.effective_rank}, dtype={self.dtype})")

    @property
    def factor_bytes(self) -> int:
        """Bytes of local numerical factors, excluding K and temporary arrays."""
        data = (self._u, self._weights, self._spectrum, self.landmarks, self._eigenvalues,
                self._vectors, self._dropped)
        return sum(a.nbytes for a in data if a is not None)

    def _apply(self, b, mode):
        layout, u, s, d = self.layout, self._u, self.noise, self._spectrum[:, None]
        x, dtype, X = _rhs(layout, u.shape[0], b, self.dtype, mode)
        inverse = mode in ("solve", "inverse")
        rest = None if inverse and self.effective_rank == self.shape[0] else X
        small = _sum(layout, _checked(layout, "Nyström projection", lambda: u.T @ X))
        if inverse and rest is not None:
            def complement():
                w = X - u @ small
                return w, u.T @ w if self._project_twice else None
            rest, again = _checked(layout, "Nyström projection", complement)
            if self._project_twice:
                again = _sum(layout, again)

        def finish():
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                t = np.sqrt(d + s)
                if inverse:
                    scale, noise = (d + s, s) if mode == "solve" else (t, np.sqrt(s))
                    out = u @ (small / scale)
                    if rest is not None:
                        out += (rest - u @ again if self._project_twice else rest) / noise
                elif mode == "product":
                    out = s * X + u @ (small * d)
                else:
                    # The increment sqrt(s + d) - sqrt(s), rationalized to avoid cancellation.
                    out = np.sqrt(s) * X + u @ (small * (d / (np.sqrt(s) + t)))
                y = np.asarray(out, dtype=dtype)
            if not np.isfinite(y).all():
                raise FloatingPointError("Nyström action overflowed the working precision")
            return y[:, 0] if x.ndim == 1 else y
        return _checked(layout, "Nyström output", finish)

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


class NystromDerivative:
    """A reusable dP represented as two thin factors, or the identity for noise."""

    accepts_blocks = True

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
        eigen, split, cutoff = P._eigenvalues, P.rank - P.effective_rank, P._cutoff

        def crossing():
            # The hard cutoff is discontinuous there. The noise only moves the
            # one that depends on it.
            if (cutoff > 0 and np.any(np.abs(eigen - cutoff) <= 4*np.spacing(cutoff))
                    and (not self._identity or P.rtol is None and cutoff == 1e-9*P.noise)):
                raise ValueError("landmark eigenvalue lies on the truncation threshold")
        _checked(layout, "Nyström differential", crossing)
        if self._identity:
            self._trace = float((P.shape[0] - P.effective_rank) / P.noise
                                + np.sum(1 / (P.noise + P._spectrum)))
            return
        dK = K.derivative(name) if axis is None else K.derivative(name, axis=axis)
        dW = dK.block(ids, ids, include_noise=False)
        dC = dK.block(P._rows, ids, include_noise=False)

        def factors(dW, dC):
            dW = np.asarray(dW, dtype=float)
            Z = P._u @ P._weights.T
            B = dC - .5 * (Z @ dW)
            if P._dropped is not None:
                lo, hi = P._vectors[:, :split], P._vectors[:, split:]
                gap = eigen[None, split:] - eigen[:split, None]
                mixing = (lo.T @ dW @ hi) / gap
                B += P._dropped @ (mixing @ hi.T)
            # P^-1 Z uses the orthogonalized low-rank columns directly.
            iZ = (P._u / (P.noise + P._spectrum)) @ P._weights.T
            return Z, B, iZ

        self._Z, self._B, iZ = _checked(layout, "Nyström differential", factors, dW, dC)

        def projections():
            return np.stack([iZ.T @ self._B, iZ.T @ self._Z])

        H, A = _sum(layout, _checked(layout, "Nyström log determinant", projections))
        self._trace = 2*float(np.trace(H))
        if not np.isfinite(self._trace):
            raise FloatingPointError("Nyström log determinant derivative overflowed")

        def sensitivity(dW):
            # To first order, a change E of W changes the trace by sum(E * S).
            hi = P._vectors[:, split:]
            pinv = (hi / eigen[split:]) @ hi.T
            S = 2*_symmetric(H @ A - (H - .5*A @ dW) @ pinv)
            terms = 2*np.einsum("ij,ij->j", hi, H @ hi)
            error = P._error / len(eigen)**.5 * np.linalg.norm(S)
            return eigen[split] < P._error or error > .03*np.abs(terms).sum()
        if split < P.rank and _checked(layout, "Nyström log determinant", sensitivity, dW):
            warnings.warn("The derivative of the Nyström preconditioner can have less than one "
                          "correct digit, since landmarks almost coincide in this precision. "
                          "A larger rtol drops them.", RuntimeWarning, stacklevel=3)

    def logdet_derivative(self) -> float:
        """Analytic tr(P^-1 dP) at the same parameter value."""
        return self._trace

    def __matmul__(self, b):
        layout = self.layout
        x, dtype, X = _rhs(layout, self._nloc, b, self.dtype, "derivative")
        if self._identity:
            return _checked(layout, "dP action", x.astype, dtype)
        small = _checked(layout, "dP projection",
                         lambda: np.stack([self._Z.T @ X, self._B.T @ X]))
        u, v = _sum(layout, small)

        def finish():
            result = np.asarray(self._B @ u + self._Z @ v, dtype=dtype)
            if not np.isfinite(result).all():
                raise FloatingPointError("Nyström derivative overflowed")
            return result if x.ndim == 2 else result[:, 0]
        return _checked(layout, "dP action", finish)


def nystrom(K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
            jitter: float = 0., rtol: Optional[float] = None) -> Nystrom:
    """Choose landmarks or pass global indices explicitly. See `Nystrom`."""
    return Nystrom(K, rank, landmarks=landmarks, seed=seed, jitter=jitter, rtol=rtol)
