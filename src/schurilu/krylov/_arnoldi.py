from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple, cast

import numpy as np
import numpy.typing as npt
from scipy.linalg import get_lapack_funcs, schur
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._arith import _axpy, _div_real, _dot, _length
from schurilu._operators import action, has_own_solve, native, python_action
from schurilu._params import check_int, check_real
from schurilu.krylov._common import Operator, scaled_vector
from schurilu.krylov._vectors import require_serial


def _moduli(z):
    return np.hypot(z.real, z.imag)


def _block_moduli(T):
    radii = _moduli(np.diag(T))
    if not np.iscomplexobj(T):
        i = np.flatnonzero(np.diag(T, -1))
        if i.size:
            imag = np.sqrt(abs(T[i, i + 1])) * np.sqrt(abs(T[i + 1, i]))
            radii[i] = radii[i + 1] = np.hypot(T[i, i], imag)
    return radii


def _sort_by_radius(T, Q, radii, keep):
    boundary = np.sort(radii)[-keep]
    delta = 8 * np.finfo(T.dtype).eps * boundary

    def selector(cutoff):
        if np.iscomplexobj(T):
            return lambda z: abs(z) >= cutoff
        return lambda re, im: np.hypot(re, im) >= cutoff

    for cutoff in (boundary - delta, boundary + delta):
        T, rotation, count = schur(T, sort=selector(cutoff))
        Q = Q @ rotation
        if count <= keep or radii.max() <= boundary + delta:
            break
    return T, Q


def _dominant_schur(H, target):
    output = "complex" if np.iscomplexobj(H) else "real"
    T, Q = schur(H, output=output)
    keep = min(target, len(T))
    if 0 < keep < len(T):
        radii = _block_moduli(T)
        selected = np.zeros(len(T), dtype=np.int32)
        selected[np.argsort(-radii, kind="stable")[:keep]] = 1
        if not selected[:keep].all():
            try:
                trsen = get_lapack_funcs("trsen", (T,))
            except ValueError:
                T, Q = _sort_by_radius(T, Q, radii, keep)
            else:
                result = trsen(selected, T, Q, job="N")
                T, Q, keep, info = result[0], result[1], result[-4], result[-1]
                if info < 0:
                    raise np.linalg.LinAlgError(f"trsen failed with info={info}")
        if keep < len(T) and T[keep, keep - 1] != 0:
            keep += 1
    return T[:keep, :keep], Q[:, :keep]


def _start_vector(n, dtype, v0, seed):
    if v0 is None:
        rng = np.random.default_rng(seed)
        v = rng.random(n)
        if np.dtype(dtype).kind == "c":
            v = v + 1j * rng.random(n)
    else:
        v = np.asarray(v0)
        if v.shape != (n,):
            raise ValueError(f"v0 must have shape ({n},), got {v.shape}")
        if np.iscomplexobj(v) and np.dtype(dtype).kind != "c":
            raise ValueError("v0 is complex but the Arnoldi basis is real")
    v, _ = scaled_vector(np.asarray(v, dtype=np.result_type(v.dtype, dtype)))
    v = v.astype(dtype, copy=False)
    nv = _safe_norm(v)
    if not np.isfinite(nv) or nv == 0:
        raise ValueError("Arnoldi start vector must be finite and nonzero")
    return v / nv


def _safe_norm(w):
    with np.errstate(over="ignore"):
        t = np.linalg.norm(w)
    if not np.isfinite(t) and np.all(np.isfinite(w)):
        scale = np.max(_moduli(w))
        t = scale * np.linalg.norm(w / scale)
    return t


def _warn_arnoldi_stop(kept):
    warnings.warn(
        f"arnoldi: non-finite vector, kept {kept} basis vectors",
        RuntimeWarning,
        stacklevel=3,
    )


def _project(values, n, rank):
    T, Q = _dominant_schur(values.reshape(n, n), rank)
    return T.astype(values.dtype, copy=False).ravel(), Q.astype(values.dtype, copy=False).ravel()


def _arnoldi_action(op, n, dtype):
    matrix = isinstance(op, np.ndarray) or issparse(op)
    if matrix or hasattr(op, "_native") and has_own_solve(op):
        return native(op, n, dtype, inverse=not matrix)
    matvec = action(op, inverse=False)

    def apply(x):
        w = np.asarray(matvec(x))
        if w.size != n:
            raise ValueError(f"matvec must return a vector of length {n}, got {w.size}")
        if np.iscomplexobj(w) and dtype.kind != "c":
            raise TypeError("matvec returned complex values; pass a complex dtype")
        return np.ascontiguousarray(w.reshape(-1), dtype=dtype)

    return python_action(apply)


def arnoldi(
    matvec: Operator,
    n: int,
    neig: int = 5,
    neig_keep: Optional[int] = None,
    tol: float = 1e-12,
    maxiter: int = 600,
    orthtol: float = 1e-16,
    *,
    maxits: Optional[int] = None,
    dtype: npt.DTypeLike = np.float64,
    v0: Optional[npt.ArrayLike] = None,
    seed: Optional[int] = 0,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], npt.NDArray[Any], int, int]:
    """Return the dominant Schur basis, projected matrix, retained rank and matvec count."""
    require_serial("but arnoldi is serial", matvec=matvec)
    n = check_int(n, "n")
    neig = check_int(neig, "neig")
    neig_keep = neig if neig_keep is None else check_int(neig_keep, "neig_keep")
    maxiter = check_int(maxiter, "maxiter", minimum=1)
    if maxits is not None:
        maxits = check_int(maxits, "maxits", minimum=1)
    tol = check_real(tol, "tol")
    orthtol = check_real(orthtol, "orthtol")

    dtype = np.dtype(dtype)
    if dtype.kind not in "fc":
        dtype = np.result_type(dtype, np.float64)
    compiled = _backend._use_compiled(dtype, backend)
    is_complex = dtype.kind == "c"
    orthtol = max(orthtol, float(np.finfo(cast(Any, dtype)).eps))

    neig_keep = min(neig_keep, neig)

    if n == 0 or neig == 0:
        return np.zeros((n, 0), dtype=dtype), np.zeros((0, 0), dtype=dtype), 0, 0

    neig = min(neig, n)
    neig_keep = min(neig_keep, n)

    start = _start_vector(n, dtype, v0, seed)
    if compiled:
        V, H, r, steps, failed = _backend._core.arnoldi(
            _arnoldi_action(matvec, n, dtype), np.ascontiguousarray(start), neig, neig_keep,
            tol, orthtol, maxiter, maxits or 0, _project,
        )
        if failed >= 0:
            _warn_arnoldi_stop(failed)
        return V.reshape(r, n).T, H.reshape(r, r), r, steps

    return _arnoldi_python(matvec, n, start, neig, neig_keep, tol, orthtol, maxiter,
                           maxits or 0, dtype, is_complex)


def _arnoldi_python(matvec, n, start, target, keep, tol, orthtol, limit, max_cycles,
                    dtype, is_complex):
    """Restarted Arnoldi in the same floating-point order as the compiled backend."""
    matvec = action(matvec, inverse=False)
    real = np.finfo(dtype).dtype.type
    m = min(target + 10, n, limit)
    V = np.zeros((m + 1, n), dtype=dtype)
    H = np.zeros((m + 1, m), dtype=dtype)
    V[0] = start
    steps = 0
    carried = 0

    def apply(x):
        w = np.asarray(matvec(x))
        if np.iscomplexobj(w) and not is_complex:
            raise TypeError(
                "matvec returned complex values but the Arnoldi basis is "
                "real; pass a complex dtype"
            )
        w = np.array(w, dtype=dtype).reshape(-1)
        if w.size != n:
            raise ValueError(f"matvec must return a vector of length {n}, got {w.size}")
        return w

    def schur(j, rank):
        T, Q = _project(np.ascontiguousarray(H[:j, :j]).ravel(), j, rank)
        r = int(round(np.sqrt(T.size)))
        return T.reshape(r, r), Q.reshape(j, r), r

    def combine(j, Q, r):
        Y = np.zeros((r, n), dtype=dtype)
        for i in range(r):
            for k in range(j):
                _axpy(Y[i], Q[k, i], V[k])
        return Y

    def residual(j, Q, r):
        b = np.zeros(r, dtype=dtype)
        for k in range(j):
            _axpy(b, H[j, k], Q[k])
        return b

    def finish(j, failed=False):
        if j and keep:
            T, Q, r = schur(j, keep)
        else:
            T, Q, r = np.zeros((0, 0), dtype=dtype), np.zeros((j, 0), dtype=dtype), 0
        if failed:
            _warn_arnoldi_stop(j)
        return combine(j, Q, r).T, T, r, steps

    cycle = 1
    while True:
        for i in range(carried, m):
            V[i + 1] = apply(V[i])
            w = V[i + 1]
            steps += 1
            before = _length(w)
            if not np.isfinite(before):
                return finish(i, True)
            while True:
                for k in range(i + 1):
                    h = _dot(V[k], w)
                    H[k, i] += h
                    if not np.isfinite(H[k, i]):
                        return finish(i, True)
                    _axpy(w, -h, V[k])
                t = _length(w)
                if not np.isfinite(t):
                    return finish(i, True)
                if t < orthtol or t >= before / np.sqrt(2.0):
                    break
                before = t
            j = i + 1
            H[j, i] = real(t)
            if t <= orthtol or steps == limit:
                return finish(j)
            V[j] = _div_real(w, real(t))
            if (j % 10 == 0 and j >= target) or j == m:
                T, Q, r = schur(j, target)
                if _length(residual(j, Q, r)) <= tol:
                    if target == keep:
                        return combine(j, Q, r).T, T, r, steps
                    return finish(j)
        if m == n or cycle == max_cycles:
            return finish(m)

        T, Q, r = schur(m, min((m + target) // 2, m - 2))
        carried = r
        if not carried or carried >= m:
            return finish(m)
        Y = combine(m, Q, r)
        b = residual(m, Q, r)
        V[:carried] = Y
        V[carried] = V[m]
        H[:] = 0
        H[:carried, :carried] = T
        H[carried, :carried] = b
        cycle += 1
