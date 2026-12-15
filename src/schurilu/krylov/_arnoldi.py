"""Thick-restart Arnoldi with real or complex Schur vectors."""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import get_lapack_funcs, schur
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import action, native
from schurilu._params import check_int, check_real
from schurilu.krylov._common import scaled_vector


def _moduli(z):
    """Compute complex magnitudes with hypot, including near overflow."""
    return np.hypot(z.real, z.imag)


def _block_moduli(T):
    """Moduli of the eigenvalues in a real or complex Schur form."""
    radii = _moduli(np.diag(T))
    if not np.iscomplexobj(T):
        # A real 2-by-2 Schur block has equal diagonals and b*c < 0.
        i = np.flatnonzero(np.diag(T, -1))
        if i.size:
            imag = np.sqrt(abs(T[i, i + 1])) * np.sqrt(abs(T[i + 1, i]))
            radii[i] = radii[i + 1] = np.hypot(T[i, i], imag)
    return radii


def _sort_by_radius(T, Q, radii, keep):
    """Reorder with GEES on SciPy versions that lack TRSEN wrappers."""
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
    """Reorder one Schur decomposition, keeping conjugate pairs together."""
    output = "complex" if np.iscomplexobj(H) else "real"
    T, Q = schur(H, output=output)
    keep = min(target, len(T))
    if 0 < keep < len(T):
        radii = _block_moduli(T)
        selected = np.zeros(len(T), dtype=np.int32)
        selected[np.argsort(-radii, kind="stable")[:keep]] = 1
        if not selected[:keep].all():
            # TRSEN takes a fixed selection. Re-testing a threshold after
            # reordering can reject a valid subspace for clustered spectra.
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
    """
    Arnoldi start vector, normalized.

    Without ``v0`` this follows parGeMSLR (``SetupLowRank*``): the random
    engine is re-seeded before each Arnoldi run and every entry is drawn
    uniformly from [0, 1), real and imaginary parts alike for complex data.
    A private generator is used, so the caller's global NumPy random state
    is neither read nor advanced.
    """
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
    v, _ = scaled_vector(np.asarray(v, dtype=dtype))
    nv = _safe_norm(v)
    if not np.isfinite(nv) or nv == 0:
        raise ValueError("Arnoldi start vector must be finite and nonzero")
    return v / nv


def _safe_norm(w):
    """2-norm that does not overflow for large finite entries."""
    with np.errstate(over="ignore"):
        t = np.linalg.norm(w)
    if not np.isfinite(t) and np.all(np.isfinite(w)):
        scale = np.max(_moduli(w))
        t = scale * np.linalg.norm(w / scale)
    return t


def _warn_arnoldi_stop(kept):
    warnings.warn(
        "arnoldi: the operator returned NaN or Inf (or values too large to "
        f"orthogonalize); stopped early and kept {kept} Krylov vector(s). "
        "This usually means an ILU factor inside the operator is unstable.",
        RuntimeWarning,
        stacklevel=3,
    )


def _project(values, n, rank):
    T, Q = _dominant_schur(values.reshape(n, n), rank)
    return T.astype(values.dtype, copy=False).ravel(), Q.astype(values.dtype, copy=False).ravel()


def _arnoldi_action(op, n, dtype):
    if isinstance(op, np.ndarray) or issparse(op) or hasattr(op, "_native"):
        return native(op, n, dtype)
    matvec = action(op, inverse=False)

    def apply(x):
        w = np.asarray(matvec(x))
        if w.size != n:
            raise ValueError(f"matvec must return a vector of length {n}, got {w.size}")
        if np.iscomplexobj(w) and dtype.kind != "c":
            raise TypeError("matvec returned complex values; pass a complex dtype")
        return np.ascontiguousarray(w.reshape(-1), dtype=dtype)

    return ("callback", apply)


def arnoldi(
    matvec: Callable[[npt.NDArray[Any]], npt.NDArray[Any]],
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
    """
    Thick-restart Arnoldi iteration for the dominant eigenvalues.

    The Krylov basis holds ``min(neig + 10, n)`` vectors. When it is full and
    the wanted Schur vectors have not converged, it is restarted from the
    dominant Schur vectors (Krylov-Schur thick restart, as in parGeMSLR's
    ``PargemslrArnoldiThickRestartNoLock``), so ``tol`` and ``maxiter`` both
    take effect.

    Parameters
    ----------
    matvec : callable
        Function that computes matrix-vector product A*v.
    n : int
        Size of the matrix.
    neig : int, optional
        Target number of eigenvalues to find. Default is 5.
    neig_keep : int, optional
        Target number to keep, rounded up at a real conjugate-pair boundary.
        Default is the same as neig.
    tol : float, optional
        Absolute invariant-subspace residual tolerance ||A Y - Y T|| for the
        ``neig`` dominant Schur vectors Y. Default is 1e-12.
    maxiter : int, optional
        Maximum number of matrix-vector products. Default is 600.
    orthtol : float, optional
        Absolute breakdown tolerance of the orthogonalization, raised to at
        least machine epsilon as in parGeMSLR. Default is 1e-16.
    maxits : int, optional
        Maximum number of Krylov cycles (the first plus restarts), like
        parGeMSLR's ``lr_maxits``. Default None: limited by maxiter only.
    dtype : dtype, optional
        Arithmetic of the Krylov basis. Use a complex dtype for a complex
        operator; inner products are then conjugated. Default float64.
    v0 : array_like, optional
        Start vector. Default: drawn from a generator seeded with ``seed``.
    seed : int or None, optional
        Seed for the default start vector. Default 0, so runs are
        reproducible and the global NumPy random state is left alone.

    Returns
    -------
    V : ndarray
        Matrix of Schur vectors (n x m), orthonormal columns.
    H : ndarray
        Schur form (m x m): real quasi-triangular for a real basis, upper
        triangular for a complex basis.
    m : int
        Number of retained Ritz values.
    iterations : int
        Total number of matrix-vector products performed.
    """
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
    orthtol = max(orthtol, float(np.finfo(dtype).eps))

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

    matvec = action(matvec, inverse=False)
    m = min(neig + 10, n, maxiter)
    # Basis vectors are stored as rows so that each one is contiguous.
    V = np.zeros((m + 1, n), dtype=dtype)
    H = np.zeros((m + 1, m), dtype=dtype)
    V[0] = start

    alpha = 1.0 / np.sqrt(2.0)  # Re-orthogonalization threshold
    matvec_count = 0
    cycles = 1
    check_interval = 10
    k = 0  # Schur vectors carried over by the last restart

    def result(j):
        T, Q = _dominant_schur(H[:j, :j], neig_keep)
        return V[:j].T @ Q, T, len(T), matvec_count

    while True:
        j = k
        for i in range(k, m):
            if matvec_count >= maxiter:
                break
            matvec_count += 1

            w = np.asarray(matvec(V[i]))
            if np.iscomplexobj(w) and not is_complex:
                raise TypeError(
                    "matvec returned complex values but the Arnoldi basis is "
                    "real; pass a complex dtype"
                )
            w = np.array(w, dtype=dtype).reshape(-1)
            if w.size != n:
                raise ValueError(f"matvec must return a vector of length {n}, got {w.size}")
            normv = _safe_norm(w)
            if not np.isfinite(normv):
                # The operator gave NaN/Inf: keep the finite part of the
                # basis built so far (columns < i of H are complete).
                H[:, i:] = 0
                _warn_arnoldi_stop(i)
                return result(i) if i > 0 else (V[:0].T, H[:0, :0], 0, matvec_count)

            # Modified Gram-Schmidt (conjugated inner products)
            for jj in range(i + 1):
                h = np.vdot(V[jj], w)
                H[jj, i] = h
                w -= h * V[jj]

            # Re-orthogonalization if needed
            t = _safe_norm(w)
            while t >= orthtol and t < alpha * normv:
                normv = t
                for jj in range(i + 1):
                    h = np.vdot(V[jj], w)
                    H[jj, i] += h
                    w -= h * V[jj]
                t = _safe_norm(w)

            if not (np.isfinite(t) and np.all(np.isfinite(H[: i + 1, i]))):
                H[:, i:] = 0
                _warn_arnoldi_stop(i)
                return result(i) if i > 0 else (V[:0].T, H[:0, :0], 0, matvec_count)

            H[i + 1, i] = t
            j = i + 1

            if t <= orthtol:
                # Invariant subspace: the Ritz values are exact.
                H[j, :j] = 0
                return result(j)
            V[j] = w / t

            if (j % check_interval == 0 and j >= neig) or j == m:
                _, Q = _dominant_schur(H[:j, :j], neig)
                if np.linalg.norm(H[j, :j] @ Q) <= tol:
                    return result(j)

        out_of_budget = matvec_count >= maxiter or (maxits is not None and cycles >= maxits)
        if j < m or out_of_budget or m == n:
            return result(j) if j > 0 else (V[:0].T, H[:0, :0], 0, matvec_count)

        # Thick restart: keep the dominant Schur vectors of the full basis.
        keep = min(max(neig, (m + neig) // 2), m - 2)
        T, Q = _dominant_schur(H[:m, :m], keep)
        p = len(T)
        if p == 0 or p >= m:
            return result(m)
        V[:p] = (V[:m].T @ Q).T
        V[p] = V[m]
        b = H[m, :m] @ Q
        H[:] = 0
        H[:p, :p] = T
        H[p, :p] = b
        k = p
        cycles += 1
