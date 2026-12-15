"""
GeMSLR - General Multilevel Schur Low-Rank Preconditioner.

This module implements the GeMSLR preconditioner which combines:
1. Multilevel domain decomposition
2. ILU factorization on interior blocks
3. Low-rank correction for Schur complement approximation
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Callable, Any, Dict, Union
import warnings
import numpy as np
import numpy.typing as npt
from scipy.linalg import eigvals, lapack, schur
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu.preconditioners.ilut import ilut
from schurilu.preconditioners.iluk import iluk
from schurilu.preconditioners._params import (
    check_droptols, check_fill_limits, check_int, check_levels,
    check_real,
)
from schurilu.reordering import multilevel_partition
from schurilu.reordering.kway import kway_available, multilevel_partition_kway
from schurilu.utils._helpers import ensure_csr


def _moduli(z):
    """Compute complex magnitudes with hypot, including near overflow."""
    return np.hypot(z.real, z.imag)


def _block_moduli(T):
    """Eigenvalue modulus at each diagonal position of a (quasi-)triangular T."""
    n = len(T)
    radii = _moduli(np.diag(T)).astype(float)
    if np.iscomplexobj(T):
        return radii
    i = 0
    while i < n - 1:
        if T[i + 1, i] != 0:
            r = _moduli(eigvals(T[i:i + 2, i:i + 2])[0])
            radii[i] = radii[i + 1] = r
            i += 2
        else:
            i += 1
    return radii


def _reorder_schur(T, Q, select):
    """
    Move the eigenvalues marked in ``select`` to the top of the Schur form.

    Used when ``scipy.linalg.schur(..., sort=...)`` refuses a reordering
    ("Leading eigenvalues do not satisfy sort condition"): its gees driver
    re-evaluates the sort condition after reordering, and rounding near the
    selection boundary can flip it. LAPACK's trsen takes the selection as
    given. If trsen itself cannot swap two nearly equal eigenvalues it
    returns a partly reordered but still valid Schur form, which is used.
    """
    select = np.asarray(select, dtype=np.int32)
    trsen = lapack.ztrsen if np.iscomplexobj(T) else lapack.dtrsen
    out = trsen(select, T, Q, job="N")
    T2, Q2, info = out[0], out[1], out[-1]
    if info < 0:
        raise np.linalg.LinAlgError(f"trsen failed with info={info}")
    return T2, Q2


def _sorted_schur(T, Q, select_fn):
    """Reorder (T, Q) so the eigenvalues picked by ``select_fn(modulus)`` lead."""
    complex_form = np.iscomplexobj(T)
    try:
        if complex_form:
            T2, rotation, count = schur(T, output="complex", sort=lambda z: select_fn(_moduli(z)))
        else:
            T2, rotation, count = schur(
                T, output="real", sort=lambda re, im: select_fn(np.hypot(re, im))
            )
        return T2, Q @ rotation, count
    except np.linalg.LinAlgError:
        select = select_fn(_block_moduli(T))
        T2, Q2 = _reorder_schur(T, Q, select)
        return T2, Q2, int(np.count_nonzero(select))


def _dominant_real_schur(H, target):
    """Real Schur subspace for the largest-magnitude eigenvalues."""
    T, Q = schur(H, output="real")
    keep = min(target, len(T))
    if 0 < keep < len(T):
        radii = np.sort(_moduli(eigvals(T)))[::-1]
        boundary = radii[keep - 1]
        slack = 8 * np.finfo(T.dtype).eps * boundary

        T, Q, count = _sorted_schur(T, Q, lambda r: r >= boundary - slack)
        if count > keep and radii[0] > boundary + slack:
            T, Q, _ = _sorted_schur(T, Q, lambda r: r > boundary + slack)
        if T[keep, keep - 1] != 0:
            keep += 1
    return T[:keep, :keep], Q[:, :keep]


def _dominant_complex_schur(H, target):
    """
    Complex Schur subspace for the largest-magnitude eigenvalues.

    Follows parGeMSLR's complex ``OrdLowRank``: a complex Schur form of the
    Hessenberg matrix, reordered so the ``target`` eigenvalues of largest
    modulus lead (no conjugate pairs to keep together in complex arithmetic).
    """
    T, Q = schur(H, output="complex")
    keep = min(target, len(T))
    if 0 < keep < len(T):
        radii = np.sort(_moduli(np.diag(T)))[::-1]
        boundary = radii[keep - 1]
        slack = 8 * np.finfo(T.dtype).eps * boundary

        T, Q, count = _sorted_schur(T, Q, lambda r: r >= boundary - slack)
        if count > keep and radii[0] > boundary + slack:
            T, Q, _ = _sorted_schur(T, Q, lambda r: r > boundary + slack)
    return T[:keep, :keep], Q[:, :keep]


def _dominant_schur(H, target):
    if np.iscomplexobj(H):
        return _dominant_complex_schur(H, target)
    return _dominant_real_schur(H, target)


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
    v = np.asarray(v, dtype=dtype)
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
    is_complex = dtype.kind == "c"
    orthtol = max(orthtol, float(np.finfo(dtype).eps))

    neig_keep = min(neig_keep, neig)

    if n == 0 or neig == 0:
        return np.zeros((n, 0), dtype=dtype), np.zeros((0, 0), dtype=dtype), 0, 0

    neig = min(neig, n)
    neig_keep = min(neig_keep, n)

    m = min(neig + 10, n)  # Krylov basis size per cycle
    # Basis vectors are stored as rows so that each one is contiguous.
    V = np.zeros((m + 1, n), dtype=dtype)
    H = np.zeros((m + 1, m), dtype=dtype)
    V[0] = _start_vector(n, dtype, v0, seed)

    alpha = 1.0 / np.sqrt(2.0)  # Re-orthogonalization threshold
    tits = 0
    cycles = 1
    check_interval = 10
    k = 0  # Schur vectors carried over by the last restart

    def result(j):
        T, Q = _dominant_schur(H[:j, :j], neig_keep)
        return V[:j].T @ Q, T, len(T), tits

    while True:
        j = k
        for i in range(k, m):
            if tits >= maxiter:
                break
            tits += 1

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
                return result(i) if i > 0 else (V[:0].T, H[:0, :0], 0, tits)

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
                return result(i) if i > 0 else (V[:0].T, H[:0, :0], 0, tits)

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

        out_of_budget = tits >= maxiter or (maxits is not None and cycles >= maxits)
        if j < m or out_of_budget or m == n:
            return result(j) if j > 0 else (V[:0].T, H[:0, :0], 0, tits)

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


def _check_partition(p, lev_ptr, n):
    """Validate a user-supplied permutation and level pointer."""
    p = np.asarray(p)
    lev_ptr = np.asarray(lev_ptr)
    if p.ndim != 1 or p.shape[0] != n:
        raise ValueError(f"p must be a 1-D array of length n={n}, got shape {p.shape}")
    if n and p.dtype.kind not in "iu":
        raise ValueError("p must hold integers")
    p = p.astype(np.int64)
    if n and not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("p must be a permutation of range(n)")
    if lev_ptr.ndim != 1 or lev_ptr.shape[0] < 2:
        raise ValueError("lev_ptr must be a 1-D array with at least 2 entries")
    if lev_ptr.dtype.kind not in "iu":
        raise ValueError("lev_ptr must hold integers")
    lev_ptr = lev_ptr.astype(np.int64)
    if lev_ptr[0] != 0 or lev_ptr[-1] != n:
        raise ValueError(f"lev_ptr must start at 0 and end at n={n}")
    if np.any(np.diff(lev_ptr) < 0):
        raise ValueError("lev_ptr must be non-decreasing")
    return p, lev_ptr


class GeMSLR:
    """
    GeMSLR - General Multilevel Schur Low-Rank Preconditioner.

    Combines multilevel domain decomposition, ILU factorization,
    and low-rank correction for the Schur complement.

    Parameters
    ----------
    A : sparse matrix
        Input matrix.
    p : ndarray, optional
        User-provided permutation. If None, the ordering is computed with
        the partitioner chosen by ``partition``.
    lev_ptr : ndarray, optional
        Level pointers (required if p is provided).
    nlev : int, optional
        Number of levels (used if p is None). Default is 2.
    k : int, optional
        Number of partitions per level (used if p is None). Default is 4.
        Both partitioners accept any integer >= 2.
    minsep : int, optional
        Minimum separator size (used if p is None). Default is 16.
    ilu_type : str, optional
        ILU type: 'ilut' or 'iluk'. Default is 'ilut'.
    droptol : float, optional
        Drop tolerance for ILU. Default is 1e-2.
    lfil : int, optional
        Fill limit for ILU. Default is 100.
    level_k : int, optional
        Level of fill for ILUK. Default is 1.
    rank_k : int, optional
        Target rank for low-rank correction. Default is 5.
    theta : float, optional
        Shift on the unrepresented subspace, scaled by 1 / (1 - theta).
        Must differ from 1. Default is 0.0.
    arnoldi_tol : float, optional
        Tolerance for Arnoldi eigenvalue computation. Default is 1e-12.
    arnoldi_maxiter : int, optional
        Maximum Arnoldi matrix-vector products per level. Default is 600.
    arnoldi_maxits : int, optional
        Maximum thick-restart Arnoldi cycles per level, like parGeMSLR's
        ``lr_maxits`` (default 3 there and here).
    arnoldi_rand_init : bool, optional
        Start Arnoldi from a random vector (seeded, see ``arnoldi_seed``)
        or, when False, from the vector of ones, like parGeMSLR's
        ``lr_rand_init``. Default True.
    arnoldi_seed : int, optional
        Seed of the random start vector, re-applied for every level as in
        parGeMSLR. Default 0.
    partition : {'auto', 'kway', 'spectral'}, optional
        Partitioner used when ``p`` is None. 'kway' is the METIS-style
        multilevel k-way partitioner (:func:`multilevel_partition_kway`,
        compiled extension), 'spectral' the spectral partitioner
        (:func:`multilevel_partition`). 'auto' (default) uses 'kway' when the
        compiled extension is available and 'spectral' otherwise. An explicit
        'kway' request requires the extension.

    Raises
    ------
    ValueError
        If A is not square, a parameter is out of range, or a user-supplied
        p / lev_ptr is not a permutation / valid level partition.

    Attributes
    ----------
    n : int
        Matrix dimension.
    nlev : int
        Number of levels.
    p : ndarray
        Permutation array.
    lev_ptr : ndarray
        Level pointers.
    partition : str
        Actual ordering method, 'kway', 'spectral' or 'custom' when the
        caller supplied the permutation and level pointers.
    """

    def __init__(
        self,
        A: Union[spmatrix, npt.ArrayLike],
        p: Optional[npt.NDArray[np.int64]] = None,
        lev_ptr: Optional[npt.NDArray[np.int64]] = None,
        nlev: int = 2,
        k: int = 4,
        minsep: int = 16,
        ilu_type: str = "ilut",
        droptol: float = 1e-2,
        lfil: int = 100,
        level_k: int = 1,
        rank_k: int = 5,
        theta: float = 0.0,
        arnoldi_tol: float = 1e-12,
        arnoldi_maxiter: int = 600,
        arnoldi_maxits: Optional[int] = 3,
        arnoldi_rand_init: bool = True,
        arnoldi_seed: Optional[int] = 0,
        partition: str = "auto",
    ) -> None:
        A = ensure_csr(A, finite=True)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"Matrix A must be square, got shape {A.shape}")

        if A.dtype.kind not in "fc":
            # Integer or boolean input: compute in floating point, as the
            # ILU factorizations do.
            A = A.astype(np.result_type(A.dtype, np.float64))
        self.A_orig = A
        self.n = A.shape[0]
        self.dtype = A.dtype

        # Store parameters
        ilu_key = str(ilu_type).strip().lower() if isinstance(ilu_type, str) else ilu_type
        if ilu_key not in ("ilut", "iluk"):
            raise ValueError(f"ilu_type must be 'ilut' or 'iluk', got {ilu_type!r}")
        self.ilu_type = ilu_key
        # The factorization parameters are checked by ilut / iluk; check them
        # here as well so a bad value fails before any work is done.
        check_droptols(droptol)
        check_fill_limits(lfil)
        check_levels(level_k)
        self.droptol = droptol
        self.lfil = lfil
        self.level_k = level_k
        self.rank_k = check_int(rank_k, "rank_k")
        theta = check_real(theta, "theta", minimum=-np.inf)
        if theta == 1:
            raise ValueError("theta must differ from 1")
        self.theta = theta
        self._schur_scale = float(1 / (1.0 - theta))
        self.arnoldi_tol = check_real(arnoldi_tol, "arnoldi_tol")
        self.arnoldi_maxiter = check_int(arnoldi_maxiter, "arnoldi_maxiter", minimum=1)
        self.arnoldi_maxits = (
            None if arnoldi_maxits is None
            else check_int(arnoldi_maxits, "arnoldi_maxits", minimum=1)
        )
        self.arnoldi_rand_init = bool(arnoldi_rand_init)
        self.arnoldi_seed = (
            None if arnoldi_seed is None else check_int(arnoldi_seed, "arnoldi_seed")
        )

        part_key = str(partition).strip().lower() if isinstance(partition, str) else partition
        if part_key not in ("auto", "kway", "spectral"):
            raise ValueError(
                f"partition must be 'auto', 'kway' or 'spectral', got {partition!r}"
            )
        # Get or compute permutation
        if p is not None:
            if lev_ptr is None:
                raise ValueError("lev_ptr must be provided when p is given")
            self.partition = "custom"
            self.p, self.lev_ptr = _check_partition(p, lev_ptr, self.n)
            self.nlev = len(self.lev_ptr) - 1
        else:
            if lev_ptr is not None:
                raise ValueError("p must be provided when lev_ptr is given")
            if part_key == "auto":
                part_key = "kway" if kway_available() else "spectral"
            elif part_key == "kway" and not kway_available():
                raise RuntimeError("partition='kway' requires the compiled extension")
            self.partition = part_key
            order = multilevel_partition_kway if part_key == "kway" else multilevel_partition
            self.p, self.lev_ptr, self.nlev = order(A, nlev=nlev, k=k, minsep=minsep)

        # Inverse permutation
        self.p_inv = np.zeros(self.n, dtype=np.int64)
        self.p_inv[self.p] = np.arange(self.n)

        # Permuted matrix
        self.A = self.A_orig[self.p, :][:, self.p].tocsr()

        # Build preconditioner
        self._setup()

    def _setup(self) -> None:
        """Build the multilevel ILU and low-rank corrections."""
        n = self.n
        nlev = self.nlev
        lev_ptr = self.lev_ptr
        A = self.A

        # Store level data
        self.levels: List[Dict[str, Any]] = []

        # Phase 1: ILU factorization on each level
        for levi in range(nlev - 1):
            n_s = lev_ptr[levi]
            n_e = lev_ptr[levi + 1]

            level = {}

            # Extract blocks
            # A_level = A[n_s:n, n_s:n]  # Full remaining matrix
            B = A[n_s:n_e, n_s:n_e]  # Interior block
            F = A[n_s:n_e, n_e:n]  # Upper-right coupling
            E = A[n_e:n, n_s:n_e]  # Lower-left coupling
            C = A[n_e:n, n_e:n]  # Schur complement region

            level["B"] = B.tocsr()
            level["F"] = F.tocsr()
            level["E"] = E.tocsr()
            level["C"] = C.tocsr()
            level["n_s"] = n_s
            level["n_e"] = n_e
            level["nB"] = n_e - n_s
            level["nC"] = n - n_e

            # ILU of B
            if self.ilu_type == "iluk":
                level["ilu_B"] = iluk(B, lfil=self.level_k)
            else:
                level["ilu_B"] = ilut(B, droptol=self.droptol, lfil=self.lfil)

            self.levels.append(level)

        # Last level: ILU of remaining block
        n_s = lev_ptr[nlev - 1]
        C_last = A[n_s:n, n_s:n]

        level_last = {}
        level_last["C"] = C_last.tocsr()
        level_last["n_s"] = n_s
        level_last["nC"] = n - n_s

        if self.ilu_type == "iluk":
            level_last["ilu_C"] = iluk(C_last, lfil=self.level_k)
        else:
            level_last["ilu_C"] = ilut(C_last, droptol=self.droptol, lfil=self.lfil)

        self.levels.append(level_last)

        # Phase 2: Build low-rank corrections (bottom-up)
        if self.rank_k > 0:
            for levi in range(nlev - 2, -1, -1):
                self._build_low_rank(levi)
        else:
            # No low-rank correction
            for levi in range(nlev - 1):
                level = self.levels[levi]
                nC = level["nC"]
                level["Z"] = np.zeros((nC, 0))
                level["G"] = np.zeros((0, 0))

    def _build_low_rank(self, levi: int) -> None:
        """Build low-rank correction for level levi."""
        level = self.levels[levi]
        nC = level["nC"]

        if nC == 0 or self.rank_k == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        rank_k = min(self.rank_k, nC)

        # Define the SCinv operator: x -> (I - S*C^{-1}) * x
        # Where S = C - E * B^{-1} * F is the exact Schur complement
        def SCinv(x):
            # y = x
            y = x.copy()

            # y1 = C^{-1} * x (solve with C using recursive solve)
            y1 = self._solve_C(x, levi + 1)

            # y = y - C * y1
            y = y - level["C"] @ y1

            # y1 = F * y1
            y1 = level["F"] @ y1

            # y1 = B^{-1} * y1
            y1 = level["ilu_B"].solve(y1)

            # y = y + E * y1
            y = y + level["E"] @ y1

            return y

        # Run Arnoldi to find eigenvalues of SCinv, in complex arithmetic
        # for a complex matrix (parGeMSLR's complex GeMSLR path).
        work_dtype = np.result_type(self.dtype, np.float64)
        V, H, m, tits = arnoldi(
            SCinv,
            nC,
            neig=rank_k,
            neig_keep=rank_k,
            tol=self.arnoldi_tol,
            maxiter=self.arnoldi_maxiter,
            maxits=self.arnoldi_maxits,
            dtype=work_dtype,
            v0=None if self.arnoldi_rand_init else np.ones(nC, dtype=work_dtype),
            seed=self.arnoldi_seed,
        )

        if m == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        try:
            G = np.linalg.inv(np.eye(m) - H)
        except np.linalg.LinAlgError:
            warnings.warn(
                "Low-rank correction matrix (I - H) is singular; "
                "falling back to zero correction.",
                RuntimeWarning,
                stacklevel=2,
            )
            V = V[:, :0]
            G = H[:0, :0]

        level["Z"] = V  # Ritz vectors
        level["G"] = G  # Low-rank coefficient matrix

    def _solve_C(self, x: npt.NDArray[Any], levi: int) -> npt.NDArray[Any]:
        """
        Solve with C block at level levi (recursive).

        This is used during low-rank construction to approximate C^{-1}.
        """
        if levi >= self.nlev:
            return x

        level = self.levels[levi]

        if levi == self.nlev - 1:
            # Last level: direct ILU solve
            return level["ilu_C"].solve(x)
        else:
            # Recursive solve
            return self._solve_level(x, levi)

    def _solve_level(self, x: npt.NDArray[Any], levi: int) -> npt.NDArray[Any]:
        """
        Apply preconditioner solve at level levi.

        Implements the recursive GeMSLR solve:
        1. Split x into (xB, xC)
        2. zB = ILU(B)^{-1} * xB
        3. zC = xC - E * zB
        4. Apply the projected inverse on Z and the shift on its complement
        5. yC = solve_level(zC, levi+1)  (recursive)
        6. yB = zB - ILU(B)^{-1} * F * yC
        7. return (yB, yC)
        """
        if levi >= self.nlev:
            return x

        level = self.levels[levi]

        if levi == self.nlev - 1:
            # Last level: direct ILU solve
            return level["ilu_C"].solve(x)

        nB = level["nB"]

        # Split input
        xB = x[:nB]
        xC = x[nB:]

        # Solve with B
        zB = level["ilu_B"].solve(xB)

        # Update C part
        zC = xC - level["E"] @ zB

        # Apply low-rank correction
        Z = level["Z"]
        if Z.shape[1]:
            # Z has orthonormal columns; its projector is Z Z^H (conjugate
            # transpose for complex data).
            ZH = Z.conj().T
            coefficients = ZH @ zC
            corrected = Z @ (level["G"] @ coefficients)
            if Z.shape[1] < len(zC):
                omitted = zC - Z @ coefficients
                if self._schur_scale != 1:
                    omitted -= Z @ (ZH @ omitted)
                corrected += self._schur_scale * omitted
        else:
            corrected = self._schur_scale * zC

        # Recursive solve with C
        yC = self._solve_level(corrected, levi + 1)

        # Back-substitute
        yB = zB - level["ilu_B"].solve(level["F"] @ yC)

        return np.concatenate([yB, yC])

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Apply preconditioner: y = M^{-1} * b.

        Parameters
        ----------
        b : ndarray
            Input vector.

        Returns
        -------
        y : ndarray
            Preconditioned vector.
        """
        b = np.asarray(b)
        if b.shape not in ((self.n,), (self.n, 1)):
            raise ValueError(
                f"b must have shape ({self.n},) or ({self.n}, 1), got {b.shape}"
            )
        b = b.reshape(-1)

        # Apply permutation
        b_perm = b[self.p]

        # Solve in permuted space
        y_perm = self._solve_level(b_perm, 0)

        # Apply inverse permutation
        y = y_perm[self.p_inv]

        return y

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """Make preconditioner callable for FGMRES compatibility."""
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        """Convert to scipy LinearOperator."""
        return LinearOperator(
            shape=(self.n, self.n),
            matvec=self.solve,
            dtype=self.dtype
        )

    @property
    def nnz_ilu(self) -> int:
        """Total nonzeros in ILU factors."""
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            total += level["ilu_B"].nnz
        # Last level
        total += self.levels[-1]["ilu_C"].nnz
        return total

    @property
    def nnz_lowrank(self) -> int:
        """Total nonzeros in low-rank corrections."""
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            if "Z" in level:
                total += level["Z"].size + level["G"].size
        return total

    @property
    def nnz(self) -> int:
        """Total nonzeros in preconditioner."""
        return self.nnz_ilu + self.nnz_lowrank

    def fill_factor(self) -> float:
        """Compute fill factor relative to original matrix."""
        if self.A_orig.nnz == 0:
            return 0.0 if self.nnz == 0 else float("inf")
        return self.nnz / self.A_orig.nnz

    def __repr__(self) -> str:
        s = f"GeMSLR(n={self.n}, nlev={self.nlev}"
        s += f", nnz_ilu={self.nnz_ilu}, nnz_lr={self.nnz_lowrank}"
        s += f", fill={self.fill_factor():.2f})"
        return s
