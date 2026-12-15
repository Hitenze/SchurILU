"""Multilevel ILU with low-rank corrections to the Schur complement (GeMSLR)."""

from __future__ import annotations

from typing import Optional, List, Any, Dict, Union
import warnings
import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import csr, native, permutation, vector
from schurilu.krylov import arnoldi
from schurilu.preconditioners.ilut import ilut
from schurilu.preconditioners.iluk import iluk
from schurilu.preconditioners._params import (
    check_droptols, check_fill_limits, check_int, check_levels,
    check_real,
)
from schurilu.reordering import multilevel_partition
from schurilu.reordering.ordering import _blocks
from schurilu.reordering.kway import kway_available, multilevel_partition_kway
from schurilu.utils._helpers import ensure_csr


def _check_partition(p, lev_ptr, n):
    """Validate a user-supplied permutation and level pointer."""
    p = permutation(p, n)
    lev_ptr = np.asarray(lev_ptr)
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


class _SchurError:
    """Matrix-free action of I - (C - E B^{-1} F) M_C."""

    def __init__(self, parent, index):
        self.parent = parent
        self.index = index
        self.backend = parent.backend

    def __call__(self, x):
        level = self.parent.levels[self.index]
        cx = self.parent._solve_level(x, self.index + 1)
        residual = x - level["C"] @ cx
        interior = level["ilu_B"].solve(level["F"] @ cx)
        return residual + level["E"] @ interior

    def _native(self, dtype):
        return self.parent._native_level(self.index, dtype, error=True)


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
        *,
        backend: Optional[str] = None,
    ) -> None:
        A = ensure_csr(A, finite=True)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"Matrix A must be square, got shape {A.shape}")

        if A.dtype.kind not in "fc":
            A = A.astype(np.result_type(A.dtype, np.float64))
        self.A_orig = A
        self.n = A.shape[0]
        self.dtype = A.dtype
        self.backend = _backend._resolve(backend, A.dtype)

        ilu_key = str(ilu_type).strip().lower() if isinstance(ilu_type, str) else ilu_type
        if ilu_key not in ("ilut", "iluk"):
            raise ValueError(f"ilu_type must be 'ilut' or 'iluk', got {ilu_type!r}")
        self.ilu_type = ilu_key
        # Validate before constructing a potentially expensive partition.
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

        self.p_inv = np.zeros(self.n, dtype=np.int64)
        self.p_inv[self.p] = np.arange(self.n)

        blocks = _blocks(self.A_orig, self.p, self.p, self.lev_ptr, self.backend)
        self.A = next(blocks)
        self._setup(blocks)

    def _factor_block(self, block):
        if self.ilu_type == "iluk":
            return iluk(block, lfil=self.level_k, backend=self.backend)
        return ilut(block, droptol=self.droptol, lfil=self.lfil, backend=self.backend)

    def _setup(self, blocks) -> None:
        """Build the multilevel ILU and low-rank corrections."""
        n = self.n
        nlev = self.nlev
        lev_ptr = self.lev_ptr

        self.levels: List[Dict[str, Any]] = []

        for levi, (B, F, E, C) in enumerate(blocks):
            n_s = lev_ptr[levi]
            n_e = lev_ptr[levi + 1]

            level = {}
            level["B"] = B.tocsr()
            level["F"] = F.tocsr()
            level["E"] = E.tocsr()
            level["C"] = C.tocsr()
            level["n_s"] = n_s
            level["n_e"] = n_e
            level["nB"] = n_e - n_s
            level["nC"] = n - n_e

            level["ilu_B"] = self._factor_block(B)
            self.levels.append(level)

        n_s = lev_ptr[nlev - 1]
        C_last = self.levels[-1]["C"] if self.levels else self.A

        level_last = {}
        level_last["C"] = C_last.tocsr()
        level_last["n_s"] = n_s
        level_last["nC"] = n - n_s

        level_last["ilu_C"] = self._factor_block(C_last)
        self.levels.append(level_last)

        # The correction on each level uses the solver from the next level.
        for levi in range(nlev - 2, -1, -1):
            self._build_low_rank(levi)

    def _build_low_rank(self, levi: int) -> None:
        """Build low-rank correction for level levi."""
        level = self.levels[levi]
        nC = level["nC"]

        if nC == 0 or self.rank_k == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        rank_k = min(self.rank_k, nC)

        schur_error = _SchurError(self, levi)
        work_dtype = np.result_type(self.dtype, np.float64)
        if rank_k == nC and self.arnoldi_maxiter >= nC:
            # A single Arnoldi start can stop on a proper invariant subspace.
            # A full correction uses all nC coordinate directions instead.
            m = nC
            V = np.eye(nC, dtype=work_dtype)
            if self.backend == "cpp":
                columns = _backend._core.materialize(schur_error._native(work_dtype), V[0])
                H = columns.reshape(nC, nC).T
            else:
                H = np.column_stack([schur_error(v) for v in V])
            if not np.isfinite(H).all():
                warnings.warn("Nonfinite Schur correction; using zero correction.",
                              RuntimeWarning, stacklevel=2)
                m = 0
        else:
            V, H, m, _ = arnoldi(
                schur_error,
                nC,
                neig=rank_k,
                neig_keep=rank_k,
                tol=self.arnoldi_tol,
                maxiter=self.arnoldi_maxiter,
                maxits=self.arnoldi_maxits,
                dtype=work_dtype,
                v0=None if self.arnoldi_rand_init else np.ones(nC, dtype=work_dtype),
                seed=self.arnoldi_seed,
                backend=self.backend,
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

    def _native_level(self, index, dtype, error=False):
        level = self.levels[index]
        if index == self.nlev - 1:
            return native(level["ilu_C"], level["nC"], dtype)
        blocks = (
            level["nB"], native(level["ilu_B"], level["nB"], dtype),
            csr(level["E"], dtype), csr(level["F"], dtype),
            self._native_level(index + 1, dtype),
        )
        if error:
            return ("schur_error", *blocks, csr(level["C"], dtype))
        z = np.ascontiguousarray(level["Z"].T, dtype=dtype)
        g = np.ascontiguousarray(level["G"], dtype=dtype)
        return ("gemslr", *blocks, (len(z), z.ravel(), g.ravel(), self._schur_scale))

    def _native(self, dtype):
        return ("permute", self.p, self.p, self._native_level(0, dtype))

    def _solve_level(self, x: npt.NDArray[Any], levi: int) -> npt.NDArray[Any]:
        """Eliminate the interior, correct the interface solve, then back-substitute."""
        if levi >= self.nlev:
            return x

        level = self.levels[levi]

        if levi == self.nlev - 1:
            return level["ilu_C"].solve(x)

        nB = level["nB"]

        xB = x[:nB]
        xC = x[nB:]

        zB = level["ilu_B"].solve(xB)
        zC = xC - level["E"] @ zB

        Z = level["Z"]
        if Z.shape[1]:
            # Apply G on span(Z) and the scalar shift on its orthogonal complement.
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

        yC = self._solve_level(corrected, levi + 1)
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
        b = vector(b, self.n)
        dtype = np.result_type(self.dtype, b.dtype)
        if any(level["Z"].shape[1] for level in self.levels[:-1]):
            dtype = np.result_type(dtype, np.float64)
        b = np.ascontiguousarray(b, dtype=dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return _backend._core.apply(self._native(dtype), b)
        y_perm = self._solve_level(b[self.p], 0)
        return y_perm[self.p_inv]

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
        """Strict triangular entries and dense correction storage."""
        return self.nnz_ilu + self.nnz_lowrank

    def fill_factor(self) -> float:
        """Count pivots, couplings and low-rank storage relative to nnz(A)."""
        from ._storage import factor_nnz

        count = factor_nnz(self)
        if self.A_orig.nnz == 0:
            return 0.0 if count == 0 else float("inf")
        return count / self.A_orig.nnz

    def __repr__(self) -> str:
        s = f"GeMSLR(n={self.n}, nlev={self.nlev}"
        s += f", nnz_ilu={self.nnz_ilu}, nnz_lr={self.nnz_lowrank}"
        s += f", fill={self.fill_factor():.2f})"
        return s
