from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import inv, schur
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._arith import _axpy, _dot, _mul
from schurilu._operators import (
    apply_native, csr, native, native_solve, permutation, solve_columns, vectors,
)
from schurilu._params import (
    check_droptols,
    check_fill_limits,
    check_int,
    check_levels,
    check_real,
)
from schurilu.krylov import arnoldi
from schurilu.preconditioners._base import _factor_block
from schurilu.preconditioners.iluk import iluk
from schurilu.preconditioners.ilut import ilut
from schurilu.reordering import multilevel_partition
from schurilu.reordering.kway import kway_available, multilevel_partition_kway
from schurilu.reordering.ordering import _blocks
from schurilu.utils._helpers import ensure_csr


def _check_partition(p, lev_ptr, n):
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


def _drop_unit_eigenvalues(V, H, tol):
    """Remove the Schur directions of H whose eigenvalue lies within tol of 1."""
    m = len(H)
    if m == 0:
        return V, H, 0
    values = np.linalg.eigvals(H)
    scale = max(1.0, float(np.max(np.abs(values))))
    if not np.any(np.abs(1 - values) <= tol * scale):
        return V, H, 0
    cutoff = tol * scale
    if np.iscomplexobj(H):
        T, Q, keep = schur(H, output="complex", sort=lambda z: abs(1 - z) > cutoff)
    else:
        T, Q, keep = schur(H, output="real",
                           sort=lambda re, im: np.hypot(1 - re, im) > cutoff)
    return V @ Q[:, :keep], T[:keep, :keep], m - keep


@native_solve
class _SchurError:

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
        op = self.parent._native_level(self.index, dtype, error=True)
        runtime = _backend._runtime()
        return op if runtime is None else ("parallel", runtime, op)


@native_solve
class GeMSLR:
    """Multilevel ILU with low-rank Schur complement corrections."""

    def __init__(
        self,
        A: Union[spmatrix, npt.ArrayLike],
        p: Optional[npt.ArrayLike] = None,
        lev_ptr: Optional[npt.ArrayLike] = None,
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
        check_finite: bool = True,
        check_stability: bool = True,
    ) -> None:
        A = ensure_csr(A, finite=check_finite)
        self.check_finite = bool(check_finite)
        self.check_stability = bool(check_stability)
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
        if any(level["Z"].shape[1] for level in self.levels[:-1]):
            self.dtype = np.result_type(self.dtype, np.float64)

    def _factor_block(self, block):
        if self.ilu_type == "iluk":
            return _factor_block(iluk, block, self.A_orig.data, lfil=self.level_k,
                                 backend=self.backend, check_finite=self.check_finite,
                                 check_stability=self.check_stability)
        return _factor_block(ilut, block, self.A_orig.data, droptol=self.droptol, lfil=self.lfil,
                             backend=self.backend, check_finite=self.check_finite,
                             check_stability=self.check_stability)

    def _setup(self, blocks) -> None:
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

        for levi in range(nlev - 2, -1, -1):
            self._build_low_rank(levi)

    def _build_low_rank(self, levi: int) -> None:
        level = self.levels[levi]
        nC = level["nC"]

        if nC == 0 or self.rank_k == 0:
            level["Z"] = np.zeros((nC, 0))
            level["G"] = np.zeros((0, 0))
            return

        rank_k = min(self.rank_k, nC)

        schur_error = _SchurError(self, levi)
        work_dtype = np.result_type(self.dtype, np.float64)
        self._unit_tol = float(np.sqrt(np.finfo(work_dtype).eps))
        if rank_k == nC and self.arnoldi_maxiter >= nC:
            m = nC
            V = np.eye(nC, dtype=work_dtype)
            if self.backend == "cpp":
                columns = _backend._core.materialize(schur_error._native(work_dtype), V[0])
                H = columns.reshape(nC, nC).T
            else:
                H = np.column_stack([schur_error(v) for v in V])
            if not np.isfinite(H).all():
                warnings.warn("GeMSLR: skipping non-finite Schur correction",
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

        V, H, dropped = _drop_unit_eigenvalues(V, H, self._unit_tol)
        if dropped:
            warnings.warn(
                f"GeMSLR: dropped {dropped} low-rank direction(s) with eigenvalue "
                "within sqrt(eps) of 1 (near-singular Schur complement)",
                RuntimeWarning,
                stacklevel=2,
            )
            m = len(H)
            if m == 0:
                level["Z"] = np.zeros((nC, 0))
                level["G"] = np.zeros((0, 0))
                return

        try:
            G = inv(np.eye(m) - H)
        except np.linalg.LinAlgError:
            warnings.warn(
                "GeMSLR: singular I - H, skipping correction",
                RuntimeWarning,
                stacklevel=2,
            )
            V = V[:, :0]
            G = H[:0, :0]

        level["Z"] = V
        level["G"] = G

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

        corrected = self._correct(level, zC)

        yC = self._solve_level(corrected, levi + 1)
        yB = zB - level["ilu_B"].solve(level["F"] @ yC)

        return np.concatenate([yB, yC])

    def _correct(self, level, x):
        """Apply Z G Z^H x + shift (I - Z Z^H) x in the compiled backend's order."""
        Z, G = level["Z"], level["G"]
        rank = Z.shape[1]
        if rank == 0:
            return self._schur_scale * x
        dtype = x.dtype
        Z = Z.astype(dtype, copy=False)
        G = G.astype(dtype, copy=False)
        coefficients = np.array([_dot(Z[:, j], x) for j in range(rank)], dtype=dtype)
        y = np.zeros_like(x)
        for j in range(rank):
            a = dtype.type(0)
            for k in range(rank):
                a += _mul(G[j, k], coefficients[k])
            _axpy(y, a, Z[:, j])
        if rank == len(x):
            return y
        omitted = x.copy()
        for j in range(rank):
            _axpy(omitted, -coefficients[j], Z[:, j])
        if self._schur_scale != 1:
            for j in range(rank):
                coefficients[j] = _dot(Z[:, j], omitted)
            for j in range(rank):
                _axpy(omitted, -coefficients[j], Z[:, j])
        _axpy(y, dtype.type(self._schur_scale), omitted)
        return y

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        rhs = vectors(b, self.n)
        dtype = np.result_type(self.dtype, rhs.dtype)
        b = np.ascontiguousarray(rhs, dtype=dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return apply_native(self._native(dtype), b)
        if b.ndim == 2:
            return solve_columns(self.solve, b, dtype)
        y_perm = self._solve_level(b[self.p], 0)
        return y_perm[self.p_inv]

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        return LinearOperator(
            shape=(self.n, self.n),
            matvec=self.solve,
            dtype=self.dtype
        )

    @property
    def nnz_ilu(self) -> int:
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            total += level["ilu_B"].nnz
        total += self.levels[-1]["ilu_C"].nnz
        return total

    @property
    def nnz_lowrank(self) -> int:
        total = 0
        for levi in range(self.nlev - 1):
            level = self.levels[levi]
            if "Z" in level:
                total += level["Z"].size + level["G"].size
        return total

    @property
    def nnz(self) -> int:
        return self.nnz_ilu + self.nnz_lowrank

    def fill_factor(self) -> float:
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
