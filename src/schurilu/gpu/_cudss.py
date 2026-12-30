"""Sparse LU on an NVIDIA GPU with cuDSS, and Schur complements from a partial factorization."""
from __future__ import annotations

import glob
import os
import sys
import warnings
import weakref
from contextlib import contextmanager, nullcontext
from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from schurilu import backend as _backend
from schurilu._params import check_nB

from ._direct import (
    Columns, DirectSolver, csr_tensor, current_stream, record, torch, torch_device, unwrap,
)

# cudaDataType_t
_CUDA_TYPES = {
    torch.float32: 0, torch.float64: 1, torch.complex64: 4, torch.complex128: 5,
    torch.int32: 10, torch.int64: 24,
}


_INT32_MAX = 2**31 - 1


def _load():
    """The cuDSS bindings of nvmath-python."""
    major = (torch.version.cuda or "").split(".")[0]
    extra = "gpu-cu12" if major == "12" else "gpu"
    if sys.version_info < (3, 11):
        raise ImportError("cuDSS needs Python 3.11 or later")
    try:
        from nvmath.bindings import cudss
        version = cudss.get_property(0), cudss.get_property(1)
    except Exception as exc:  # nvmath reports a missing shared library with its own exception types
        raise ImportError(f"cuDSS is not installed for this PyTorch (CUDA {torch.version.cuda}). "
                          f"Install schurilu[{extra}]") from exc
    if version[0] != 1:
        raise ImportError(f"cuDSS 1.x is required, found {version[0]}.{version[1]}. "
                          f"Install schurilu[{extra}]")
    return cudss


def _threading_library() -> Optional[str]:
    """The OpenMP layer in the cuDSS wheel, which threads the ordering on the CPU."""
    if not sys.platform.startswith("linux"):
        return None
    from cuda import pathfinder

    path = pathfinder.load_nvidia_dynamic_lib("cudss").abs_path
    found = sorted(glob.glob(os.path.join(os.path.dirname(path or ""), "libcudss_mtlayer_gomp.so*")))
    return found[0] if found else None


def _scope(device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


class _Handle:
    """cuDSS objects for one matrix. They are destroyed together with this object."""

    def __init__(self, lib, A: torch.Tensor, schur: Optional[np.ndarray] = None,
                 wide: bool = False) -> None:
        self.lib = lib
        self.device = A.device
        self.n = A.shape[0]
        self.dtype = A.dtype
        self._vectors: dict[int, tuple[int, int]] = {}
        self._failed = False
        # cuDSS wants one integer type for A, the Schur flags and S.
        wide = wide or max(self.n, A.values().numel()) > _INT32_MAX
        self._index = torch.int64 if wide else torch.int32
        # cuDSS reads these arrays again in later phases.
        self._arrays = (A.crow_indices().to(self._index), A.col_indices().to(self._index), A.values())
        # A cuDSS data object runs all its phases on the stream of its analysis.
        self.stream = current_stream(self.device)
        self._created: list[tuple] = []
        self.release = weakref.finalize(self, _destroy, self.device, self.stream, self._created)
        try:
            self._setup(schur, wide)
        except BaseException:
            self.release()
            raise

    def _setup(self, schur, wide) -> None:
        lib = self.lib
        with _scope(self.device), self._errors("to set up the matrix"):
            self.handle = self._keep(lib.create(), lib.destroy)
            self.config = self._keep(lib.config_create(), lib.config_destroy)
            self.data = self._keep(lib.data_create(self.handle), lib.data_destroy, self.handle)
            lib.set_stream(self.handle, self.stream.cuda_stream)
            if self.device.type == "cuda":
                threads = _threading_library()
                if threads is not None:
                    lib.set_threading_layer(self.handle, threads)
            self.matrix = self._csr(self.n, *self._arrays)
            if schur is not None:
                # Schur mode does not work together with matching, which is on by default.
                self._configure(lib.ConfigParam.MATCHING_ALG, int(lib.MatchingAlg.NONE))
                self._configure(lib.ConfigParam.SCHUR_MODE, 1)
                flags = schur.astype(np.int64 if wide else np.int32)
                lib.data_set(self.handle, self.data, int(lib.DataParam.USER_SCHUR_INDICES),
                             flags.ctypes.data, flags.nbytes)
                self._flags = flags
        x, b = torch.zeros((2, 1, self.n), dtype=self.dtype, device=self.device).unbind()
        self.execute(lib.Phase.ANALYSIS, x, b)
        self.execute(lib.Phase.FACTORIZATION, x, b)
        self.stream.synchronize()
        info = int(self.get(lib.DataParam.INFO, np.int32)[0])
        if info != 0:
            raise RuntimeError(f"cuDSS could not factor the matrix (info={info})")
        self.perturbed = int(self.get(lib.DataParam.NPIVOTS, np.int64 if wide else np.int32)[0])
        self.lu_nnz = int(self.get(lib.DataParam.LU_NNZ, np.int64)[0])

    def _keep(self, item, destroy, *owner):
        """Note how to destroy a new cuDSS object."""
        self._created.append((destroy, *owner, item))
        return item

    @contextmanager
    def _errors(self, what):
        try:
            yield
        except self.lib.cuDSSError as exc:
            # After most errors cuDSS allows no further call with the same data object.
            self._failed = True
            full = "ALLOC_FAILED" in str(exc)
            raise (torch.cuda.OutOfMemoryError if full else RuntimeError)(
                f"cuDSS failed {what}: {exc}") from exc

    def _csr(self, n, ptr, col, val) -> int:
        lib = self.lib
        matrix = lib.matrix_create_csr(
            n, n, val.numel(), ptr.data_ptr(), 0, col.data_ptr(), val.data_ptr(),
            _CUDA_TYPES[self._index], _CUDA_TYPES[self._index], _CUDA_TYPES[self.dtype],
            int(lib.MatrixType.GENERAL), int(lib.MatrixViewType.FULL), int(lib.IndexBase.ZERO))
        return self._keep(matrix, lib.matrix_destroy)

    def _configure(self, name, value):
        setting = np.array([value], dtype=np.int32)
        self.lib.config_set(self.config, int(name), setting.ctypes.data, setting.nbytes)

    def get(self, name, dtype, size=1):
        value = np.zeros(size, dtype=dtype)
        written = np.zeros(1, dtype=np.uint64)
        with _scope(self.device), self._errors(f"to return {name.name}"):
            self.lib.data_get(self.handle, self.data, int(name), value.ctypes.data, value.nbytes,
                              written.ctypes.data)
        return value

    def execute(self, phase, x: torch.Tensor, b: torch.Tensor) -> None:
        """Run a phase on (k, n) tensors, which cuDSS reads as column-major n x k matrices."""
        lib, k = self.lib, b.shape[0]
        if self._failed:
            raise RuntimeError("cuDSS failed in an earlier solve; factor the matrix again")
        current = current_stream(self.device)
        with _scope(self.device), self._errors(f"in phase {int(phase)}"):
            if k in self._vectors:
                xd, bd = self._vectors[k]
                lib.matrix_set_values(xd, x.data_ptr())
                lib.matrix_set_values(bd, b.data_ptr())
            else:
                kind = _CUDA_TYPES[self.dtype], int(lib.Layout.COL_MAJOR)
                xd = self._keep(lib.matrix_create_dn(self.n, k, self.n, x.data_ptr(), *kind),
                                lib.matrix_destroy)
                bd = self._keep(lib.matrix_create_dn(self.n, k, self.n, b.data_ptr(), *kind),
                                lib.matrix_destroy)
                self._vectors[k] = xd, bd
            if current != self.stream:
                self.stream.wait_stream(current)
            try:
                lib.execute(self.handle, int(phase), self.config, self.data, self.matrix, xd, bd)
            finally:
                if current != self.stream:
                    current.wait_stream(self.stream)
                    record(self.stream, x, b)

    def schur_shape(self) -> Tuple[int, int]:
        m, _, nnz = (int(v) for v in self.get(self.lib.DataParam.SCHUR_SHAPE, np.int64, 3))
        return m, nnz

    def schur_complement(self) -> torch.Tensor:
        lib = self.lib
        m, nnz = self.schur_shape()
        ptr = torch.zeros(m + 1, dtype=self._index, device=self.device)
        col = torch.zeros(nnz, dtype=self._index, device=self.device)
        val = torch.zeros(nnz, dtype=self.dtype, device=self.device)
        with _scope(self.device), self._errors("to return the Schur complement"):
            target = np.array([self._csr(m, ptr, col, val)], dtype=np.int64)
            written = np.zeros(1, dtype=np.uint64)
            lib.data_get(self.handle, self.data, int(lib.DataParam.SCHUR_MATRIX),
                         target.ctypes.data, target.nbytes, written.ctypes.data)
        self.stream.synchronize()
        S = torch.sparse_csr_tensor(ptr, col, val, size=(m, m), device=self.device,
                                    check_invariants=False)
        return csr_tensor(S, self.device, False, copy=False)


def _factor(lib, A, schur=None, wide=False) -> _Handle:
    """Build a handle. If the card is full, return PyTorch's cached memory and try once more."""
    try:
        return _Handle(lib, A, schur, wide)
    except torch.cuda.OutOfMemoryError:
        pass
    if A.device.type == "cuda":
        torch.cuda.empty_cache()
    return _Handle(lib, A, schur, wide)


def _destroy(device, stream, created):
    with _scope(device):
        stream.synchronize()
        while created:
            destroy, *args = created.pop()
            destroy(*args)


def _powers(A, rows, n):
    """Powers of two that bring the largest entry in each row (or column) to about 1."""
    size = A.abs()
    largest = torch.zeros(n, dtype=size.dtype, device=A.device).scatter_reduce(0, rows, size, "amax")
    # The clamp keeps the powers finite when all entries of a row are subnormal.
    shift = -torch.frexp(largest)[1]
    shift = shift.clamp(max=int(np.frexp(torch.finfo(largest.dtype).max)[1]) - 1)
    return torch.where(largest > 0, torch.ldexp(torch.ones_like(largest), shift), 1)


def _match_rows(A, nB) -> Optional[Tuple[Optional[torch.Tensor], Tuple[torch.Tensor, ...]]]:
    """An order of the leading nB rows with the largest product on the diagonal of B, and scales.

    The scales of the rows and columns of B bring this diagonal to about 1 and the other entries to
    about 1 at most. The order is None if B has the largest product already. The result is None if
    every order leaves a zero on the diagonal, or without the compiled kernels.
    """
    if _backend._core is None:
        return None
    end = int(A.crow_indices()[nB])
    ptr, col, val = (v.cpu().numpy() for v in (
        A.crow_indices()[:nB + 1], A.col_indices()[:end], A.values()[:end]))
    val = abs(val.astype(np.result_type(val.dtype, np.float64)))
    B = csr_matrix((val, col, ptr), shape=(nB, A.shape[0]))[:, :nB]
    rows, u, v = _backend._core.match_rows(B.indptr, B.indices, B.data, nB)
    if len(rows) == 0:
        return None
    order: Optional[torch.Tensor] = None
    old, new = B.diagonal(), B[rows].diagonal()
    if old.all() and np.log(old).sum() >= np.log(new).sum() - 1e-8 * nB:
        rows = np.arange(nB)
    else:
        order = torch.from_numpy(np.concatenate((rows, np.arange(nB, A.shape[0]))))
    # Powers of two. A factor can move from the rows to the columns, so center both in the range.
    u, v = u[rows] / np.log(2), v / np.log(2)
    middle = (np.median(u) - np.median(v)) / 2
    real = torch.finfo(A.dtype)
    limit = int(np.frexp(real.max)[1]) - 2
    scales = (np.ldexp(1.0, np.clip(np.rint(e), -limit, limit).astype(np.int32))
              for e in (u - middle, v + middle))
    dtype = torch.float32 if real.bits == 32 else torch.float64
    try:
        return (order if order is None else order.to(A.device),
                tuple(torch.from_numpy(e).to(A.device, dtype) for e in scales))
    except RuntimeError:  # no memory
        return None


def _is_better(second: float, first: Optional[float], tolerance: float) -> bool:
    """Whether to keep the factors of the matched rows, from the errors of two trial solves.

    They stay if they are accurate and no worse, or if they halve the error.
    """
    if first is None:
        return second <= tolerance
    rounding = 10 * tolerance**2  # tolerance is the square root of the machine precision
    return second < 0.5 * first or second <= min(tolerance, max(2 * first, rounding))


def _permute_rows(A, order):
    """The matrix whose row i is row order[i] of A."""
    ptr, count = A.crow_indices(), A.crow_indices().diff()[order]
    new = torch.zeros_like(ptr)
    new[1:] = torch.cumsum(count, 0)
    entry = torch.arange(A.values().numel(), device=A.device)
    entry += torch.repeat_interleave(ptr[:-1][order] - new[:-1], count)
    return torch.sparse_csr_tensor(new, A.col_indices()[entry], A.values()[entry], size=A.shape,
                                   device=A.device, check_invariants=False)


class Eliminated(NamedTuple):
    """The state between CuDSSResult.eliminate and back_substitute."""

    owner: Any
    rows: torch.Tensor
    like: Columns


class CuDSSResult(DirectSolver):
    """LU factors of the leading nB rows and columns, and the Schur complement S of the rest."""

    def __init__(self, lib, A: torch.Tensor, nB: int, check_stability: bool = True) -> None:
        super().__init__(A.shape[0], A.dtype, A.device)
        self.nB = nB
        self.S: Optional[torch.Tensor] = None
        self.n_pivot_replaced = 0
        self._handle: Optional[_Handle] = None
        self._lib = lib
        self._scales: Any = None
        self._order: Optional[torch.Tensor] = None
        if nB == 0:
            self.S = A if self.n else None
            return
        tolerance = torch.finfo(self._torch_dtype).eps ** 0.5
        self._factor(A)
        error = self._trial_error(A) if check_stability else 0.0
        if nB < self.n and (self.n_pivot_replaced or not error <= tolerance):
            # In Schur mode cuDSS pivots only within diagonal blocks and cannot match rows itself.
            matching = _match_rows(A, nB)
            if matching is not None:
                order, scales = matching
                first = self._compared_error(A, scales[1])
                self._factor_matched(A, order, scales)
                second = self._compared_error(A, scales[1])
                if second is not None and _is_better(second, first, tolerance):
                    error = second
                else:
                    self._release()
                    self._order = None
                    self._factor(A)
                    error = error if first is None else first
                if not check_stability:
                    error = 0.0
        if self.n_pivot_replaced:
            warnings.warn(f"cudss: replaced {self.n_pivot_replaced} zero or tiny pivot(s)",
                          RuntimeWarning, stacklevel=3)
        if not error <= tolerance:
            warnings.warn(f"cudss: the factors are inaccurate, a trial solve has relative "
                          f"backward error {error:.1e}", RuntimeWarning, stacklevel=3)

    def _factor_matched(self, A, order, scales):
        """Factor again with matched rows. No factors are left if this fails."""
        self._release()
        self._order = order
        try:
            self._factor(A if order is None else _permute_rows(A, order), scales)
        except RuntimeError:  # the new order can have more fill than the card can hold
            self._release()

    def _compared_error(self, A, columns) -> Optional[float]:
        """The trial error in the units of the matching, None without factors or memory for it."""
        if self._handle is None:
            return None
        try:
            return self._trial_error(A, columns)
        except RuntimeError:
            return None

    def _factor(self, A, scales=None):
        lib = self._lib
        if self.nB == self.n:
            self._handle = handle = _factor(lib, A)
        else:
            scaled = self._equilibrate(A, scales)
            schur = np.arange(self.n) >= self.nB
            self._handle = handle = _factor(lib, scaled, schur)
            if handle.schur_shape()[1] > _INT32_MAX and handle._index == torch.int32:
                handle.release()
                self._handle = handle = _factor(lib, scaled, schur, wide=True)
            self.S = handle.schur_complement()
        self.n_pivot_replaced = handle.perturbed

    def _release(self):
        """Free the factors on the card before the next factorization."""
        if self._handle is not None:
            self._handle.release()
        self._handle = self.S = self._scales = None

    def _trial_error(self, A, columns=None) -> float:
        """Componentwise backward error of one solve, and of S if there is one.

        For random b and y, x = [inv(B) (b_B - F y); y] satisfies A x = [b_B; S y + b_C - g].
        With the column scales of B as columns, b and y follow the sizes of the rows and columns.
        Otherwise good factors can have a large error when these sizes are far apart.
        """
        n, nB = self.n, self.nB
        rng = np.random.default_rng(0)
        size = float(A.values().abs().max()) if A.values().numel() else 1.0
        size = 1.0 if size == 0 else size
        b, y = (torch.from_numpy(rng.uniform(0.5, 1.5, m)).to(self.device, self._torch_dtype)
                for m in (n, n - nB))
        magnitudes = torch.sparse_csr_tensor(A.crow_indices(), A.col_indices(), A.values().abs(),
                                             size=A.shape, device=self.device,
                                             check_invariants=False)
        if columns is not None:
            rows = magnitudes @ torch.cat((columns, columns.new_zeros(n - nB)))
            rows = torch.repeat_interleave(rows, A.crow_indices().diff())
            ratio = torch.where(rows > 0, magnitudes.values() / rows, 0)
            largest, entry = (torch.zeros(n, dtype=ratio.dtype, device=self.device).scatter_reduce(
                0, A.col_indices().to(torch.int64), v, "amax")[nB:]
                for v in (ratio, magnitudes.values()))
            # Rows without entries in B's columns do not limit y, so keep A y in range as well.
            limit = torch.finfo(ratio.dtype).max / (64 * n)
            y = y * torch.minimum(1 / torch.where(largest > 0, largest, 1), limit / entry.clamp(min=1))
            rows = magnitudes @ torch.cat((columns, y.abs()))
            b = b * torch.where(rows > 0, rows, 1)
        elif size > 1:
            y = y / size  # keep A x in range
        else:
            b = b * size
        if self.S is None:
            x = self.solve(b)
            target, scale = b, b.abs()
        else:
            w, g = self.eliminate(b)
            x = self.back_substitute(w, y)
            S = self.S
            grown = torch.sparse_csr_tensor(S.crow_indices(), S.col_indices(), S.values().abs(),
                                            size=S.shape, device=self.device,
                                            check_invariants=False)
            target = torch.cat((b[:nB], S @ y + b[nB:] - g))
            scale = torch.cat((b[:nB].abs(), grown @ y.abs() + b[nB:].abs() + g.abs()))
        scale = scale + magnitudes @ x.abs()
        error = float(((A @ x - target).abs() / scale).max())
        return error if error == error else float("inf")

    def _equilibrate(self, A, scales=None):
        # cuDSS replaces pivots below an absolute threshold. Without matching it does not scale A,
        # so scale B. S does not depend on the scaling of the rows and columns of B.
        ptr, col, val = A.crow_indices(), A.col_indices(), A.values()
        n, nB = self.n, self.nB
        row = torch.repeat_interleave(torch.arange(n, device=A.device), ptr.diff())
        col = col.to(torch.int64)
        if scales is None:
            leading = (row < nB) & (col < nB)
            r = _powers(val * leading, row, n)
            c = _powers(val * r[row] * leading, col, n)
        else:
            r, c = (torch.cat((s, s.new_ones(n - nB))) for s in scales)
        self._scales = r[:nB], c[:nB]
        return torch.sparse_csr_tensor(ptr, A.col_indices(), val * r[row] * c[col], size=A.shape,
                                       device=self.device, check_invariants=False)

    @property
    def nnz(self) -> int:
        """Entries in the LU factors and S."""
        factors = 0 if self._handle is None else self._handle.lu_nnz
        return factors + (0 if self.S is None else self.S.values().numel())

    def _tensors(self):
        scales = () if self._scales is None else self._scales
        return scales if self._order is None else (*scales, self._order)

    def _solve(self, B):
        if self._handle is not None and self.nB == self.n:
            X = torch.empty_like(B)
            self._handle.execute(self._lib.Phase.SOLVE, X, B)
            return X
        rest = B[:, self.nB:].clone()
        B = B.clone()
        B[:, self.nB:] = 0
        X = self._back(self._forward(B), torch.zeros_like(rest))
        X[:, self.nB:] = rest
        return X

    def _forward(self, B):
        if self._handle is None:
            return B
        B = B.clone() if self._order is None else B[:, self._order]
        B[:, :self.nB] *= self._scales[0]
        W = torch.empty_like(B)
        phase = self._lib.Phase
        self._handle.execute(phase.SOLVE_FWD_PERM | phase.SOLVE_FWD, W, B)
        return W

    def _back(self, W, Y):
        W = W.clone()
        W[:, self.nB:] = Y
        if self._handle is None:
            return W
        X = torch.empty_like(W)
        phase = self._lib.Phase
        self._handle.execute(phase.SOLVE_BWD | phase.SOLVE_BWD_PERM, X, W)
        X[:, :self.nB] *= self._scales[1]
        X[:, self.nB:] = Y
        return X

    def _check_partial(self):
        if self.S is None:
            raise ValueError("a partial factorization with a Schur complement is required")

    def eliminate(self, b) -> tuple[Any, Any]:
        """Return (w, g), where g = b_C - E inv(B) b_B is the right-hand side for S."""
        self._check_partial()
        rows, like = self._enter(b)
        self._visit()
        W = self._forward(rows) if rows.numel() else rows
        return Eliminated(self, W, like), self._leave(W[:, self.nB:].clone(), like)

    def back_substitute(self, w, y) -> Any:
        """Return [inv(B) (b_B - F y); y] for the w from eliminate(b)."""
        self._check_partial()
        if not isinstance(w, Eliminated) or w.owner is not self:
            raise ValueError("w must come from eliminate of the same factorization")
        W, like = w.rows, w.like
        Y, _ = self._enter(y, self.n - self.nB, like)
        self._visit()
        return self._leave(self._back(W, Y) if W.numel() else W, like)

    def with_schur_solver(self, solver) -> "TwoLevelSolver":
        """Combine the factors with a solver for S."""
        return TwoLevelSolver(self, solver)

    def __repr__(self) -> str:
        return (f"CuDSSResult(n={self.n}, nB={self.nB}, nnz={self.nnz}, "
                f"dtype={self.dtype}, device={self.device})")


class TwoLevelSolver:
    """Solve with [B F; E C] from factors of B and a solver for the Schur complement."""

    tensors = True
    accepts_blocks = True

    def __init__(self, factors: CuDSSResult, solver) -> None:
        factors._check_partial()
        m = factors.n - factors.nB
        if getattr(solver, "shape", (m, m)) != (m, m):
            raise ValueError(f"Schur solver must have shape ({m}, {m})")
        self.factors = factors
        self.schur_solver = solver
        self.n, self.shape = factors.n, factors.shape
        self.dtype, self.device = factors.dtype, factors.device
        self._apply = getattr(solver, "solve", solver)

    @property
    def nnz(self) -> int:
        """Entries in the factors of the leading block and of S."""
        from schurilu.preconditioners._storage import factor_nnz

        S: Any = self.factors.S
        return self.factors.nnz - S.values().numel() + factor_nnz(self.schur_solver)

    def solve(self, b) -> Any:
        w, g = self.factors.eliminate(b)
        return self.factors.back_substitute(w, self.factors._at_home(self._apply, g))

    __call__ = solve


def cudss(A, nB: Optional[int] = None, *, device=None, check_finite: bool = True,
          check_stability: bool = True) -> CuDSSResult:
    """Factor a sparse matrix exactly on an NVIDIA GPU with cuDSS.

    With nB < n, only the leading block B of [B F; E C] is factored, and the result holds
    S = C - E inv(B) F. If cuDSS replaces pivots of B or the factors are inaccurate, the rows of B
    are reordered for a large diagonal, B is scaled to match, and factored again. If that is no
    better, it is factored in the given order once more. S stays in the units of A.

    The device defaults to that of a tensor or a GPU matrix, and to "cuda" otherwise. With
    check_stability, one trial solve checks the accuracy and warns.
    """
    A, device = unwrap(A, device)
    device = torch_device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("cuDSS runs on NVIDIA GPUs only. On the CPU use superlu(A, droptol=0)")
    lib = _load()
    A = csr_tensor(A, device, check_finite)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(A.shape)}")
    return CuDSSResult(lib, A, check_nB(nB, A.shape[0]), check_stability)
