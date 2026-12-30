"""Sparse LU on an NVIDIA GPU with cuDSS, and Schur complements from a partial factorization."""
from __future__ import annotations

import glob
import os
import sys
import warnings
import weakref
from contextlib import nullcontext
from typing import Any, Optional

import numpy as np

from schurilu._params import check_nB

from ._direct import DirectSolver, csr_tensor, torch, torch_device, unwrap

# cudaDataType_t
_CUDA_TYPES = {
    torch.float32: 0, torch.float64: 1, torch.complex64: 4, torch.complex128: 5,
    torch.int32: 10, torch.int64: 24,
}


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

    def __init__(self, lib, A: torch.Tensor, schur: Optional[np.ndarray] = None) -> None:
        self.lib = lib
        self.device = A.device
        self.n = A.shape[0]
        self.dtype = A.dtype
        self._vectors: dict[int, tuple[int, int]] = {}
        index = torch.int32 if max(self.n, A.values().numel()) < 2**31 else torch.int64
        # cuDSS reads these arrays again in every phase.
        self._arrays = A.crow_indices().to(index), A.col_indices().to(index), A.values()
        self._index = index
        matrices: list[int] = []
        self._matrices = matrices
        with _scope(self.device):
            self.handle = lib.create()
            self.config = lib.config_create()
            self.data = lib.data_create(self.handle)
            self._finalizer = weakref.finalize(
                self, _destroy, lib, self.device, self.handle, self.config, self.data, matrices)
            if self.device.type == "cuda":
                threads = _threading_library()
                if threads is not None:
                    lib.set_threading_layer(self.handle, threads)
            ptr, col, val = self._arrays
            self.matrix = lib.matrix_create_csr(
                self.n, self.n, val.numel(), ptr.data_ptr(), 0, col.data_ptr(), val.data_ptr(),
                _CUDA_TYPES[index], _CUDA_TYPES[index], _CUDA_TYPES[self.dtype],
                int(lib.MatrixType.GENERAL), int(lib.MatrixViewType.FULL), int(lib.IndexBase.ZERO))
            matrices.append(self.matrix)
            if schur is not None:
                # Schur mode does not work together with matching, which is on by default.
                self._configure(lib.ConfigParam.MATCHING_ALG, int(lib.MatchingAlg.NONE))
                self._configure(lib.ConfigParam.SCHUR_MODE, 1)
                self._schur = schur.astype(np.int32)
                lib.data_set(self.handle, self.data, int(lib.DataParam.USER_SCHUR_INDICES),
                             self._schur.ctypes.data, self._schur.nbytes)
        x, b = torch.zeros((2, 1, self.n), dtype=self.dtype, device=self.device).unbind()
        self.execute(lib.Phase.ANALYSIS, x, b)
        self.execute(lib.Phase.FACTORIZATION, x, b)
        self.synchronize()
        info = int(self.get(lib.DataParam.INFO, np.int32)[0])
        if info != 0:
            raise RuntimeError(f"cuDSS could not factor the matrix (info={info})")
        self.perturbed = int(self.get(
            lib.DataParam.NPIVOTS, np.int32 if index == torch.int32 else np.int64)[0])
        self.lu_nnz = int(self.get(lib.DataParam.LU_NNZ, np.int64)[0])

    def _configure(self, name, value):
        setting = np.array([value], dtype=np.int32)
        self.lib.config_set(self.config, int(name), setting.ctypes.data, setting.nbytes)

    def get(self, name, dtype, size=1):
        value = np.zeros(size, dtype=dtype)
        written = np.zeros(1, dtype=np.uint64)
        with _scope(self.device):
            self.lib.data_get(self.handle, self.data, int(name), value.ctypes.data, value.nbytes,
                              written.ctypes.data)
        return value

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def execute(self, phase, x: torch.Tensor, b: torch.Tensor) -> None:
        """Run a phase on (k, n) tensors, which cuDSS reads as column-major n x k matrices."""
        lib, k = self.lib, b.shape[0]
        with _scope(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else 0
            lib.set_stream(self.handle, stream)
            if k in self._vectors:
                xd, bd = self._vectors[k]
                lib.matrix_set_values(xd, x.data_ptr())
                lib.matrix_set_values(bd, b.data_ptr())
            else:
                kind = _CUDA_TYPES[self.dtype], int(lib.Layout.COL_MAJOR)
                xd = lib.matrix_create_dn(self.n, k, self.n, x.data_ptr(), *kind)
                self._matrices.append(xd)
                bd = lib.matrix_create_dn(self.n, k, self.n, b.data_ptr(), *kind)
                self._matrices.append(bd)
                self._vectors[k] = xd, bd
            try:
                lib.execute(self.handle, int(phase), self.config, self.data, self.matrix, xd, bd)
            except lib.cuDSSError as exc:
                raise RuntimeError(f"cuDSS failed in phase {int(phase)}: {exc}") from exc

    def schur_complement(self) -> torch.Tensor:
        lib = self.lib
        m, _, nnz = (int(v) for v in self.get(lib.DataParam.SCHUR_SHAPE, np.int64, 3))
        ptr = torch.zeros(m + 1, dtype=torch.int32, device=self.device)
        col = torch.zeros(nnz, dtype=torch.int32, device=self.device)
        val = torch.zeros(nnz, dtype=self.dtype, device=self.device)
        with _scope(self.device):
            wrapper = lib.matrix_create_csr(
                m, m, nnz, ptr.data_ptr(), 0, col.data_ptr(), val.data_ptr(),
                _CUDA_TYPES[torch.int32], _CUDA_TYPES[torch.int32], _CUDA_TYPES[self.dtype],
                int(lib.MatrixType.GENERAL), int(lib.MatrixViewType.FULL), int(lib.IndexBase.ZERO))
            self._matrices.append(wrapper)
            target = np.array([wrapper], dtype=np.int64)
            written = np.zeros(1, dtype=np.uint64)
            lib.data_get(self.handle, self.data, int(lib.DataParam.SCHUR_MATRIX),
                         target.ctypes.data, target.nbytes, written.ctypes.data)
        self.synchronize()
        S = torch.sparse_csr_tensor(ptr, col, val, size=(m, m), check_invariants=False)
        return csr_tensor(S, self.device, False)


def _destroy(lib, device, handle, config, data, matrices):
    with _scope(device):
        for matrix in matrices:
            lib.matrix_destroy(matrix)
        lib.data_destroy(handle, data)
        lib.config_destroy(config)
        lib.destroy(handle)


def _powers(A, rows, n):
    """Powers of two that bring the largest entry in each row (or column) into [1/2, 1)."""
    size = A.abs()
    largest = torch.zeros(n, dtype=size.dtype, device=A.device).scatter_reduce(0, rows, size, "amax")
    return torch.where(largest > 0, torch.ldexp(torch.ones_like(largest), -torch.frexp(largest)[1]), 1)


class CuDSSResult(DirectSolver):
    """LU factors of the leading nB rows and columns, and the Schur complement S of the rest."""

    def __init__(self, lib, A: torch.Tensor, nB: int) -> None:
        super().__init__(A.shape[0], A.dtype, A.device)
        self.nB = nB
        self.S: Optional[torch.Tensor] = None
        self.n_pivot_replaced = 0
        self._handle: Optional[_Handle] = None
        self._lib = lib
        self._scales: Any = None
        if nB == 0:
            self.S = A if self.n else None
            return
        if nB == self.n:
            self._handle = _Handle(lib, A)
        else:
            A = self._equilibrate(A)
            schur = np.arange(self.n) >= nB
            self._handle = _Handle(lib, A, schur)
            self.S = self._handle.schur_complement()
        self.n_pivot_replaced = self._handle.perturbed
        if self.n_pivot_replaced:
            warnings.warn(f"cudss: replaced {self.n_pivot_replaced} zero or tiny pivot(s)",
                          RuntimeWarning, stacklevel=3)

    def _equilibrate(self, A):
        # cuDSS replaces pivots below an absolute threshold. Without matching it does not scale A,
        # so scale B. S does not depend on the scaling of the rows and columns of B.
        ptr, col, val = A.crow_indices(), A.col_indices(), A.values()
        n, nB = self.n, self.nB
        row = torch.repeat_interleave(torch.arange(n, device=A.device), ptr.diff())
        col = col.to(torch.int64)
        leading = (row < nB) & (col < nB)
        r = _powers(val * leading, row, n)
        c = _powers(val * r[row] * leading, col, n)
        self._scales = r[:nB], c[:nB]
        return torch.sparse_csr_tensor(ptr, A.col_indices(), val * r[row] * c[col], size=A.shape,
                                       check_invariants=False)

    @property
    def nnz(self) -> int:
        """Entries in the LU factors."""
        return 0 if self._handle is None else self._handle.lu_nnz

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
        B = B.clone()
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
        W = self._forward(rows) if rows.numel() else rows
        return (W, like), self._leave(W[:, self.nB:].clone(), like)

    def back_substitute(self, w, y) -> Any:
        """Return [inv(B) (b_B - F y); y] for the w from eliminate(b)."""
        self._check_partial()
        W, like = w
        Y, like_y = self._enter(y, self.n - self.nB)
        if like_y[1] != like[1] or like_y[3] != like[3]:
            raise ValueError("y must have the columns and the kind (real or complex) of b")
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

    def solve(self, b) -> Any:
        w, g = self.factors.eliminate(b)
        return self.factors.back_substitute(w, self._apply(g))

    __call__ = solve


def cudss(A, nB: Optional[int] = None, *, device=None, check_finite: bool = True) -> CuDSSResult:
    """Factor a sparse matrix exactly on an NVIDIA GPU with cuDSS.

    With nB < n, only the leading block B of [B F; E C] is factored, and the result holds
    S = C - E inv(B) F. The device defaults to that of A, and to "cuda" for SciPy matrices.
    """
    A, device = unwrap(A, device)
    device = torch_device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("cuDSS runs on NVIDIA GPUs only. On the CPU use superlu(A, droptol=0)")
    lib = _load()
    A = csr_tensor(A, device, check_finite)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(A.shape)}")
    return CuDSSResult(lib, A, check_nB(nB, A.shape[0]))
