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

from ._csr import full_precision
from ._direct import (
    EMPTY, Columns, DirectSolver, _fill, _finite, _half, csr_tensor, current_stream, equilibrate,
    limited, powers, record, returns_new_memory, scaled, shifted, torch, torch_device, unwrap,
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


def _return_memory(*matrices, fixed=()) -> None:
    """Give the memory that PyTorch caches back to the card, for cuDSS, which allocates there.

    A cached segment stays if a tensor lives in it, so the CSR tensors go to the host meanwhile.
    They must not share their memory with a tensor of the user. The tensors in fixed stay.
    """
    stores = {}
    fixed = {part.untyped_storage()._cdata for part in fixed}
    for A in matrices:
        for part in (A.crow_indices(), A.col_indices(), A.values()):
            store = part.untyped_storage()
            if store.resizable() and store._cdata not in fixed:
                stores[store._cdata] = store
    copies = [(store, store.clone() if store.device.type == "cpu" else store.cpu())
              for store in stores.values()]
    for store, _ in copies:
        store.resize_(0)
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    for store, copy in copies:
        store.resize_(copy.nbytes())
        store.copy_(copy)


def _factor(lib, A, schur=None, wide=False, others=(), kept=None) -> _Handle:
    """Build a handle. If the card is full, return PyTorch's cached memory and try once more.

    others holds further matrices of the caller on the card. kept is an earlier handle, whose arrays
    must not move: cuDSS has their addresses.
    """
    try:
        return _Handle(lib, A, schur, wide)
    except torch.cuda.OutOfMemoryError:
        pass
    _return_memory(A, *others, fixed=() if kept is None else kept._arrays)
    return _Handle(lib, A, schur, wide)


def _destroy(device, stream, created):
    with _scope(device):
        stream.synchronize()
        while created:
            destroy, *args = created.pop()
            try:
                destroy(*args)
            except Exception:  # after an error cuDSS can refuse this, but the rest must go
                pass


def _match_rows(A, nB):
    """Exponents of scales and an order of the rows of the leading block B, for a large diagonal.

    This is MC64's matching as in SuperLU_DIST: the product of the diagonal is the largest possible.
    The scaled entries are about 1 on the diagonal and at most about 1 elsewhere. Return None if
    every order leaves a zero on the diagonal, or without the compiled kernels.
    """
    if _backend._core is None:
        return None
    end = int(A.crow_indices()[nB])
    ptr, col, val = (v.cpu().numpy() for v in (
        A.crow_indices()[:nB + 1], A.col_indices()[:end], A.values()[:end]))
    size = np.abs(val.astype(np.result_type(val.dtype, np.float64)))
    B = csr_matrix((size, col, ptr), shape=(nB, A.shape[0]))[:, :nB]
    rows, u, v = _backend._core.match_rows(B.indptr, B.indices, B.data, nB)
    if len(rows) == 0:
        return None
    rest = A.shape[0] - nB
    order = np.concatenate((rows, np.arange(nB, A.shape[0])))
    r, c = (torch.from_numpy(np.append(np.rint(e / np.log(2)), np.zeros(rest)).astype(np.int32))
            for e in (u[rows], v))
    return tuple(x.to(A.device) for x in (r, c, torch.from_numpy(order)))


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
    stream: Any  # where rows was computed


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
            self._home.synchronize()  # the user can read S on another stream
            return
        if nB == self.n:
            self._handle = _factor(lib, A)
            self.n_pivot_replaced = self._handle.perturbed
            error = self._trial(A) if check_stability else 0.
        else:
            error = self._factor_block(A, check_stability)
        if self.n_pivot_replaced:
            warnings.warn(f"cudss: replaced {self.n_pivot_replaced} zero or tiny pivot(s)",
                          RuntimeWarning, stacklevel=3)
        if check_stability and not error <= torch.finfo(self._torch_dtype).eps ** 0.5:
            warnings.warn(f"cudss: the factors are inaccurate, a trial solve has relative "
                          f"backward error {error:.1e}", RuntimeWarning, stacklevel=3)

    def _trial(self, A) -> float:
        with full_precision(self.device):
            return self._trial_error(A)

    def _trial_error(self, A) -> float:
        """Componentwise backward error of one solve, and of S if there is one.

        For random b and y, x = [inv(B) (b_B - F y); y] satisfies A x = [b_B; S y + b_C - g].
        """
        n, nB = self.n, self.nB
        rng = np.random.default_rng(0)
        size = A.values().abs()
        magnitudes = torch.sparse_csr_tensor(A.crow_indices(), A.col_indices(), size, size=A.shape,
                                             device=self.device, check_invariants=False)
        # b follows the sizes of the rows, and y those of the columns of [F; C] in these rows. An
        # equation or unknown in small units would hide the errors in all others.
        row, col = self._exponents(A, size)
        # Keep b and x near the middle of the range.
        shift = torch.round((row.max().clamp(min=0) + row.min().clamp(max=0)) / 2)
        b, y = (torch.from_numpy(rng.uniform(0.5, 1.5, m)).to(self.device, self._torch_dtype)
                * powers(limited(e.to(torch.int32), size.dtype), size.dtype)
                for m, e in ((n, row - shift), (n - nB, -shift - col[nB:])))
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

    def _exponents(self, A, size):
        """Those of the largest entry in each row, and in each column of A scaled by its rows."""
        rows, cols = self._positions(A)
        exponent = torch.where(size > 0, torch.frexp(size)[1], -torch.inf)
        lowest = torch.full((self.n,), -torch.inf, device=self.device)
        row = lowest.scatter_reduce(0, rows, exponent, "amax")
        col = lowest.scatter_reduce(0, cols, exponent - row[rows], "amax")
        return tuple(torch.where(e > -torch.inf, e, 0) for e in (row, col))

    def _positions(self, A):
        """The row and the column of each entry."""
        rows = torch.arange(self.n, device=A.device)
        return torch.repeat_interleave(rows, A.crow_indices().diff()), A.col_indices().to(torch.int64)

    def _factor_block(self, A, check):
        """Factor B with scaled rows and columns, and once more with other pivots if that fails.

        In Schur mode cuDSS pivots only within diagonal blocks, and replaces pivots below an absolute
        threshold. S depends neither on the order of the rows of B nor on the scales.
        """
        rows, cols = self._positions(A)
        inside = (rows < self.nB) & (cols < self.nB)
        r, c = equilibrate(rows, cols, A.values() * inside, A.shape)
        del rows, cols, inside  # cuDSS needs the memory
        error = self._factor_scaled(A, r, c, None, check)
        limit = torch.finfo(self._torch_dtype).eps ** 0.5
        if not self.n_pivot_replaced and error <= limit:
            return error
        try:
            matching = _match_rows(A, self.nB)
        except (RuntimeError, MemoryError):  # no memory
            return error
        if matching is None:
            return error
        r, c, order = matching
        assert self._handle is not None
        handle = self._handle
        first = handle, self.S, self._scales, self._order, self.n_pivot_replaced
        try:
            if not check:
                error = self._trial(A)
            other = self._factor_scaled(A, r, c, order, True)
            # Much more accurate factors first, then those with fewer replaced pivots.
            better = other <= max(limit, 10 * error) and (
                error > max(limit, 10 * other)
                or (self.n_pivot_replaced, other) < (first[-1], error))
        except RuntimeError:
            if handle._failed:
                raise
            better = False
        if better:
            handle.release()
            return other
        if self._handle is not handle:
            self._handle.release()
        self._handle, self.S, self._scales, self._order, self.n_pivot_replaced = first
        return error

    def _factor_scaled(self, A, r, c, order, check) -> float:
        """Factor 2**(r_i + c_j) b_ij, with the rows in the given order. Return the trial error."""
        B = A if order is None else _permute_rows(A, order)
        scales, B = self._scale(B, r, c)
        schur = np.arange(self.n) >= self.nB
        handle = _factor(self._lib, B, schur, others=(A,), kept=self._handle)
        if handle.schur_shape()[1] > _INT32_MAX and handle._index == torch.int32:
            handle.release()
            handle = _factor(self._lib, B, schur, wide=True, others=(A,), kept=self._handle)
        self._handle, self._scales, self._order = handle, scales, order
        self.n_pivot_replaced = handle.perturbed
        self.S = handle.schur_complement()
        return self._trial(A) if check else 0.

    def _scale(self, A, r, c):
        """The scales of the rows and columns of B from their exponents, and the scaled matrix."""
        nB, val = self.nB, A.values()
        rows, cols = self._positions(A)
        kind = val.abs().dtype
        # Move a common factor between r and c if the scaled F or E would get much larger entries.
        size = torch.where(val != 0, torch.frexp(val.abs())[1], -torch.inf)
        f, e = (float(torch.where(block, size + x, 0).clamp(min=0).max()) if len(val) else 0.
                for block, x in (((rows < nB) & (cols >= nB), r[rows]),
                                 ((rows >= nB) & (cols < nB), c[cols])))
        shift = round((f - e) / 2)
        r, c = (limited(x + d, kind) for x, d in ((r, -shift), (c, shift)))
        r[nB:] = c[nB:] = 0
        change = r[rows] + c[cols]
        scales = powers(r[:nB], kind), powers(c[:nB], kind)
        return scales, torch.sparse_csr_tensor(
            A.crow_indices(), A.col_indices(), shifted(val, change, kind), size=A.shape,
            device=self.device, check_invariants=False)

    @property
    def nnz(self) -> int:
        """Entries in the LU factors and S."""
        factors = 0 if self._handle is None else self._handle.lu_nnz
        return factors + (0 if self.S is None else self.S.values().numel())

    def _tensors(self):
        return tuple(v for v in (*(self._scales or ()), self._order) if v is not None)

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
        if like.scale is not None and not _finite(W):
            # The substitution can leave the range of the factors although b and g do not.
            bad = ~torch.isfinite(W).all(dim=1, keepdim=True)
            lower, other = self._enter(b, room=True)
            like = like._replace(scale=torch.where(bad, other.scale, like.scale))
            W = self._forward(torch.where(bad, lower, rows))
        w = Eliminated(self, W, like, current_stream(self.device))
        return w, self._leave(W[:, self.nB:].clone(), like)

    def back_substitute(self, w, y) -> Any:
        """Return [inv(B) (b_B - F y); y] for the w from eliminate(b)."""
        self._check_partial()
        if not isinstance(w, Eliminated) or w.owner is not self:
            raise ValueError("w must come from eliminate of the same factorization")
        W, like = w.rows, w.like
        stream = current_stream(self.device)
        if stream != w.stream:
            stream.wait_stream(w.stream)
            record(stream, W, *(() if like.scale is None else (like.scale,)))
        Y, joint = self._enter(y, self.n - self.nB, like)
        if joint.scale is not None:
            # W and Y need one scale, and the larger one hides nothing that would count.
            old = torch.zeros_like(joint.scale) if like.scale is None else like.scale
            change = torch.where(old == EMPTY, 0, joint.scale - old)
            W = scaled(W, change, -1).to(self._torch_dtype)
        like = like._replace(scale=joint.scale)
        self._visit()
        if not W.numel():
            return self._leave(W, like)
        with full_precision(self.device):
            x = self._leave(self._back(W, Y), like)
            if like.scale is not None and not _finite(x):
                room = torch.full_like(like.scale, _half(self._torch_dtype))
                W, Y = (scaled(v, room, -1).to(self._torch_dtype) for v in (W, Y))
                scale = torch.where(like.scale == EMPTY, 0, like.scale) + room
                x = _fill(x, self._leave(self._back(W, Y), like._replace(scale=scale)))
        if like.scale is not None:
            x[self.nB:] = y  # the scale can round it
        return x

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
        self._own = returns_new_memory(self._apply)
        self._home = current_stream(self.device)

    @property
    def nnz(self) -> int:
        """Entries in the factors of the leading block and of S."""
        from schurilu.preconditioners._storage import factor_nnz

        S: Any = self.factors.S
        return self.factors.nnz - S.values().numel() + factor_nnz(self.schur_solver)

    def solve(self, b) -> Any:
        w, g = self.factors.eliminate(b)
        y = self._apply(g) if self._own else self.factors._at_home(self._interface, g, self._home)
        return self.factors.back_substitute(w, y)

    def _interface(self, g):
        y = self._apply(g)
        return y.detach().clone() if isinstance(y, torch.Tensor) else y

    __call__ = solve


def cudss(A, nB: Optional[int] = None, *, device=None, check_finite: bool = True,
          check_stability: bool = True) -> CuDSSResult:
    """Factor a sparse matrix exactly on an NVIDIA GPU with cuDSS.

    With nB < n, only the leading block B of [B F; E C] is factored, and the result holds
    S = C - E inv(B) F. If cuDSS replaces pivots of B or the factors are inaccurate, the
    rows of B are reordered and scaled for a large diagonal, and B is factored again. The device
    defaults to that of a tensor or a GPU matrix, and to "cuda" otherwise. With check_stability, a
    trial solve checks the accuracy and warns.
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
