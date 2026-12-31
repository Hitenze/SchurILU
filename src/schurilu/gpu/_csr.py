"""Devices, CSR matrices and right-hand sides on a torch device."""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from schurilu.utils._helpers import _check_finite, ensure_csr

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install PyTorch with CUDA support to use a GPU") from exc

with warnings.catch_warnings():
    # PyTorch warns once per process that CSR tensors are in beta.
    warnings.simplefilter("ignore")
    torch.zeros(0, 0, device="cpu").to_sparse_csr()

DTYPES = {
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
    torch.complex64: np.dtype(np.complex64),
    torch.complex128: np.dtype(np.complex128),
}
TORCH_DTYPES = {value: key for key, value in DTYPES.items()}


def torch_device(device) -> torch.device:
    """The device with its index, after a check that it can be used."""
    d = torch.device(device)
    if d.type == "cpu":
        return torch.device("cpu")
    if d.type != "cuda":
        raise ValueError(f"device must be 'cpu' or 'cuda', got {str(d)!r}")
    if torch.version.cuda is None:
        raise RuntimeError(f"device='cuda' needs a CUDA build of PyTorch, but torch "
                           f"{torch.__version__} has no CUDA support")
    if not torch.cuda.is_available():
        raise RuntimeError("device='cuda': PyTorch finds no usable NVIDIA GPU")
    index = torch.cuda.current_device() if d.index is None else d.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"device {str(d)!r} does not exist, {torch.cuda.device_count()} GPU(s) found")
    return torch.device("cuda", index)


def is_gpu_matrix(A) -> bool:
    """Whether A is a matrix on a torch device, with its host copy in `_matrix`."""
    return getattr(A, "tensors", False) is True and getattr(A, "_matrix", None) is not None


def tensor(x, device, dtype=None) -> torch.Tensor:
    """Copy an array to the device. The arrays of a matrix can be read-only, so don't share them."""
    return torch.from_numpy(np.array(x)).to(device, dtype)


def distinct(A) -> csr_matrix:
    """The matrix in CSR format with sorted, distinct entries. The input stays as it is.

    Sums of duplicates stay in double precision, since a solve in it would not round them.
    """
    A = A.tocsr()
    A = csr_matrix((A.data, A.indices, A.indptr), shape=A.shape)    # without cached flags
    if A.has_canonical_format:
        return A
    B = A.astype(np.result_type(A.dtype, np.float64), copy=True)
    B.sum_duplicates()
    return B.astype(A.dtype) if B.nnz == A.nnz else B


def rows_of(ptr: torch.Tensor, nnz: int) -> torch.Tensor:
    """The row of each entry."""
    rows = torch.arange(len(ptr) - 1, device=ptr.device)
    return torch.repeat_interleave(rows, ptr.diff(), output_size=nnz)


def pointers(rows: torch.Tensor, n: int) -> torch.Tensor:
    """CSR row pointers for the rows of the entries, in any order."""
    ptr = torch.zeros(n + 1, dtype=torch.int64, device=rows.device)
    ptr[1:] = torch.bincount(rows, minlength=n).cumsum(0)
    return ptr


def settle(device: torch.device) -> None:
    """Wait for tensors that are kept, since later calls can run on other streams."""
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def full_precision(device: torch.device):
    """A context without autocast, which would run products of float32 matrices in half precision."""
    return torch.autocast(device.type, enabled=False)


def ldexp(x: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """Scale by powers of two on the device holding the operands."""
    # On CUDA, torch.ldexp can launch on the current device even if both tensors are on another.
    with torch.cuda.device_of(x):
        return torch.ldexp(x, exponent)


class Csr:
    """Rows, columns and values on a device. A wider dtype is made on first use and kept."""

    def __init__(self, ptr, col, val, shape) -> None:
        index = torch.int32 if max(*shape, val.numel()) < 2**31 else torch.int64
        self.ptr, self.col = ptr.to(index), col.to(index)
        self.val = val
        self.shape = tuple(shape)
        self._handles: dict[torch.dtype, torch.Tensor] = {}

    @classmethod
    def from_scipy(cls, A, device) -> "Csr":
        A = distinct(A)
        return cls(tensor(A.indptr, device), tensor(A.indices, device), tensor(A.data, device), A.shape)

    @classmethod
    def from_entries(cls, rows, cols, val, shape) -> "Csr":
        """The matrix with distinct entries in any order."""
        order = torch.argsort(rows * max(1, shape[1]) + cols)
        return cls(pointers(rows, shape[0]), cols[order], val[order], shape)

    @property
    def nnz(self) -> int:
        return self.val.numel()

    def handle(self, dtype) -> torch.Tensor:
        """The matrix as a torch CSR tensor that shares the index arrays."""
        if dtype not in self._handles:
            val = self.val.to(dtype)
            if val is not self.val:
                settle(val.device)
            # Without device=, torch.set_default_device would choose where the matrix goes.
            self._handles[dtype] = torch.sparse_csr_tensor(
                self.ptr, self.col, val, size=self.shape, device=val.device, check_invariants=False)
        return self._handles[dtype]

    def __matmul__(self, x: torch.Tensor) -> torch.Tensor:
        """The product with (n,) or (n, k) in the dtype of x, which must hold that of the matrix."""
        if not self.nnz or not x.numel():
            return x.new_zeros((self.shape[0], *x.shape[1:]))
        return self.handle(x.dtype) @ x

    def adjoint(self) -> "Csr":
        rows, cols = rows_of(self.ptr, self.nnz), self.col.to(torch.int64)
        order = torch.argsort(cols, stable=True)
        return Csr(pointers(cols, self.shape[1]), rows[order], self.val[order].conj().resolve_conj(),
                   self.shape[::-1])

    def to_scipy(self) -> csr_matrix:
        ptr, col, val = (v.cpu().numpy() for v in (self.ptr, self.col, self.val))
        return csr_matrix((val, col, ptr), shape=self.shape)


def apply(kernel: Callable[[torch.Tensor], torch.Tensor], b, n: int, dtype: torch.dtype,
          device: torch.device, name: str = "b") -> torch.Tensor:
    """Check b and apply a linear kernel to it in the common dtype of b and the matrix.

    A real kernel gets the real and imaginary parts of a complex b as separate columns.
    """
    if not isinstance(b, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor on {device}, got {type(b).__name__}")
    if b.device != device:
        raise ValueError(f"{name} must be on {device}, got a tensor on {b.device}")
    if b.layout != torch.strided:
        raise TypeError(f"{name} must be a dense tensor")
    if b.requires_grad:
        raise ValueError("autograd is unsupported; pass a detached tensor")
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError(f"{name} must have shape ({n},) or ({n}, k), got {tuple(b.shape)}")
    kind = b.dtype
    if not b.is_floating_point() and not b.is_complex():    # as NumPy promotes integers
        kind = torch.float32 if b.element_size() < 4 else torch.float64
    kind = torch.promote_types(dtype, kind)
    if kind not in DTYPES:
        raise TypeError(f"unsupported dtype {b.dtype}")
    x = b.to(kind).resolve_conj().resolve_neg()
    with full_precision(device):
        if not kind.is_complex or dtype.is_complex:
            return kernel(x)
        y = kernel(torch.view_as_real(x).reshape(n, 2 * (1 if x.ndim == 1 else x.shape[1])))
    return torch.view_as_complex(y.reshape(y.shape[0], *b.shape[1:], 2).contiguous())


class GpuMatrix:
    """A sparse matrix on a GPU, made by sip.SpMV(A, device="cuda").

    Products take and return tensors of shape (n,) or (n, k) on the device. The host keeps
    a CSR copy for orderings and for factorizations that run on the CPU.
    """

    tensors = True
    accepts_blocks = True

    def __init__(self, A, *, device="cuda", check_finite: bool = True) -> None:
        self.device = torch_device(device)
        if is_gpu_matrix(A):
            A = A._matrix
        elif isinstance(A, torch.Tensor):
            A = _host(A)
        A = ensure_csr(A, finite=check_finite)
        if A.ndim != 2:
            raise ValueError("expected a 2-D matrix")
        if A.dtype not in TORCH_DTYPES:
            dtype = np.dtype(np.complex128 if A.dtype.kind == "c" else np.float64)
            with np.errstate(over="ignore"):
                A = A.astype(dtype)
            if check_finite:
                _check_finite(A.data, dtype)
        self._matrix = csr_matrix(A, copy=True)
        self.shape = self._matrix.shape
        self.dtype = self._matrix.dtype
        self._checked = bool(check_finite)
        self._csr = Csr.from_scipy(self._matrix, self.device)
        settle(self.device)

    @property
    def nnz(self) -> int:
        return self._csr.nnz

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        return apply(self._csr.__matmul__, x, self.shape[1], TORCH_DTYPES[self.dtype], self.device)

    __call__ = __matmul__ = matmat = matvec

    def __repr__(self) -> str:
        return f"GpuMatrix(shape={self.shape}, nnz={self.nnz}, dtype={self.dtype}, device={self.device})"


def _host(A: torch.Tensor):
    if A.requires_grad:
        raise ValueError("autograd is unsupported; pass a detached tensor")
    if A.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    if A.layout == torch.strided:
        return A.resolve_conj().resolve_neg().cpu().numpy()
    A = A.to_sparse_coo()
    if A.dense_dim():
        raise ValueError("expected a 2-D sparse matrix without dense dimensions")
    values = A._values().resolve_conj().resolve_neg().cpu().numpy()
    # SciPy adds duplicates later, in double precision.
    return coo_matrix((values, A._indices().cpu().numpy()), shape=tuple(A.shape))


def as_gpu_matrix(A, check_finite=True) -> GpuMatrix:
    """A, or a GpuMatrix with the host matrix and the device of another matrix object."""
    if not isinstance(A, GpuMatrix):
        return GpuMatrix(A, device=A.device, check_finite=check_finite)
    if check_finite and not A._checked:
        _check_finite(A._matrix.data)
        A._checked = True
    return A


class GpuFactor:
    """A preconditioner whose solve runs on tensors of one device."""

    tensors = True
    accepts_blocks = True

    def __init__(self, n: int, dtype: torch.dtype, device: torch.device) -> None:
        self.n = n
        self.shape = (n, n)
        self.dtype = DTYPES[dtype]
        self.device = device

    def _solve(self, x: torch.Tensor) -> torch.Tensor:
        """Solve for (n,) or (n, k) in a dtype that holds the one of the factors."""
        raise NotImplementedError

    def solve(self, b: Any) -> torch.Tensor:
        return apply(self._solve, b, self.n, TORCH_DTYPES[self.dtype], self.device)

    __call__ = solve
