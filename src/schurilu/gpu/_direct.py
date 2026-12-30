"""What the direct solvers share: devices, matrix input and right-hand sides."""
from __future__ import annotations

import warnings
from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from schurilu.utils._helpers import _NONFINITE, _check_finite, ensure_csr

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install schurilu[gpu] to use the GPU solvers") from exc

with warnings.catch_warnings():
    # PyTorch warns once per process that CSR tensors are in beta.
    warnings.simplefilter("ignore")
    torch.zeros(0, 0, device="cpu").to_sparse_csr()

_CHUNK = 2**20  # entries that are checked at once

DTYPES = {
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
    torch.complex64: np.dtype(np.complex64),
    torch.complex128: np.dtype(np.complex128),
}


def torch_device(device) -> torch.device:
    """The device with its index, after checking that it can be used."""
    d = torch.device(device)
    if d.type == "cpu":
        return d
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


def unwrap(A, device) -> Tuple[Any, Any]:
    """The matrix behind a GPU matrix object, and the device to factor it on."""
    # NumPy arrays have a device too, which says nothing about where to factor them.
    tensor = isinstance(A, torch.Tensor)
    own: Any = A.device if tensor or getattr(A, "tensors", False) else None
    if tensor and own.type == "cpu" and device is not None:
        own = None  # a CPU tensor can be factored anywhere, like a SciPy matrix
    if own is not None and device is not None and torch_device(device) != torch_device(own):
        raise ValueError(f"A is on {own}, not on {device}")
    if getattr(A, "_matrix", None) is not None:
        A = A._matrix
    return A, own if device is None else device


def _increasing(ptr, col) -> bool:
    """Whether the columns of each row increase. Takes one byte per entry."""
    ordered = col[1:] > col[:-1]
    first = ptr[1:-1].to(torch.int64)
    ordered[first[(first > 0) & (first < len(col))] - 1] = True
    return bool(ordered.all())


def _all_finite(values) -> bool:
    """torch.isfinite takes up to twice the memory of a tensor, so look at parts of it."""
    finite = torch.ones((), dtype=torch.bool, device=values.device)
    width = max(1, values.numel() // max(1, len(values)))
    for part in values.split(max(1, _CHUNK // width)):
        finite &= torch.isfinite(part).all()
    return bool(finite)


def _check_tensor(A):
    if A.requires_grad:
        raise ValueError("autograd is unsupported; pass a detached tensor")
    if A.ndim != 2 or (A.layout != torch.strided and A.dense_dim()):
        raise ValueError("expected a 2-D matrix")


def dense_tensor(A, device, check_finite) -> torch.Tensor:
    """A strided tensor in a type that the solvers take, on device. It can share the entries of A."""
    _check_tensor(A)
    wide = torch.complex128 if A.is_complex() else torch.float64
    A = A.to(device, A.dtype if A.dtype in DTYPES else wide).resolve_conj().resolve_neg()
    if check_finite and not _all_finite(A):
        raise ValueError(_NONFINITE)
    return A


def _csr_from_tensor(A, device, check_finite, copy=True) -> torch.Tensor:
    _check_tensor(A)
    wide = torch.complex128 if A.is_complex() else torch.float64
    dtype = A.dtype if A.dtype in DTYPES else wide
    if A.layout == torch.strided:
        A = dense_tensor(A, device, False).to_sparse_csr()
    if A.layout != torch.sparse_csr or not _increasing(A.crow_indices(), A.col_indices()):
        # Sort, and sum duplicates in double precision, as for SciPy matrices.
        A = A.to_sparse_coo()
        values = A._values().to(device, wide).resolve_conj().resolve_neg()
        A = torch.sparse_coo_tensor(A._indices().to(device), values, size=A.shape, device=device,
                                    check_invariants=False).coalesce().to_sparse_csr()
    # The solvers keep the entries, which can be views with a stride, and cuDSS reads the memory.
    layout = dict(copy=copy, memory_format=torch.contiguous_format)
    ptr, col = (v.to(device, **layout) for v in (A.crow_indices(), A.col_indices()))
    values = A.values().resolve_conj().resolve_neg().to(device, dtype, **layout)
    if check_finite and not _all_finite(values):
        raise ValueError(_NONFINITE)
    return torch.sparse_csr_tensor(ptr, col, values, size=A.shape, device=device,
                                   check_invariants=False)


def host_csr(A: torch.Tensor, check_finite=True) -> csr_matrix:
    """A tensor as a SciPy matrix."""
    A = _csr_from_tensor(A, torch.device("cpu"), check_finite)
    return csr_matrix((A.values().numpy(), A.col_indices().numpy(), A.crow_indices().numpy()),
                      shape=tuple(A.shape))


def csr_tensor(A, device, check_finite=True, copy=True) -> torch.Tensor:
    """A as a CSR tensor on device, with sorted columns and no duplicates.

    Without copy, the result can share the entries of a tensor.
    """
    if isinstance(A, torch.Tensor):
        return _csr_from_tensor(A, device, check_finite, copy)
    A = ensure_csr(A, finite=check_finite)
    if A.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    if A.dtype not in DTYPES.values():
        dtype = np.dtype(np.complex128 if A.dtype.kind == "c" else np.float64)
        with np.errstate(over="ignore"):
            A = A.astype(dtype)
        if check_finite:
            _check_finite(A.data, dtype)
    ptr, col, val = (torch.from_numpy(np.array(v)).to(device) for v in (A.indptr, A.indices, A.data))
    return torch.sparse_csr_tensor(ptr, col, val, size=A.shape, device=device,
                                   check_invariants=False)


class HostStream:
    """In place of a CUDA stream where the vectors are on the CPU."""

    cuda_stream = 0

    def synchronize(self) -> None:
        pass


_host_stream = HostStream()


def current_stream(device) -> Any:
    return torch.cuda.current_stream(device) if device.type == "cuda" else _host_stream


def record(stream, *tensors) -> None:
    """Keep the memory of tensors until the work now on stream is done."""
    for tensor in tensors:
        parts: Tuple[torch.Tensor, ...] = (tensor,)
        if tensor.layout == torch.sparse_csr:
            parts = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
        for part in parts:
            part.record_stream(stream)


class Columns(NamedTuple):
    """What DirectSolver._leave needs to undo _enter."""

    array: bool
    tail: tuple
    dtype: torch.dtype
    split: bool  # real and imaginary parts are separate rows
    scale: Any  # powers of two taken out of each row


def _row_scale(rows, dtype):
    """Exponents in two halves that bring the largest entry in each row to about 1.

    They are zero where this entry is a normal number in dtype, as in superlu.
    """
    if not rows.numel():
        return None
    parts = torch.view_as_real(rows.resolve_conj()).flatten(1) if rows.is_complex() else rows
    largest = parts.abs().amax(dim=1, keepdim=True)
    limits = torch.finfo(dtype)
    fits = (largest <= limits.max) & (largest >= limits.tiny)
    exponent = torch.where(fits, 0, torch.frexp(largest)[1])
    # One factor 2**exponent could overflow for subnormal entries.
    half = torch.div(exponent, 2, rounding_mode="floor")
    return half, exponent - half


def _scaled(rows, scale, sign):
    """Scale in double precision, where the powers of two are exact."""
    for exponent in scale:
        rows = rows * torch.ldexp(torch.ones_like(exponent, dtype=torch.float64), sign * exponent)
    return rows


class DirectSolver:
    """Exact factors on one device, for tensors of shape (n,) or (n, k).

    A factorization on the CPU also takes NumPy arrays.
    """

    tensors = True
    accepts_blocks = True

    def __init__(self, n: int, dtype: torch.dtype, device: torch.device) -> None:
        self.n = n
        self.shape = (n, n)
        self.dtype = DTYPES[dtype]
        self.device = device
        self._torch_dtype = dtype
        self._home = current_stream(device)

    def _tensors(self) -> Tuple[torch.Tensor, ...]:
        """The tensors on the device that a solve reads."""
        return ()

    def _visit(self) -> None:
        """Order a solve on another stream after the setup, and keep the factors until it is done."""
        stream = current_stream(self.device)
        if stream != self._home:
            stream.wait_stream(self._home)
            record(stream, *self._tensors())

    def _at_home(self, solve, B: torch.Tensor) -> Any:
        """Apply a user's solver on the stream of the setup.

        The memory that it holds is unknown. PyTorch can reuse that memory as soon as the solver
        is deleted, which is safe only for work on this stream.
        """
        stream = current_stream(self.device)
        if stream == self._home:
            return solve(B)
        self._home.wait_stream(stream)
        try:
            with torch.cuda.stream(self._home):
                X = solve(B)
        finally:
            stream.wait_stream(self._home)
            record(self._home, B)
        if isinstance(X, torch.Tensor):
            record(stream, X)
        return X

    def _solve(self, B: torch.Tensor) -> torch.Tensor:
        """Solve for the rows of B, a (k, n) tensor in the dtype of the factors."""
        raise NotImplementedError

    def _enter(self, b, n: Optional[int] = None,
               like: Optional[Columns] = None) -> Tuple[torch.Tensor, Columns]:
        """The columns of b as the rows of a tensor, and what _leave needs to undo it.

        A b in a wider type can be out of range for the factors, so its columns are scaled.
        With like, b must have the columns of an earlier one and is scaled as that was.
        """
        n = self.n if n is None else n
        array = not isinstance(b, torch.Tensor)
        if array:
            if self.device.type != "cpu":
                raise TypeError(f"b must be a tensor on {self.device}, got {type(b).__name__}")
            b = np.asarray(b)
            if b.dtype.kind not in "biufc":
                raise TypeError("b must be numeric")
            b = torch.from_numpy(np.array(b))
        elif b.device != self.device:
            raise ValueError(f"b must be on {self.device}, got a tensor on {b.device}")
        if b.requires_grad:
            raise ValueError("autograd is unsupported; pass a detached tensor")
        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"b must have shape ({n},) or ({n}, k), got {tuple(b.shape)}")
        if not (b.is_floating_point() or b.is_complex()):
            b = b.to(torch.float64)
        dtype = torch.promote_types(self._torch_dtype, b.dtype)
        split = b.is_complex() and not self._torch_dtype.is_complex
        rows = b.reshape(n, 1 if b.ndim == 1 else b.shape[1]).T
        if split:
            rows = torch.cat((rows.real, rows.imag))
        scale = None
        if like is not None:
            if tuple(b.shape[1:]) != like.tail or split != like.split:
                raise ValueError("y must have the columns and the kind (real or complex) of b")
            scale = like.scale
        elif torch.finfo(b.dtype).max > torch.finfo(self._torch_dtype).max:
            scale = _row_scale(rows, self._torch_dtype)
        if scale is not None:
            rows = _scaled(rows, scale, -1)
        # cuDSS reads the memory, which a lazy conjugate or negative view does not describe.
        rows = rows.to(self._torch_dtype).resolve_conj().resolve_neg().contiguous()
        return rows, Columns(array, tuple(b.shape[1:]), dtype, split, scale)

    def _leave(self, X: torch.Tensor, like: Columns) -> Any:
        if like.scale is not None:
            X = _scaled(X, like.scale, 1)
        if like.split:
            re, im = X.chunk(2)
            X = torch.complex(re, im)
        x = X.T.reshape(X.shape[1], *like.tail).to(like.dtype).contiguous()
        return x.numpy() if like.array else x

    def solve(self, b) -> Any:
        rows, like = self._enter(b)
        if not rows.numel():
            return self._leave(rows.clone(), like)
        self._visit()
        return self._leave(self._solve(rows), like)

    def __call__(self, b) -> Any:
        return self.solve(b)
