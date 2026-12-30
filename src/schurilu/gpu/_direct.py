"""What the direct solvers share: devices, matrix input and right-hand sides."""
from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np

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
    torch.zeros(0, 0).to_sparse_csr()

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


def csr_tensor(A, device, check_finite=True) -> torch.Tensor:
    """A as a CSR tensor on device, with sorted columns and no duplicates."""
    if isinstance(A, torch.Tensor):
        if A.requires_grad:
            raise ValueError("autograd is unsupported; pass a detached tensor")
        if A.ndim != 2:
            raise ValueError("expected a 2-D matrix")
        if A.layout == torch.strided:
            A = A.resolve_conj().resolve_neg()
        if A.layout != torch.sparse_coo:
            A = A.to_sparse_coo()
        A = A.to(device).coalesce()
        if A.dtype not in DTYPES:
            A = A.to(torch.float64)
        if check_finite and not bool(torch.isfinite(A.values()).all()):
            raise ValueError(_NONFINITE)
        return A.to_sparse_csr()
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
    return torch.sparse_csr_tensor(ptr, col, val, size=A.shape, check_invariants=False)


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

    def _solve(self, B: torch.Tensor) -> torch.Tensor:
        """Solve for the rows of B, a (k, n) tensor in the dtype of the factors."""
        raise NotImplementedError

    def _enter(self, b, n: Optional[int] = None) -> Tuple[torch.Tensor, Any]:
        """The columns of b as the rows of a tensor, and what _leave needs to undo it."""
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
        # cuDSS reads the memory, which a lazy conjugate or negative view does not describe.
        rows = rows.to(self._torch_dtype).resolve_conj().resolve_neg().contiguous()
        return rows, (array, tuple(b.shape[1:]), dtype, split)

    def _leave(self, X: torch.Tensor, like) -> Any:
        array, tail, dtype, split = like
        if split:
            re, im = X.chunk(2)
            X = torch.complex(re, im)
        x = X.T.reshape(X.shape[1], *tail).to(dtype).contiguous()
        return x.numpy() if array else x

    def solve(self, b) -> Any:
        rows, like = self._enter(b)
        if not rows.numel():
            return self._leave(rows.clone(), like)
        return self._leave(self._solve(rows), like)

    def __call__(self, b) -> Any:
        return self.solve(b)
