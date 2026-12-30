"""Arrays and local factors of one process, on the CPU or on the device of the matrix."""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

import numpy as np

from schurilu._operators import action, check_shape, checked, takes_blocks

from ._operator import _numeric


class Host:
    """NumPy vectors and SciPy matrices."""

    device: Any = None

    def zeros(self, shape, dtype):
        return np.zeros(tuple(shape), dtype)

    def concatenate(self, parts):
        return np.concatenate(parts)

    def matrix(self, a):
        """What a factorization or a product receives for the CSR matrix a."""
        return a

    def like(self, x):
        """The host array x in the memory of the vectors."""
        return x

    def host(self, x):
        return x

    def cast(self, x, dtype):
        return np.asarray(x, dtype)

    def promote(self, a, dtype):
        """The matrix a, ready for vectors of this dtype."""
        return a

    def dtype(self, x):
        return np.dtype(x.dtype)

    def copy(self, x):
        return x.copy()

    def finite(self, x):
        return bool(np.isfinite(x).all())

    def peak(self, x):
        """Largest real or imaginary part of each row."""
        return np.max(np.maximum(np.abs(x.real), np.abs(x.imag)), axis=1, initial=0.)

    def vector(self, b, n):
        return np.ascontiguousarray(_numeric(b, n, (1, 2)))

    def wrap(self, x, b):
        """Return x as a CPU tensor for a tensor b."""
        torch = sys.modules.get("torch")
        return torch.from_numpy(x) if torch is not None and isinstance(b, torch.Tensor) else x


class Device(Host):
    """PyTorch vectors on the device of the matrix. Only small arrays and ghosts visit the CPU."""

    def __init__(self, local: Any, device: Any):
        import torch

        self.torch = torch
        self.kind = type(local)
        self.device = torch.empty(0, device=device).device

    def _type(self, dtype):
        return self.torch.from_numpy(np.empty(0, dtype)).dtype

    def matrix(self, a):
        return self.kind(a, device=self.device)

    def like(self, x):
        return self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def host(self, x):
        return x.resolve_conj().cpu().numpy()

    def zeros(self, shape, dtype):
        return self.torch.zeros(tuple(shape), dtype=self._type(dtype), device=self.device)

    def concatenate(self, parts):
        return self.torch.cat(parts)

    def cast(self, x, dtype):
        return x.to(self._type(dtype))

    def promote(self, a, dtype):
        # A product with a sparse tensor needs equal dtypes.
        return a.to(self._type(dtype)) if isinstance(a, self.torch.Tensor) else a

    def dtype(self, x):
        if isinstance(x.dtype, self.torch.dtype):
            return self.torch.empty(0, dtype=x.dtype).numpy().dtype
        return np.dtype(x.dtype)

    def copy(self, x):
        return x.clone()

    def finite(self, x):
        return bool(self.torch.isfinite(x).all())

    def peak(self, x):
        if not x.shape[1]:
            return np.zeros(x.shape[0])
        parts = self.torch.view_as_real(x).abs().amax(2) if x.is_complex() else x.abs()
        return self.host(parts.amax(1))

    def vector(self, b, n):
        if not isinstance(b, self.torch.Tensor) or b.device != self.device:
            raise TypeError(f"expected a tensor on {self.device}, the device of the matrix")
        if b.requires_grad:
            raise ValueError("autograd is unsupported; pass a detached tensor")
        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"expected {n} local rows, got shape {tuple(b.shape)}")
        if not self.finite(b):
            raise ValueError("local rows must be finite")
        return b

    def wrap(self, x, b):
        return x


def arrays_of(A: Any) -> Host:
    """The array functions for the vectors of a distributed matrix."""
    device = getattr(A, "device", None)
    return Host() if device is None else Device(A.local, device)


class Local:
    """Factors of one process, applied to a vector or to all columns of a block."""

    def __init__(self, solver: Any, n: int, arrays: Host, matrix: Any):
        self.solver, self.n, self.arrays = solver, n, arrays
        self.dtype = arrays.dtype(solver if hasattr(solver, "dtype") else matrix)
        self.apply = action(solver)
        check_shape(solver, n)
        self.blocks = takes_blocks(solver) or type(solver).__module__.startswith("schurilu.")

    def _one(self, b, dtype):
        if self.arrays.device is None:
            return checked(self.solver, self.n, dtype)(b)
        x = self.apply(self.arrays.copy(b))
        if tuple(x.shape) != tuple(b.shape):
            raise ValueError(f"preconditioner output must have shape {tuple(b.shape)}, got {tuple(x.shape)}")
        if not self.arrays.finite(x):
            raise ValueError("preconditioner returned NaN or Inf")
        return self.arrays.cast(x, dtype)

    def __call__(self, B: Any, dtype: Any) -> Any:
        if B.ndim == 1 or (self.blocks and B.shape[1] > 1):
            return self._one(B, dtype)
        X = self.arrays.zeros(B.shape, dtype)
        for j in range(B.shape[1]):
            column = B[:, j]
            X[:, j] = self._one(np.ascontiguousarray(column) if self.arrays.device is None else column, dtype)
        return X


def factor(method: Callable, A: Any, options: dict, arrays: Host) -> Optional[Local]:
    """Factor a nonempty local matrix. Empty ones need no solver."""
    if not callable(method):
        raise TypeError("method must be a factorization such as schurilu.ilut")
    if "nB" in options:
        raise TypeError("nB is not an option of a distributed preconditioner")
    n = A.shape[0]
    return Local(method(A, **options), n, arrays, A) if n else None
