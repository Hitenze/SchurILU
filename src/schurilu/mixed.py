"""Preconditioners that work in a lower precision than the solver."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, overload

import numpy as np
import numpy.typing as npt

from ._operators import has_own_solve, on_columns

if TYPE_CHECKING:
    import torch


class Mixed:
    """The preconditioner that mixed(M) returns."""

    accepts_blocks = True
    device = None
    tensors = False

    def __init__(self, M: Any) -> None:
        from .krylov._vectors import layout_of

        if layout_of(M) is not None:    # all processes come here, so all of them raise
            raise TypeError("mixed takes no distributed preconditioner. Let the local solvers be mixed: "
                            "dist.block_jacobi(A, lambda B: si.mixed(si.ilu0(B.astype(np.float32))))")
        dtype = getattr(M, "dtype", None)
        if dtype is None or np.dtype(dtype).kind not in "fc":
            raise TypeError("mixed needs a preconditioner with a floating point dtype")
        shape = getattr(M, "shape", None)
        if shape is None:
            shape = (M.n, M.n)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"M must be square, got shape {tuple(shape)}")
        self.M = M
        self.dtype = np.dtype(dtype)
        self.n = int(shape[0])
        self.shape: Tuple[int, int] = (self.n, self.n)
        for flag in ("is_symmetric", "is_hermitian"):
            if hasattr(M, flag):
                setattr(self, flag, getattr(M, flag))

    if TYPE_CHECKING:
        # Not at run time: `overload` registers what it decorates, and with these two registered
        # the thread pool of schurilu.parallel was left over at exit, which nanobind reports.
        @overload
        def solve(self, b: npt.NDArray[Any] | Sequence[Any]) -> npt.NDArray[Any]: ...

        @overload
        def solve(self, b: torch.Tensor) -> torch.Tensor: ...

    def solve(self, b):
        """Apply M to b of shape (n,) or (n, k). The result has the dtype and the device of b.

        It is complex for a real b if M is complex. For integers it has the dtype that NumPy gives
        a product of b and M.
        """
        if not _is_tensor(b):
            return self._solve_array(np.asarray(b))
        import torch

        if b.requires_grad:
            raise ValueError("autograd is unsupported; pass a detached tensor")
        if b.layout != torch.strided:
            raise TypeError("b must be a dense tensor")
        b = b.resolve_conj().resolve_neg()
        device: Optional[torch.device] = None
        if getattr(self.M, "tensors", False):
            device = torch.device(self.M.device)
        if b.device == device:
            return self._solve_tensor(b)
        if b.device.type == "cpu":
            half = {torch.bfloat16: torch.float32, torch.complex32: torch.complex64}.get(b.dtype)
            x = torch.from_numpy(self._solve_array((b if half is None else b.to(half)).numpy()))
            return x if half is None or x.is_complex() != b.is_complex() else x.to(b.dtype)
        raise ValueError(f"b must be on the CPU{'' if device is None else f' or on {device}'}, "
                         f"got a tensor on {b.device}")

    __call__ = solve

    def _check(self, b) -> None:
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape ({self.n},) or ({self.n}, k), got {tuple(b.shape)}")

    def _solve_array(self, b):
        self._check(b)
        if b.dtype.kind not in "biufc":
            raise TypeError("b must be numeric")
        dtype = b.dtype.newbyteorder("=")
        if dtype.kind not in "fc":
            dtype = np.result_type(dtype, self.dtype.type(0).real)
        b = b.astype(dtype, copy=False)
        if dtype.kind == "c" and self.dtype.kind != "c":
            parts = np.ascontiguousarray(b).view(b.real.dtype).reshape(self.n, 2 * b[:1].size)
            return self._solve_array(parts).view(dtype).reshape(b.shape)
        if self.dtype.kind == "c":
            dtype = np.result_type(dtype, np.complex64)
        if not b.size:
            return np.zeros(b.shape, dtype)
        peak = _peaks(b)
        fits = np.isfinite(peak) & (peak > 0)
        exponent = np.where(fits, np.frexp(peak)[1], 0)
        with np.errstate(over="ignore", invalid="ignore"):    # a result out of range is solved again
            x = self._apply_array(_times_power2(b, -exponent, self.dtype)).reshape(b.shape)
        size, half = _peaks(x), self._half
        high, low = fits & ~np.isfinite(size), fits & (size < 2. ** -half)
        if np.any(high | low):    # the result is out of range or loses digits, unlike that of b itself
            exponent = exponent + half * high - half * low
            x = self._apply_array(_times_power2(b, -exponent, self.dtype)).reshape(b.shape)
        return _times_power2(x, exponent, dtype)

    @property
    def _half(self) -> int:
        """The power of 2 halfway to the largest number of M.dtype."""
        return int(np.finfo(self.dtype).maxexp) // 2

    def _apply_array(self, x):
        M = self.M
        if getattr(M, "tensors", False):
            import torch

            return self._apply_tensor(torch.from_numpy(x).to(M.device)).cpu().numpy()
        if hasattr(M, "_native") and has_own_solve(M):    # a solve of the user can be for one column
            return M.solve(x)
        return on_columns(M, self.n, self.dtype, finite=False)(x.reshape(self.n, -1))

    def _solve_tensor(self, b):
        """The same with tensors on the device of M."""
        import torch

        from schurilu.gpu._csr import TORCH_DTYPES, common_dtype, exponents, power2

        self._check(b)
        lower = TORCH_DTYPES[self.dtype]
        wide = common_dtype(b, torch.float32, b.device)    # the scaling takes no half precision
        dtype = b.dtype
        if not (b.is_floating_point() or b.is_complex()):
            dtype = common_dtype(b, lower.to_real(), b.device)
        if wide.is_complex and not lower.is_complex:
            parts = torch.view_as_real(b.to(wide)).reshape(self.n, 2 * b[:1].numel())
            x = self._solve_tensor(parts)
            return torch.view_as_complex(x.reshape(*b.shape, 2).contiguous()).to(dtype)
        if lower.is_complex:
            wide = torch.promote_types(wide, torch.complex64)
            dtype = dtype if dtype.is_complex else wide
        if not b.numel():
            return b.new_zeros(b.shape, dtype=dtype)
        b = b.to(wide)

        def peaks(x):
            return (torch.view_as_real(x).abs().amax(-1) if x.is_complex() else x.abs()).amax(0)

        peak = peaks(b)
        fits = torch.isfinite(peak) & (peak > 0)
        exponent = torch.where(fits, exponents(torch.where(fits, peak, 1)), 0)

        def times_power2(x, exponent):
            half = exponent >> 1    # 2**exponent can be out of range where the result is not
            return x * power2(half, peak.dtype) * power2(exponent - half, peak.dtype)

        x = self._apply_tensor(times_power2(b, -exponent).to(lower))
        size, half = peaks(x), self._half
        high, low = fits & ~torch.isfinite(size), fits & (size < 2. ** -half)
        if (high | low).any():
            exponent = exponent + half * high.to(exponent.dtype) - half * low.to(exponent.dtype)
            x = self._apply_tensor(times_power2(b, -exponent).to(lower))
        return times_power2(x.to(torch.promote_types(x.dtype, wide)), exponent).to(dtype)

    def _apply_tensor(self, x):
        M = self.M
        if x.ndim == 1 or getattr(M, "accepts_blocks", False):
            return M.solve(x)
        y = x.clone()
        for j in range(x.shape[1]):
            y[:, j] = M.solve(x[:, j].contiguous())
        return y

    def __repr__(self) -> str:
        return f"mixed({self.M!r})"


def is_mixed(M) -> bool:
    """Whether M comes from mixed and has the solve of this module, so M.M can stand for it."""
    return isinstance(M, Mixed) and type(M).solve is Mixed.solve and "solve" not in vars(M)


def _is_tensor(b) -> bool:
    torch = sys.modules.get("torch")    # a tensor exists only if its module is loaded
    return torch is not None and isinstance(b, torch.Tensor)


def _peaks(x) -> npt.NDArray[Any]:
    """The largest number in each column, NaN or Inf if the column has one."""
    parts = (x.real, x.imag) if x.dtype.kind == "c" else (x,)
    with np.errstate(invalid="ignore"):
        return np.max([np.maximum(v.max(axis=0), -v.min(axis=0)) for v in parts], axis=0)


def _exponents(x) -> npt.NDArray[Any]:
    """The exponent of the largest number in each column, or 0 for columns of zeros, NaN or Inf."""
    peak = _peaks(x)
    return np.where(np.isfinite(peak), np.frexp(peak)[1], 0)


def _times_power2(x, exponent, dtype) -> npt.NDArray[Any]:
    """x * 2**exponent for each column, rounded once to dtype."""
    wide = np.result_type(x.dtype, dtype)
    one = wide.type(1).real
    limit = np.finfo(wide).maxexp - 2
    power = np.clip(exponent, -limit, limit)
    out = np.empty(x.shape, dtype)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.any(power != exponent):    # 2**exponent is out of range, the result need not be
            x = np.multiply(x, np.ldexp(one, exponent - power), dtype=wide)
        return np.multiply(x, np.ldexp(one, power), dtype=wide, casting="same_kind", out=out)


def mixed(M: Any) -> Mixed:
    """Let a preconditioner in single precision work in a solver in double precision.

    >>> M = si.mixed(si.ilu0(A.astype(np.float32)))
    >>> x, info = si.fgmres(A, b, M=M)

    Without mixed, a solve takes the wider dtype of b and M: float64 here, also for the factors.
    With it, solve(b) scales each column of b by a power of 2 to a largest entry in [0.5, 1),
    rounds it to M.dtype, solves in M.dtype alone, and returns the result with the scaling undone
    in the dtype of b. So neither the size of b nor that of a residual costs accuracy.

    b is a NumPy array or a tensor on the CPU, also if M is on a GPU, or a tensor on the device
    of M. The real and imaginary parts of a complex b are separate columns for a real M.
    """
    return Mixed(M)
