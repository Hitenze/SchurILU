"""Dense LU with partial pivoting."""
from __future__ import annotations

from schurilu.utils._helpers import _NONFINITE

from ._direct import DirectSolver, csr_tensor, dense_tensor, torch, torch_device, unwrap

# Entries copied at once, with 16 bytes each for their positions.
_CHUNK = 2**20


class DenseLU(DirectSolver):

    def __init__(self, A: torch.Tensor) -> None:
        super().__init__(A.shape[0], A.dtype, A.device)
        self._lu, self._pivots, info = torch.linalg.lu_factor_ex(A)
        if self.n and int(info) != 0:
            raise RuntimeError(f"Factor is exactly singular (zero pivot in column {int(info) - 1})")

    @property
    def nnz(self) -> int:
        return self.n * self.n

    def _tensors(self):
        return self._lu, self._pivots

    def _solve(self, B):
        return torch.linalg.lu_solve(self._lu, self._pivots, B.T).T.contiguous()

    def __repr__(self) -> str:
        return f"DenseLU(n={self.n}, dtype={self.dtype}, device={self.device})"


def _to_dense(A: torch.Tensor, check_finite: bool) -> torch.Tensor:
    """A CSR tensor without duplicates as a dense one. A.to_dense() takes several times the memory."""
    n, m = A.shape
    D = torch.zeros((n, m), dtype=A.dtype, device=A.device)
    ptr, col, val = A.crow_indices().to(torch.int64), A.col_indices(), A.values()
    finite = torch.ones((), dtype=torch.bool, device=A.device)
    step = max(1, _CHUNK // max(1, m))
    starts = [*range(0, n, step), n]
    bounds = ptr[starts].tolist()
    for first, last, begin, end in zip(starts, starts[1:], bounds, bounds[1:]):
        rows = torch.arange(first, last, device=A.device)
        rows = torch.repeat_interleave(rows, ptr[first:last + 1].diff(), output_size=end - begin)
        part = val[begin:end].clone()
        if check_finite:
            finite &= torch.isfinite(part).all()
        D[rows, col[begin:end].to(torch.int64)] = part
    if not bool(finite):
        raise ValueError(_NONFINITE)
    return D


def dense_lu(A, *, device=None, check_finite: bool = True) -> DenseLU:
    """Factor a sparse or dense matrix as a dense one, for small systems.

    The device defaults to that of a tensor or a GPU matrix, and to the CPU otherwise.
    """
    A, device = unwrap(A, device)
    device = torch_device("cpu" if device is None else device)
    dense = isinstance(A, torch.Tensor) and A.layout == torch.strided
    if dense:
        A = dense_tensor(A, device, check_finite)
    else:
        A = csr_tensor(A, device, False, copy=False)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(A.shape)}")
    return DenseLU(A if dense else _to_dense(A, check_finite))
