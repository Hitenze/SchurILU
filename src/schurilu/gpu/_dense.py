"""Dense LU with partial pivoting."""
from __future__ import annotations

from ._direct import DirectSolver, csr_tensor, torch, torch_device, unwrap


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


def dense_lu(A, *, device=None, check_finite: bool = True) -> DenseLU:
    """Factor a sparse or dense matrix as a dense one, for small systems.

    The device defaults to that of a tensor or a GPU matrix, and to the CPU otherwise.
    """
    A, device = unwrap(A, device)
    device = torch_device("cpu" if device is None else device)
    A = csr_tensor(A, device, check_finite)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(A.shape)}")
    return DenseLU(A.to_dense())
