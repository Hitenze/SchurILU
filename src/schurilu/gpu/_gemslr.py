"""The GeMSLR hierarchy on a torch device. GeMSLR builds it when device is given."""
from __future__ import annotations

import numpy as np

from ._cudss import cudss
from ._dense import dense_lu
from ._direct import DirectSolver, csr_tensor, torch

# A dense factor of this order takes 128 MB in double precision.
DENSE_LIMIT = 4096

_TORCH_TYPES = {"f": torch.float32, "d": torch.float64, "F": torch.complex64, "D": torch.complex128}


class Block:
    """A block of the matrix for a method that factors it on the device."""

    tensors = True

    def __init__(self, A, device) -> None:
        self._matrix = A
        self.device = device
        self.shape = A.shape
        self.dtype = A.dtype


def factor(A, device, method, last, check_stability=True):
    """Factor a block with method, or with cuDSS, or a small last level with dense LU."""
    block = Block(A, device)
    if method is not None:
        return method(block)
    if last and A.shape[0] <= DENSE_LIMIT:
        return dense_lu(block)
    return cudss(block, check_stability=check_stability)


class Hierarchy(DirectSolver):
    """Levels on one device. Vectors are (k, n) tensors with one right-hand side per row."""

    def __init__(self, p, dtype, device, shift) -> None:
        super().__init__(len(p), _TORCH_TYPES[dtype.char], device)
        self._p = torch.from_numpy(np.array(p)).to(device)
        self._shift = shift
        self._levels: list = []

    def add(self, level) -> None:
        """Append a level of GeMSLR, whose correction can be set later."""
        if "ilu_C" in level:
            self._levels.append({"solver": level["ilu_C"]})
            return
        parts = {name: csr_tensor(level[name], self.device, False) for name in ("E", "F", "C")}
        self._levels.append({**parts, "solver": level["ilu_B"], "nB": level["nB"]})

    def correct_with(self, index, Z, G) -> None:
        """Move the low-rank correction to the device and drop C, which only the setup uses."""
        del self._levels[index]["C"]
        self._levels[index].update(
            Z=torch.from_numpy(np.ascontiguousarray(Z)).to(self.device, self._torch_dtype),
            G=torch.from_numpy(np.ascontiguousarray(G)).to(self.device, self._torch_dtype))

    @staticmethod
    def _times(A, X):
        return (A @ X.T).T

    def _factor_solve(self, level, X):
        if not X.numel():
            return X
        return level["solver"].solve(X.T).T

    def _solve(self, B):
        X = torch.empty_like(B)
        X[:, self._p] = self.solve_from(0, B[:, self._p])
        return X

    def solve_from(self, index, X):
        level = self._levels[index]
        if index == len(self._levels) - 1:
            return self._factor_solve(level, X)
        nB = level["nB"]
        z = self._factor_solve(level, X[:, :nB])
        y = self._correct(level, X[:, nB:] - self._times(level["E"], z))
        y = self.solve_from(index + 1, y)
        return torch.cat((z - self._factor_solve(level, self._times(level["F"], y)), y), dim=1)

    def _correct(self, level, X):
        Z, G = level["Z"], level["G"]
        if not Z.shape[1]:
            return self._shift * X
        c = X @ Z.conj()
        Y = (c @ G.T) @ Z.T
        if Z.shape[1] == Z.shape[0]:
            return Y
        rest = X - c @ Z.T
        if self._shift != 1:
            rest = rest - (rest @ Z.conj()) @ Z.T
        return Y + self._shift * rest

    def schur_error(self, index):
        """The action of I - S inv(M) on NumPy vectors, where M is the solve from the next level."""
        level = self._levels[index]

        def apply(x):
            X = torch.from_numpy(np.array(x)).to(self.device, self._torch_dtype)
            X = X.reshape(len(x), -1).T
            Y = self.solve_from(index + 1, X)
            W = self._factor_solve(level, self._times(level["F"], Y))
            R = X - self._times(level["C"], Y) + self._times(level["E"], W)
            return R.T.reshape(x.shape).cpu().numpy().astype(x.dtype, copy=False)

        return apply
