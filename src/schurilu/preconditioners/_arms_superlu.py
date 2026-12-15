"""Isolate complex SuperLU last-level factors from native exits in z_div.c.

SciPy's SuperLU object cannot be serialized. The worker exports its sparse
factors and permutations, so no worker or native SuperLU calls are needed
during Krylov iterations.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse


def _worker():
    # This file is executed as a script, including for source-tree installs.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from schurilu.preconditioners.superlu import superlu

    S = sparse.load_npz("schur.npz")
    result = superlu(S, droptol=float(sys.argv[1]) or None)
    lu = result.lu
    sparse.save_npz("lower.npz", lu.L, compressed=False)
    sparse.save_npz("upper.npz", lu.U, compressed=False)
    np.savez("perm.npz", rows=result.perm[np.argsort(lu.perm_r)], cols=result.perm[np.argsort(lu.perm_c)])


class ExportedLU:
    """Apply exported SuperLU factors with the package's triangular solves."""

    def __init__(self, L, U, rows, cols):
        from schurilu.preconditioners._base import ILUResult

        self.rows, self.cols = rows, cols
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dinv = 1.0 / U.diagonal()
        if not all(np.isfinite(a).all() for a in (dinv, L.data, U.data)):
            raise RuntimeError("SuperLU produced a zero pivot or non-finite factors")
        self.dtype = L.dtype
        self.n = L.shape[0]
        self.nnz = L.nnz + U.nnz
        self._factors = ILUResult(sparse.tril(L, -1, format="csr"), dinv, sparse.triu(U, 1, format="csr"))

        self.backend = self._factors.backend

    def _native(self, dtype):
        return ("permute", self.rows, self.cols, self._factors._native(dtype))

    def solve(self, b):
        y = self._factors.solve(np.asarray(b)[self.rows])
        x = np.empty_like(y)
        x[self.cols] = y
        return x


def isolated_superlu(S, droptol):
    """Report a native exit as a normal, catchable factorization failure."""
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        sparse.save_npz(directory / "schur.npz", S, compressed=False)
        try:
            run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(droptol or 0.0)],
                cwd=directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("complex SuperLU worker timed out after 60 seconds") from exc
        except OSError as exc:
            raise RuntimeError(f"cannot launch complex SuperLU worker: {exc}") from exc
        if run.returncode or not (directory / "perm.npz").is_file():
            detail = run.stdout.decode(errors="replace").strip().splitlines()
            message = detail[-1] if detail else "no diagnostic"
            raise RuntimeError(f"complex SuperLU worker exited with status {run.returncode}: {message}")
        L = sparse.load_npz(directory / "lower.npz")
        U = sparse.load_npz(directory / "upper.npz")
        with np.load(directory / "perm.npz", allow_pickle=False) as perm:
            return ExportedLU(L, U, perm["rows"], perm["cols"])


if __name__ == "__main__":
    _worker()
