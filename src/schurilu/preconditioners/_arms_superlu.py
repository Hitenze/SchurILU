# SPDX-FileCopyrightText: 2026 Tianshi Xu
# SPDX-License-Identifier: LGPL-2.1-only

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse


def _worker():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from schurilu.preconditioners.superlu import superlu

    S = sparse.load_npz("schur.npz")
    result = superlu(S, droptol=float(sys.argv[1]) or None, check_finite=sys.argv[2] == "1")
    L, U, rows, cols = export(result, S)
    sparse.save_npz("lower.npz", L, compressed=False)
    sparse.save_npz("upper.npz", U, compressed=False)
    np.savez("perm.npz", rows=rows, cols=cols)


def _cancelled(L, U):
    """The pivots that rounding errors of the products subtracted from them can explain."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        terms = abs(L).tocsr().multiply(abs(U).T.tocsr()).tocsr()
        pivots = abs(U.diagonal())
        products = np.diff(terms.indptr) - 1
        bound = np.asarray(terms.sum(axis=1)).ravel() - pivots
        return pivots < products * np.finfo(U.dtype).eps * bound


def _singular(result, A):
    """Whether a solve gives a solution so large that A must be singular up to rounding errors."""
    with np.errstate(all="ignore"):
        size = abs(A)
        b = size.max(axis=1).toarray().ravel() * np.random.default_rng(0).uniform(1, 2, A.shape[0])
        x = result.solve(b.astype(A.dtype))
        return not (size @ abs(x) <= 1e10 * b).all()


def export(result, A):
    """L, U and the permutations of rows and columns, with A[rows][:, cols] = L U."""
    lu = result.lu
    L, U = lu.L, lu.U
    # The trial solve is cheap. The bound then tells rounding errors from exact small pivots.
    if A.shape[0] and _singular(result, A) and _cancelled(L, U).any():
        raise RuntimeError("Factor is singular up to rounding errors")
    order = np.argsort(lu.perm_r)
    if result.row_scale is not None:
        d = 1 / result.row_scale[order]
        L = sparse.csc_matrix(sparse.diags(d) @ L @ sparse.diags(1 / d), dtype=L.dtype)
        U = sparse.csc_matrix(sparse.diags(d) @ U, dtype=U.dtype)
    return L, U, result.perm[order], result.perm[np.argsort(lu.perm_c)]


class ExportedLU:

    def __init__(self, L, U, rows, cols):
        from schurilu.preconditioners._base import ILUResult

        self.rows, self.cols = rows, cols
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            d = U.diagonal()
            # The modulus of a complex pivot can exceed the largest number.
            dinv = np.where(np.isinf(abs(d)), .5 / (d * .5), 1.0 / d)
        if not all(np.isfinite(a).all() for a in (dinv, L.data, U.data)):
            raise RuntimeError("SuperLU produced a zero pivot or non-finite factors")
        self.dtype = L.dtype
        self.n = L.shape[0]
        self.nnz = L.nnz + U.nnz
        self._factors = ILUResult(sparse.tril(L, -1, format="csr"), dinv, sparse.triu(U, 1, format="csr"))

        self.backend = self._factors.backend

    def _native(self, dtype):
        from schurilu._operators import described

        return ("permute", self.rows, self.cols, described(self._factors, dtype))

    def solve(self, b):
        y = self._factors.solve(np.asarray(b)[self.rows])
        x = np.empty_like(y)
        x[self.cols] = y
        return x


def isolated_superlu(S, droptol, *, check_finite=True):
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        sparse.save_npz(directory / "schur.npz", S, compressed=False)
        try:
            run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(droptol or 0.0),
                 "1" if check_finite else "0"],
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
