# SPDX-License-Identifier: LGPL-2.1-only
"""Test-problem helpers: Laplacians with known eigenvalues and Matrix Market input."""

from __future__ import annotations

from inspect import signature
from typing import Any, Optional, Tuple

import numpy as np
import scipy.io
import scipy.sparse as sp

from schurilu.utils import fd3d

__all__ = ["laplacian", "laplacian_eigenvalues", "mmread", "mmwrite_array"]

_CONVENTIONS = ("fd3d", "evsl", "schurcheb")


def _lap_diag(nx: int, ny: int, nz: int, convention: str) -> float:
    if convention == "fd3d":                 # schurilu.utils.fd3d
        return 6.0 if nz > 1 else (4.0 if ny > 1 else 2.0)
    if convention == "evsl":                 # EVSL TESTS/COMMON lapgen
        return 6.0 if nz > 1 else 4.0
    if convention == "schurcheb":            # Schurcheb Laplacian(nx, ny, nz, 0, 0, 0, 0)
        return 4.0 if min(nx, ny, nz) == 1 else 6.0
    raise ValueError(f"convention must be one of {_CONVENTIONS}, got {convention!r}")


def _check_dims(nx: int, ny: int, nz: int) -> Tuple[int, int, int]:
    dims = tuple(int(d) for d in (nx, ny, nz))
    if any(d < 1 for d in dims):
        raise ValueError(f"grid sizes must be >= 1, got {dims}")
    return dims  # type: ignore[return-value]


def laplacian(nx: int, ny: int = 1, nz: int = 1, *, convention: str = "fd3d") -> sp.csr_matrix:
    """Finite-difference Laplacian on an ``nx x ny x nz`` grid, Dirichlet BC, ``x`` fastest.

    Off-diagonal entries are ``-1`` between grid neighbours.  The diagonal
    depends on ``convention``:

    * ``"fd3d"`` (default, ``schurilu.utils.fd3d``): 6 if ``nz > 1``, else 4
      if ``ny > 1``, else 2;
    * ``"evsl"``: as EVSL's test drivers (``lapgen``): 6 if ``nz > 1``, else 4;
    * ``"schurcheb"``: as Schurcheb's ``-n nx ny nz`` problem: 4 if any size is 1, else 6.

    :func:`laplacian_eigenvalues` gives the exact eigenvalues of each.
    """
    nx, ny, nz = _check_dims(nx, ny, nz)
    if convention == "fd3d":
        return sp.csr_matrix(fd3d(nx, ny, nz), dtype=np.float64)
    diag = _lap_diag(nx, ny, nz, convention)

    def path(m: int) -> sp.csr_matrix:
        e = np.ones(max(m - 1, 0))
        return sp.diags([-e, -e], [-1, 1], shape=(m, m), format="csr")

    Ix, Iy, Iz = (sp.identity(m, format="csr") for m in (nx, ny, nz))
    off = (sp.kron(Iz, sp.kron(Iy, path(nx))) + sp.kron(Iz, sp.kron(path(ny), Ix))
           + sp.kron(path(nz), sp.kron(Iy, Ix)))
    return (off + diag * sp.identity(nx * ny * nz)).tocsr().astype(np.float64)


def laplacian_eigenvalues(nx: int, ny: int = 1, nz: int = 1, *, convention: str = "fd3d",
                          interval: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Exact eigenvalues (ascending) of :func:`laplacian` with the same arguments.

    The grid Laplacian is ``d I`` plus a Kronecker sum of path graphs, so its
    eigenvalues are ``d - 2 sum_k cos(i_k pi / (n_k + 1))``.  With
    ``interval=(a, b)`` only those in ``[a, b]`` are returned (EVSL ``exeiglap3``).
    """
    nx, ny, nz = _check_dims(nx, ny, nz)
    diag = _lap_diag(nx, ny, nz, convention)
    parts = [-2.0 * np.cos(np.arange(1, m + 1) * np.pi / (m + 1)) if m > 1 else np.zeros(1)
             for m in (nx, ny, nz)]
    ev = diag + np.add.outer(np.add.outer(parts[2], parts[1]), parts[0]).ravel()
    ev = np.sort(ev)
    if interval is not None:
        a, b = (float(t) for t in interval)
        slack = 1e3 * np.finfo(np.float64).eps * max(1.0, abs(a), abs(b))
        ev = ev[(ev >= a - slack) & (ev <= b + slack)]
    return ev


def mmread(path: Any, *, index_base: int = 1) -> sp.csr_matrix:
    """Read a Matrix Market file as a full (both triangles) float64 CSR matrix.

    ``index_base=0`` reads coordinate files whose indices start at 0 (EVSL's
    ``MM0`` matrices); the default 1 is the Matrix Market standard (``MM1``).
    """
    if index_base == 1:
        # The SciPy default is changing to sparse arrays. Older releases
        # always return matrices and do not accept the keyword.
        options = {"spmatrix": True} if "spmatrix" in signature(scipy.io.mmread).parameters else {}
        A = sp.csr_matrix(scipy.io.mmread(path, **options))
        if np.iscomplexobj(A.data):
            if np.any(A.data.imag != 0):
                raise TypeError("only real Matrix Market entries are supported")
            A = A.real
        return A.astype(np.float64, copy=False)
    if index_base != 0:
        raise ValueError("index_base must be 0 or 1")
    with open(path) as fh:
        header = fh.readline().lower().split()
        if len(header) < 5 or not header[0].endswith("matrixmarket") or header[2] != "coordinate":
            raise ValueError("index_base=0 needs a Matrix Market coordinate file")
        field, sym = header[3:5]
        columns = {"pattern": 2, "integer": 3, "real": 3, "complex": 4}
        if field not in columns or sym not in ("general", "symmetric", "hermitian", "skew-symmetric"):
            raise ValueError("unsupported Matrix Market header")
        for line in fh:
            if line.strip() and not line.lstrip().startswith("%"):
                break
        else:
            raise ValueError("missing Matrix Market dimensions")
        nr, nc, nnz = (int(t) for t in line.split())
        if min(nr, nc, nnz) < 0 or (sym != "general" and nr != nc):
            raise ValueError("invalid Matrix Market dimensions")
        if nnz == 0:
            if any(line.split("%", 1)[0].strip() for line in fh):
                raise ValueError("unexpected Matrix Market entries")
            return sp.csr_matrix((nr, nc), dtype=np.float64)
        data = np.loadtxt(fh, comments="%", ndmin=2)
    if data.shape != (nnz, columns[field]):
        raise ValueError(f"expected {nnz} Matrix Market entries with {columns[field]} fields")
    if not np.all(np.isfinite(data)) or np.any(data[:, :2] != np.floor(data[:, :2])):
        raise ValueError("expected finite values and integral coordinates")
    if field == "complex" and np.any(data[:, 3] != 0):
        raise TypeError("only real Matrix Market entries are supported")
    i, j = data[:, 0].astype(np.int64), data[:, 1].astype(np.int64)
    v = data[:, 2] if data.shape[1] > 2 else np.ones(i.size)
    if sym in ("symmetric", "skew-symmetric", "hermitian"):
        off = i != j
        sgn = -1.0 if sym == "skew-symmetric" else 1.0
        i, j, v = np.r_[i, j[off]], np.r_[j, i[off]], np.r_[v, sgn * v[off]]
    return sp.csr_matrix((v, (i, j)), shape=(nr, nc), dtype=np.float64)


def mmwrite_array(path: Any, X: np.ndarray, fmt: str = "%24.20f") -> None:
    """Write a vector (one value per line) or a matrix (one row per line) as plain text."""
    X = np.asarray(X, dtype=np.float64)
    with open(path, "w") as fh:
        if X.ndim == 1:
            for x in X:
                fh.write((fmt % x) + " \n")
        else:
            for row in X:
                fh.write("".join((fmt % x) + " " for x in row) + "\n")
