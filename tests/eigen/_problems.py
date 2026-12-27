# SPDX-License-Identifier: LGPL-2.1-only
"""Small test problems built from scratch, with dense reference eigenvalues."""

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu.eigen.utils import laplacian


def mass_1d(n):
    """P1 finite element mass matrix on a uniform grid with ``n`` interior nodes."""
    h = 1.0 / (n + 1)
    return sp.diags([np.full(n - 1, h / 6), np.full(n, 4 * h / 6), np.full(n - 1, h / 6)],
                    [-1, 0, 1], format="csr")


def stiff_1d(n):
    h = 1.0 / (n + 1)
    return sp.diags([np.full(n - 1, -1 / h), np.full(n, 2 / h), np.full(n - 1, -1 / h)],
                    [-1, 0, 1], format="csr")


def fem_2d(nx, ny):
    """Q1-like tensor product pencil (K, M) on the unit square, both SPD."""
    Kx, Ky, Mx, My = stiff_1d(nx), stiff_1d(ny), mass_1d(nx), mass_1d(ny)
    K = sp.kron(My, Kx) + sp.kron(Ky, Mx)
    M = sp.kron(My, Mx)
    return K.tocsr(), M.tocsr()


def random_pencil(nx, ny, seed=0):
    """SPD pencil with random weights on the 5-point grid graph."""
    rng = np.random.default_rng(seed)
    P = laplacian(nx, ny).tocoo()
    off = P.row < P.col
    r, c = P.row[off], P.col[off]
    n = nx * ny

    def spd(scale, shift):
        v = -rng.uniform(0.2, 1.0, r.size) * scale
        W = sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        d = np.abs(W).sum(axis=1).A1 + rng.uniform(0.0, shift, n)
        return (W + sp.diags(d)).tocsr()

    return spd(1.0, 0.5), spd(0.2, 1.0)


def reference(A, M=None):
    Ad = A.toarray()
    if M is None:
        return np.linalg.eigvalsh(Ad)
    return sla.eigh(Ad, M.toarray(), eigvals_only=True)


__all__ = ["laplacian", "mass_1d", "stiff_1d", "fem_2d", "random_pencil", "reference"]
