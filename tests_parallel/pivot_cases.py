"""Matrices [B F; E C] whose block B needs pivots from other rows."""
import numpy as np
from scipy import sparse

NAMES = ("cyclic", "saddle point", "diagonal 1e-3", "diagonal 1e-20")


def leading_block(name):
    rng = np.random.default_rng(4)
    if name == "cyclic":
        B = sparse.random(150, 150, 0.02, random_state=rng, format="lil") * 1e-3
        B.setdiag(0)
        return B.tocsr() + sparse.csr_matrix((np.ones(150), (np.arange(150), np.roll(np.arange(150), 1))))
    if name == "saddle point":
        G = sparse.random(40, 100, 0.05, random_state=rng) + sparse.eye(40, 100)
        return sparse.bmat([[sparse.diags(rng.uniform(1, 2, 100)), G.T], [G, None]], format="csr")
    B = sparse.random(150, 150, 0.04, random_state=rng, format="lil")
    B.setdiag(float(name.split()[1]) * rng.uniform(1, 2, 150))
    return B.tocsr()


def pivot_case(name, dtype, m=50):
    """The whole matrix in canonical CSR format, and the order of B."""
    rng = np.random.default_rng(6)
    B = leading_block(name)
    n = B.shape[0] + m
    C = sparse.random(m, m, 0.05, random_state=rng) + 4 * sparse.eye(m)
    A = sparse.block_diag((B, C)) + 0.01 * sparse.random(n, n, 0.02, random_state=rng)
    if np.dtype(dtype).kind == "c":
        A = A * np.exp(0.7j)
    A = sparse.csr_matrix(A, dtype=dtype)
    A.sum_duplicates()
    return A, B.shape[0]


def backward_error(A, x, b):
    A = A.astype(np.result_type(A.dtype, np.float64))
    norm = np.linalg.norm
    return norm(A @ x - b) / (sparse.linalg.norm(A) * norm(x) + norm(b))
