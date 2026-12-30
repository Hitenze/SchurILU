"""Matrices [B F; E C] whose block B needs pivots from other rows."""
import numpy as np
from scipy import sparse

NAMES = ("cyclic", "saddle point", "diagonal 1e-3", "diagonal 1e-20")
# Blocks B that also need the row and column scales of the matching.
SCALED = ((np.float32, "saddle point", 1e-6), (np.complex64, "saddle point", 1e-12),
          (np.float64, "saddle point", 1e-14), (np.float64, "bidiagonal", 1e10),
          (np.float32, "units", 1e8), (np.float64, "units", 1e12))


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


def scaled_case(name, dtype, scale):
    """The same with entries of very different sizes in B."""
    if name == "saddle point":
        A, nB = pivot_case(name, dtype)
        A = A.tolil()
        A[:100, :100] *= scale
        return sparse.csr_matrix(A, dtype=dtype), nB
    rng = np.random.default_rng(3)
    n = 60
    if name == "bidiagonal":  # the order of the rows is the best already
        above = np.where(np.arange(1, n) % 6, scale, 0)  # inv(B) stays in range
        B = sparse.diags([np.ones(n), above], [0, 1], format="csr")
    else:
        rows, cols = (sparse.diags(scale**rng.uniform(-0.5, 0.5, n)) for _ in range(2))
        B = sparse.csr_matrix(sparse.random(n, n, 0.04, random_state=rng) + 3 * sparse.eye(n))
        B = sparse.csr_matrix(rows @ B[rng.permutation(n)] @ cols)
    F = sparse.diags(abs(B).max(axis=1).toarray().ravel()) @ sparse.random(n, 10, 0.1, random_state=rng)
    E = sparse.random(10, n, 0.1, random_state=rng)
    return sparse.csr_matrix(sparse.bmat([[B, F], [E, 4 * sparse.eye(10)]]), dtype=dtype), n


def far_apart(rng, decades, scale=1.0):
    """A well-conditioned matrix with rows and columns of very different sizes, nB and S."""
    n = int(rng.integers(8, 40))
    B = (sparse.random(n, n, 3 / n, random_state=rng) + 3 * sparse.eye(n)).toarray()
    B = B[rng.permutation(n)]
    F, E = (sparse.random(*shape, 0.3, random_state=rng).toarray() for shape in ((n, 5), (5, n)))
    rows, cols = (np.append(10.0**rng.uniform(-decades, decades, n), np.ones(5)) for _ in range(2))
    A = scale * rows[:, None] * np.block([[B, F], [E, 3 * np.eye(5)]]) * cols
    return A, n, scale * (3 * np.eye(5) - E @ np.linalg.solve(B, F))


def componentwise_error(A, x, b):
    A = A.astype(np.result_type(A.dtype, np.float64))
    return (abs(A @ x - b) / (abs(A) @ abs(x) + abs(b))).max()


def backward_error(A, x, b):
    A = A.astype(np.result_type(A.dtype, np.float64))
    norm = np.linalg.norm
    return norm(A @ x - b) / (sparse.linalg.norm(A) * norm(x) + norm(b))
