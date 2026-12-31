"""FSAI(0) with checks, setup and solve on a torch device."""
from __future__ import annotations

import zlib

import numpy as np
from scipy.linalg import LinAlgError
from scipy.sparse.csgraph import connected_components

from schurilu.preconditioners import fsai as _host

from ._csr import (
    TORCH_DTYPES, Csr, GpuFactor, GpuMatrix, as_gpu_matrix, full_precision, ldexp, pointers, rows_of,
    settle, torch,
)

# Entries of the local blocks that are factored in one batch.
_BATCH_ENTRIES = 2**24
# Iterations between two reads of numbers from the device.
_CHECK_EVERY = 10


class FSAI0(GpuFactor):
    """The factor L with L^H L close to inv(A), and its adjoint, on one device."""

    def __init__(self, L: Csr, device) -> None:
        super().__init__(L.shape[0], L.val.dtype, device)
        self._L = L
        self._LH = L.adjoint()
        settle(self.device)

    @property
    def L(self) -> torch.Tensor:
        """The factor as a CSR tensor, or COO on an Apple GPU."""
        return self._L.handle(self._L.val.dtype)

    @property
    def nnz(self) -> int:
        return self._L.nnz

    _stored = nnz

    def _solve(self, x):
        return self._LH @ (self._L @ x)

    def __repr__(self) -> str:
        return f"FSAI0(n={self.n}, nnz(L)={self.nnz}, dtype={self.dtype}, device={self.device})"


def _bucket(size: torch.Tensor) -> torch.Tensor:
    """Round block orders up to at most four values per power of two."""
    step = torch.where(size > 8, 2 ** (torch.log2((size - 1).clamp(min=1)).floor() - 2), 1).to(size)
    return (size + step - 1) // step * step


def _last_rows(A: Csr, keys, cols, ptr, part, m, i, j, values):
    """Write the rows `part` of L, whose blocks are padded to order m. Its temporaries end here."""
    n, device = A.shape[0], ptr.device
    position = ptr[part + 1][:, None] - m + torch.arange(m, device=device)
    inside = position >= ptr[part][:, None]
    P = cols[position.clamp(min=0)]
    wanted = torch.where(inside[:, j], P[:, i] * n + P[:, j], -1)
    found = torch.searchsorted(keys, wanted).clamp_(max=len(keys) - 1)
    entries = torch.where(keys[found] == wanted, A.val[found], 0)
    del wanted, found
    K = entries.new_zeros((len(part), m, m))
    K[:, i, j] = torch.where(~inside[:, j] & (i == j), 1, entries)
    del entries
    C, info = torch.linalg.cholesky_ex(K)
    e = K.new_zeros((len(part), m, 1))
    del K
    e[:, -1] = 1
    y = torch.linalg.solve_triangular(C.mH, e, upper=True)[:, :, 0]
    values[position[inside]] = y.conj()[inside]
    return info


def factor(A: Csr, device) -> FSAI0:
    n = A.shape[0]
    rows, cols = rows_of(A.ptr, A.nnz), A.col.to(torch.int64)
    lower = cols <= rows
    rows_l, cols_l = rows[lower], cols[lower]
    ptr = pointers(rows_l, n)
    size = ptr.diff()
    if n and not bool((cols_l[(ptr[1:] - 1).clamp(min=0)] == torch.arange(n, device=device)).all()):
        raise LinAlgError("fsai0 missing diagonal")
    keys = rows * n + cols
    values = A.val.new_zeros(len(rows_l))
    # Pad each block with leading rows of the identity to one of a few orders.
    # The factor of the block itself and the last row of its inverse stay the same.
    order = _bucket(size)
    failed = torch.full((), n, dtype=torch.int64, device=device)
    for m in torch.unique(order).tolist():
        i, j = torch.tril_indices(m, m, device=device)
        members = torch.nonzero(order == m)[:, 0]
        for part in members.split(max(1, _BATCH_ENTRIES // (m * m))):
            info = _last_rows(A, keys, cols_l, ptr, part, m, i, j, values)
            failed = torch.minimum(failed, torch.where(info > 0, part, n).min())
    del keys, rows, cols, lower, rows_l
    if n:
        row = int(failed)
        if row < n:
            raise LinAlgError(f"fsai0 failed to factor the local block for row {row}")
        if not bool(torch.isfinite(values).all()):
            raise LinAlgError("fsai0 obtained a non-finite factor")
    return FSAI0(Csr(ptr, cols_l, values, A.shape), device)


def _products(B: Csr, G, p):
    if G is None:
        return B @ p
    L, LH = G
    return L @ (B @ (LH @ p))


def _positive_curvature(B: Csr, maxiter: int, seed: int, device, G=None):
    """The test of preconditioners.fsai._curvature_test, with products on the device."""
    rng = torch.Generator(device).manual_seed(seed)
    r = torch.randn(B.shape[0], generator=rng, device=device, dtype=B.val.dtype)
    p = r.clone()
    rho = torch.vdot(r, r).real
    history = []
    for step in range(1, maxiter + 1):
        q = _products(B, G, p)
        curvature = torch.vdot(p, q).real
        r = r - (rho / curvature) * q
        previous, rho = rho, torch.vdot(r, r).real
        p = r + (rho / previous) * p
        history += [curvature, rho]
        if step % _CHECK_EVERY == 0 or step == maxiter:
            # Later steps of a batch can divide by zero, so go by the first event.
            for c, s in torch.stack(history).reshape(-1, 2).tolist():
                if not c > 0:
                    return False
                if s <= 1e-12:
                    return True
            history = []
    return None


def _seed(B) -> int:
    return zlib.crc32(np.ascontiguousarray(B.indices), zlib.crc32(np.ascontiguousarray(B.data)))


def _every_component(G: GpuMatrix, marked: torch.Tensor) -> bool:
    """Whether every connected component of a symmetric pattern has a marked row."""
    A = G._csr
    links = Csr(A.ptr, A.col, (A.val != 0).to(torch.float32), A.shape)
    seen = marked.to(torch.float32)
    for _ in range(8):
        before = seen
        for _ in range(16):
            seen = ((links @ seen) + seen > 0).to(torch.float32)
        reached, changed = torch.stack([seen.min(), (seen != before).max().to(seen.dtype)]).tolist()
        if reached:
            return True
        if not changed:
            return False
    # Marked rows are far away, so a search on the CPU is faster.
    count, labels = connected_components(G._matrix != 0, directed=False)
    return np.unique(labels[marked.cpu().numpy()]).size == count


def _dominance(rows, size, diag, count):
    """How far each diagonal entry exceeds the sum of `size` over its row, all in double precision.

    The numbers are split so that their high parts add up exactly, in any order.
    """
    zeros = torch.zeros_like(diag)
    exponent = torch.frexp(zeros.scatter_reduce(0, rows, size, "amax"))[1]
    exponent += torch.frexp((count + 2).to(diag.dtype))[1]
    unit = ldexp(torch.ones_like(diag), exponent)[rows]
    high = (size + unit) - unit
    return diag - zeros.index_add(0, rows, high) - zeros.index_add(0, rows, size - high)


def _is_definite(G: GpuMatrix):
    """Whether checks on the device alone show that A is Hermitian positive definite.

    True or False, or None if the CG test did not settle it. Unless it is True, the checks for
    the CPU decide.
    """
    A = G._csr
    n = A.shape[0]
    if n <= 64:
        return False
    rows, cols = rows_of(A.ptr, A.nnz), A.col.to(torch.int64)
    order = torch.argsort(cols, stable=True)   # the entries of the transpose, row by row
    on_diagonal = rows == cols
    entries = torch.stack([(rows == cols[order]).all() & (cols == rows[order]).all(),
                           on_diagonal.sum() == n])
    if not bool(entries.all()):
        return False
    diag = A.val[on_diagonal]
    scale = diag.abs().sqrt()
    delta = (A.val - A.val[order].conj()).abs()
    eps = torch.finfo(A.val.dtype).eps
    # In single precision, small terms would vanish from the sums.
    wide = torch.promote_types(A.val.dtype, torch.float64)
    diag = diag.real.to(torch.float64)
    count = A.ptr.diff()
    gap = _dominance(rows, A.val.to(wide).abs().masked_fill(on_diagonal, 0), diag, count)
    # The diagonal of a singular matrix can be a rounded sum of its row.
    strict = gap > eps * count.to(diag.dtype) * diag
    hermitian, positive, dominant, weak, width = torch.stack([
        (delta <= 64 * eps * scale[rows] * scale[cols]).all(), (diag > 0).all(),
        strict.all(), (gap >= 0).all(), (rows - cols).max()]).tolist()
    if not (hermitian and positive):
        return False
    if dominant or (weak and _every_component(G, strict)):
        return True
    if width <= 16:
        return False    # the CPU factors a narrow band, which is more reliable than CG
    d = diag.rsqrt()
    B = A.val.to(wide) * d[rows] * d[cols]
    B[on_diagonal] -= 64 * torch.finfo(torch.float64).eps
    if not bool(torch.isfinite(B).all()):
        return False
    return _positive_curvature(Csr(A.ptr, A.col, B, A.shape), 500, _seed(G._matrix), G.device)


def fsai0(A, repair: bool = False, check_finite: bool = True) -> FSAI0:
    """Build an FSAI(0) inverse on the GPU that holds A.

    The checks take double precision, so for an Apple GPU the CPU does the setup.
    """
    G = as_gpu_matrix(A, check_finite)
    if G.shape[0] != G.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {G.shape}")
    on_host = G.device.type == "mps"
    device = torch.device("cpu") if on_host else G.device
    with full_precision(device):
        definite = not on_host and _is_definite(G)
    if definite:
        try:
            return factor(G._csr, G.device)
        except LinAlgError:
            if not repair:
                raise

    def build(M):
        if on_host:
            from schurilu.parallel import _Setup

            L = _Setup().build(_host._factor, M).L
            return FSAI0(Csr.from_scipy(L, G.device), G.device)
        same = M is G._matrix
        return factor(G._csr if same else Csr.from_scipy(M, G.device), G.device)

    def curvature_test(B, maxiter, L=None):
        if definite is None and L is None and maxiter == 500:
            return None    # the same test as in _is_definite
        L = None if L is None else Csr.from_scipy(L, device)
        pair = None if L is None else (L, L.adjoint())
        return _positive_curvature(Csr.from_scipy(B, device), maxiter, _seed(B), device, pair)

    return _host._checked_factor(G._matrix, repair, build, curvature_test, stacklevel=4)
