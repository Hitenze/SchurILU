"""Triangular solves on a torch device, one level of independent rows at a time."""
from __future__ import annotations

import warnings
from typing import Any, NamedTuple, Optional

import numpy as np

from ._csr import TORCH_DTYPES, Csr, GpuFactor, apply, pointers, rows_of, torch

# Consecutive small levels with at most this many rows together become one dense block.
_DENSE_ROWS = 256


def levels(ptr, col, lower: bool = True) -> np.ndarray:
    """The level of each row of a strictly triangular pattern: one more than those it needs."""
    n = len(ptr) - 1
    rows = np.repeat(np.arange(n), np.diff(ptr))
    order = np.argsort(col, kind="stable")   # rows that need row j, for each j
    users, start = rows[order], np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(col, minlength=n), out=start[1:])
    missing = np.diff(ptr).astype(np.int64)
    level = np.zeros(n, dtype=np.int64)
    ready = np.flatnonzero(missing == 0)
    current = 0
    while ready.size:
        level[ready] = current
        count = start[ready + 1] - start[ready]
        offset = np.repeat(start[ready] - np.cumsum(count) + count, count)
        found = users[offset + np.arange(len(offset))]
        np.subtract.at(missing, found, 1)
        ready = np.unique(found[missing[found] == 0])
        current += 1
    return level


def by_level(level) -> tuple[np.ndarray, np.ndarray]:
    """The rows sorted by level, and where each level starts."""
    sizes = np.bincount(level) if len(level) else np.zeros(0, dtype=np.int64)
    return np.argsort(level, kind="stable"), np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)


class Block(NamedTuple):
    first: int
    last: int
    dense: bool


def _merge(level_ptr, limit) -> list[Block]:
    blocks: list[Block] = []
    first, count = 0, 0
    for a, b in zip(level_ptr[:-1], level_ptr[1:]):
        if count and b - first > limit:
            blocks.append(Block(first, a, count > 1))
            first, count = a, 0
        count += 1
    if count:
        blocks.append(Block(first, level_ptr[-1], count > 1))
    return blocks


def _blocks(level_ptr, nnz) -> list[Block]:
    """Levels as blocks. The dense ones together take a small multiple of the sparse entries."""
    limit = _DENSE_ROWS
    while limit >= 8:
        blocks = _merge(level_ptr, limit)
        if sum((b.last - b.first)**2 for b in blocks if b.dense) <= 2**20 + 8 * (nnz + level_ptr[-1]):
            return blocks
        limit //= 2
    return _merge(level_ptr, 0)


class Triangle:
    """A triangular factor whose levels are contiguous ranges of rows.

    A lower factor has a unit diagonal. An upper one is solved from the last range to the
    first, with the reciprocals D of its diagonal.
    """

    def __init__(self, ptr, col, val, level_ptr, D: Optional[torch.Tensor] = None) -> None:
        self.n = len(ptr) - 1
        self.nnz = val.numel()
        self.D = D
        self.largest = val.abs().max() if self.nnz else val.new_zeros(()).real
        self.blocks = _blocks([int(v) for v in level_ptr], self.nnz)
        device = val.device
        self._inverses: dict[int, torch.Tensor] = {}
        if any(b.dense for b in self.blocks):
            ptr, col, val = self._extract(ptr, col, val)
        self._coupling = Csr(ptr, col, val, (self.n, self.n))
        ends = torch.tensor([0] + [b.last for b in self.blocks], device=device)
        self._entries = self._coupling.ptr[ends].tolist()
        self._plans: dict[torch.dtype, list] = {}

    def _extract(self, ptr, col, val):
        """Invert the dense diagonal blocks and return the entries outside them."""
        device = val.device
        rows = rows_of(ptr, self.nnz)
        starts = torch.tensor([b.first for b in self.blocks] + [self.n], device=device)
        dense = torch.tensor([b.dense for b in self.blocks] + [False], device=device)
        row_block = torch.searchsorted(starts, rows, right=True) - 1
        inside = dense[row_block] & (col >= starts[row_block])
        inside &= col < starts[row_block + 1]
        r, c, v = rows[inside], col[inside], val[inside]
        ends = torch.searchsorted(r, starts).tolist()
        for i, block in enumerate(self.blocks):
            if not block.dense:
                continue
            part = slice(ends[i], ends[i + 1])
            T = torch.eye(block.last - block.first, dtype=val.dtype, device=device)
            T[r[part] - block.first, c[part] - block.first] = v[part]
            if self.D is None:
                right = torch.eye(len(T), dtype=val.dtype, device=device)
                self._inverses[block.first] = torch.linalg.solve_triangular(
                    T, right, upper=False, unitriangular=True)
            else:
                D = self.D[block.first:block.last]
                T = torch.where(torch.eye(len(T), dtype=torch.bool, device=device), T, D[:, None] * T)
                self._inverses[block.first] = torch.linalg.solve_triangular(
                    T, torch.diag(D), upper=True, unitriangular=True)
        outside = ~inside
        return pointers(rows[outside], self.n), col[outside], val[outside]

    def _plan(self, dtype):
        if dtype not in self._plans:
            ptr, col, val = self._coupling.ptr, self._coupling.col, self._coupling.val.to(dtype)
            D = None if self.D is None else self.D.to(dtype)
            plan = []
            for block, e0, e1 in zip(self.blocks, self._entries, self._entries[1:]):
                a, b, dense = block
                A = None
                if e1 > e0:
                    A = torch.sparse_csr_tensor(ptr[a:b + 1] - e0, col[e0:e1], val[e0:e1],
                                                size=(b - a, self.n), check_invariants=False)
                last: Any = None
                if dense:
                    last = self._inverses[a].to(dtype)
                elif D is not None:
                    last = D[a:b]
                plan.append((a, b, A, dense, last))
            self._plans[dtype] = plan if self.D is None else plan[::-1]
        return self._plans[dtype]

    def solve_(self, x: torch.Tensor) -> None:
        """Overwrite (n,) or (n, k) by the solution."""
        for a, b, A, dense, last in self._plan(x.dtype):
            part = x[a:b]
            if A is not None:
                part -= A @ x
            if dense:
                part.copy_(last @ part)
            elif last is not None:
                part *= last if x.ndim == 1 else last[:, None]


class LU(GpuFactor):
    """Incomplete factors of the leading nB rows and columns, solved by levels.

    `first` holds the rows of A in the order of L, `last` the unknowns in the order of U, and
    `middle` leads from the first order to the second. For nB < n, E has the columns of L and
    F the rows of U. `S` is the Schur complement.
    """

    def __init__(self, n, nB, L: Triangle, U: Triangle, first, last, middle=None,
                 E: Optional[Csr] = None, F: Optional[Csr] = None, S: Optional[Csr] = None) -> None:
        assert U.D is not None
        super().__init__(n, U.D.dtype, U.D.device)
        self.nB = nB
        self._L, self._U = L, U
        self._first, self._middle, self._last = first, middle, last
        self._E, self._F, self._S = E, F, S
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1

    @property
    def S(self) -> Optional[torch.Tensor]:
        """The Schur complement of a partial factorization as a CSR tensor."""
        return None if self._S is None else self._S.handle(self._S.val.dtype)

    @property
    def nnz(self) -> int:
        """Entries of L, U and S without the pivots."""
        return sum(M.nnz for M in (self._L, self._U, self._E, self._F, self._S) if M is not None)

    @property
    def _stored(self) -> int:
        return self.nnz + self.nB

    @property
    def levels(self) -> tuple[int, int]:
        """Steps that run one after the other in the solves with L and U."""
        return len(self._L.blocks), len(self._U.blocks)

    def _forward(self, x):
        z = x[self._first]
        self._L.solve_(z)
        return z

    def _backward(self, z):
        if self._middle is not None:
            z = z[self._middle]
        self._U.solve_(z)
        x = torch.empty_like(z)
        x[self._last] = z
        return x

    def _solve(self, x):
        z = self._backward(self._forward(x))
        return z if self.nB == self.n else torch.cat((z, x[self.nB:]))

    def _apply(self, kernel, b, name):
        if self._S is None or self._E is None or self._F is None:
            raise ValueError("a partial factorization with a Schur complement is required")
        return apply(kernel, b, self.n, TORCH_DTYPES[self.dtype], self.device, name)

    def eliminate(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (w, g), where g = b_C - E inv(B) b_B is the right-hand side for S."""
        def kernel(x):
            z = self._forward(x)
            return torch.cat((z, x[self.nB:] - self._E @ z))

        x = self._apply(kernel, b, "b")
        return x[:self.nB], x[self.nB:]

    def back_substitute(self, w, y) -> torch.Tensor:
        """Return [inv(B) (b_B - F y); y] for the w from eliminate(b)."""
        def kernel(x):
            z, y = x[:self.nB], x[self.nB:]
            z = z if self._middle is None else z[self._middle]
            z = z - self._F @ y
            self._U.solve_(z)
            out = torch.empty_like(x)
            out[self._last] = z
            out[self.nB:] = y
            return out

        return self._apply(kernel, torch.cat((w, y)), "[w; y]")

    def _finite(self) -> bool:
        assert self._U.D is not None
        parts = [self._U.D, self._L.largest, self._U.largest]
        parts += [M.val for M in (self._E, self._F) if M is not None]
        return bool(torch.stack([torch.isfinite(v).all() for v in parts]).all())

    def _warn_nonfinite(self, stacklevel) -> None:
        if not self._finite():
            warnings.warn("ILU factors contain NaN or Inf", RuntimeWarning, stacklevel=stacklevel + 1)

    def _overflows(self) -> bool:
        """The trial solve of preconditioners._base._overflows on the device."""
        D = self._U.D
        assert D is not None
        if not self.nB or not self._finite():
            return False
        limits = torch.finfo(D.dtype)
        maxexp = 128 if limits.max < 1e39 else 1024
        pivots = (1 / D.abs()).clamp(max=limits.max)
        shift = max(0, int(torch.frexp(pivots.max())[1]) - maxexp // 2)

        def overflows(rhs, shift):
            z = torch.ldexp(rhs, torch.tensor(-shift, device=self.device)).to(D.dtype)
            z = z[torch.argsort(self._last)[self._first]]    # from the order of U to that of L
            self._L.solve_(z)
            size = self._backward(z).abs()
            limit = float(np.ldexp(np.sqrt(limits.max), -shift))
            return not bool((size <= limit).all())

        if shift:
            small = pivots < float(np.ldexp(limits.tiny, shift))
            if bool(small.any()):
                # No common scale fits the largest and the smallest pivots.
                return (overflows(pivots.masked_fill(small, 0), shift)
                        or overflows(pivots.masked_fill(~small, 0), 0))
        return overflows(pivots, shift)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(n={self.n}, nB={self.nB}, nnz={self.nnz}, "
                f"levels={self.levels}, dtype={self.dtype}, device={self.device})")
