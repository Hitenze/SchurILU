"""Triangular solves on a torch device, one level of independent rows at a time.

torch.triangular_solve also takes CSR matrices, but repeats the analysis of cuSPARSE in every
call. Here the levels are found once.
"""
from __future__ import annotations

import warnings
from bisect import bisect_left
from typing import NamedTuple, Optional

import numpy as np

from ._csr import TORCH_DTYPES, Csr, GpuFactor, apply, pointers, rows_of, settle, torch

# Consecutive small levels with at most this many rows together become one dense block.
_DENSE_ROWS = 256
# Inverses with larger entries get a refinement step.
_LARGE_INVERSE = 10.


def levels(ptr, col) -> np.ndarray:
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


def _split(blocks, level_ptr, rejected) -> list[Block]:
    """Replace the rejected blocks by their levels."""
    out = []
    for block in blocks:
        if block.first in rejected:
            i, j = bisect_left(level_ptr, block.first), bisect_left(level_ptr, block.last)
            out += [Block(a, b, False) for a, b in zip(level_ptr[i:j], level_ptr[i + 1:j + 1])]
        else:
            out.append(block)
    return out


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
    """A unit lower triangular factor whose levels are contiguous ranges of rows.

    `scale` estimates the sizes of the unknowns, up to a common factor.
    """

    def __init__(self, A: Csr, level_ptr, scale: Optional[torch.Tensor] = None) -> None:
        self.n = A.shape[0]
        self.nnz = A.nnz
        # The magnitude of a finite complex number can overflow, so take its parts.
        size = torch.view_as_real(A.val) if A.val.is_complex() else A.val
        self.largest = size.abs().max() if A.nnz else size.new_zeros(())
        level_ptr = [int(v) for v in level_ptr]
        self.blocks = _blocks(level_ptr, A.nnz)
        self._inverses: dict[int, tuple] = {}    # first row: (block or None, its inverse)
        if any(b.dense for b in self.blocks):
            inverses = self._invert(A)
            sizes = []
            for first, (_, V) in inverses.items():
                size = V.abs()
                largest = size.max()
                if scale is not None:    # badly scaled unknowns alone do no harm
                    s = scale[first:first + len(V)]
                    size = size / s[:, None] * s
                sizes.append(torch.stack((largest, size.max())))
            # Refinement makes up for the rounding of an inverse unless that is too inaccurate.
            limit = torch.finfo(A.val.dtype).eps ** -.5
            kept = {}
            for (first, (T, V)), (largest, scaled) in zip(inverses.items(), torch.stack(sizes).tolist()):
                if largest <= _LARGE_INVERSE:
                    kept[first] = (None, V)
                elif scaled <= limit:
                    kept[first] = (T, V)
            self.blocks = _split(self.blocks, level_ptr, inverses.keys() - kept.keys())
            self._inverses = kept
            A = self._outside(A)
        self.coupling = A
        ends = torch.tensor([0] + [b.last for b in self.blocks], device=A.ptr.device)
        self._entries = A.ptr[ends].tolist()
        self._plans: dict[torch.dtype, list] = {}

    def _inside(self, A: Csr):
        """The rows and columns of A, and a mask of the entries in dense diagonal blocks."""
        rows, cols = rows_of(A.ptr, A.nnz), A.col.to(torch.int64)
        starts = torch.tensor([b.first for b in self.blocks] + [self.n], device=rows.device)
        dense = torch.tensor([b.dense for b in self.blocks], device=rows.device)
        block = torch.searchsorted(starts, rows, right=True) - 1
        return rows, cols, dense[block] & (cols >= starts[block]), starts

    def _invert(self, A: Csr) -> dict[int, tuple]:
        rows, cols, inside, starts = self._inside(A)
        rows, cols, val = rows[inside], cols[inside], A.val[inside]
        ends = torch.searchsorted(rows, starts).tolist()
        inverses = {}
        for (a, b, dense), e0, e1 in zip(self.blocks, ends, ends[1:]):
            if dense:
                one = torch.eye(b - a, dtype=val.dtype, device=val.device)
                T = one.clone()
                T[rows[e0:e1] - a, cols[e0:e1] - a] = val[e0:e1]
                V = torch.linalg.solve_triangular(T, one, upper=False, unitriangular=True)
                inverses[a] = (T, V)
        return inverses

    def _outside(self, A: Csr) -> Csr:
        rows, cols, inside, _ = self._inside(A)
        rest = ~inside
        return Csr(pointers(rows[rest], self.n), cols[rest], A.val[rest], A.shape)

    def _plan(self, dtype):
        if dtype not in self._plans:
            A = self.coupling
            val = A.val.to(dtype)
            plan = []
            for (a, b, dense), e0, e1 in zip(self.blocks, self._entries, self._entries[1:]):
                M = None
                if e1 > e0:    # the columns are those of earlier blocks
                    M = torch.sparse_csr_tensor(A.ptr[a:b + 1] - e0, A.col[e0:e1], val[e0:e1],
                                                size=(b - a, a), device=val.device,
                                                check_invariants=False)
                inverse = None
                if dense:
                    T, V = self._inverses[a]
                    inverse = (None if T is None else T.to(dtype), V.to(dtype))
                if M is not None or dense:
                    plan.append((a, b, M, inverse))
            settle(val.device)
            self._plans[dtype] = plan
        return self._plans[dtype]

    def solve_(self, x: torch.Tensor) -> None:
        """Overwrite (n,) or (n, k) by the solution."""
        for a, b, M, inverse in self._plan(x.dtype):
            part = x[a:b]
            if M is not None:
                if x.ndim == 1:
                    part.addmv_(M, x[:a], alpha=-1)
                else:
                    part.addmm_(M, x[:a], alpha=-1)
            if inverse is not None:
                T, V = inverse
                y = V @ part
                if T is not None:
                    y += V @ (part - T @ y)
                part.copy_(y)


class LU(GpuFactor):
    """Incomplete factors of the leading nB rows and columns, solved by levels.

    `first` holds the rows of A in the order of L, `last` the unknowns in the order in which U
    is solved, and `middle` leads from the first order to the second. The rows of U and of F
    are multiplied by D, the reciprocal pivots. All three have the order of `last`, and E has
    the columns of L. `S` is the Schur complement if nB < n.
    """

    def __init__(self, n, nB, L: Triangle, U: Triangle, D: torch.Tensor, first, last, middle,
                 E: Optional[Csr] = None, F: Optional[Csr] = None, S: Optional[Csr] = None) -> None:
        super().__init__(n, D.dtype, D.device)
        self.nB = nB
        self._L, self._U, self._D = L, U, D
        self._first, self._middle, self._last = first, middle, last
        self._E, self._F, self._S = E, F, S
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1
        settle(self.device)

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

    def _backward(self, z, y=None):
        z = z[self._middle]
        D = self._D.to(z.dtype)
        z *= D if z.ndim == 1 else D[:, None]
        if y is not None:
            z -= self._F @ y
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

    def _down(self, x):
        z = self._forward(x)
        return z, x[self.nB:] - self._E @ z

    def _up(self, z, y):
        return torch.cat((self._backward(z, y), y))

    def eliminate(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (w, g), where g = b_C - E inv(B) b_B is the right-hand side for S."""
        x = self._apply(lambda x: torch.cat(self._down(x)), b, "b")
        return x[:self.nB], x[self.nB:]

    def back_substitute(self, w, y) -> torch.Tensor:
        """Return [inv(B) (b_B - F y); y] for the w from eliminate(b)."""
        if w.shape[:1] != (self.nB,):
            raise ValueError(f"w must have {self.nB} rows, got shape {tuple(w.shape)}")
        return self._apply(lambda x: self._up(x[:self.nB], x[self.nB:]), torch.cat((w, y)), "[w; y]")

    def _finite(self) -> bool:
        parts = [self._D, self._L.largest, self._U.largest]
        parts += [M.val for M in (self._E, self._F) if M is not None]
        return bool(torch.stack([torch.isfinite(v).all() for v in parts]).all())

    def _warn_nonfinite(self, stacklevel) -> None:
        if not self._finite():
            warnings.warn("ILU factors contain NaN or Inf", RuntimeWarning, stacklevel=stacklevel + 1)

    def _overflows(self) -> bool:
        """The trial solve of preconditioners._base._overflows on the device."""
        D = self._D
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
