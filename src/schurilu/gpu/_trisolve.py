"""Triangular solves on a torch device, one level of independent rows at a time.

torch.triangular_solve also takes CSR matrices, but repeats the analysis of cuSPARSE in every
call. Here the levels are found once.
"""
from __future__ import annotations

import warnings
from bisect import bisect_left
from typing import NamedTuple, Optional

import numpy as np

from ._csr import TORCH_DTYPES, Csr, GpuFactor, apply, full_precision, pointers, rows_of, settle, torch

# Consecutive small levels with at most this many rows together become one dense block.
_DENSE_ROWS = 256
# Inverses with larger entries get a refinement step.
_LARGE_INVERSE = 10.
# Larger right-hand sides, relative to the largest number, are scaled down for dense blocks.
_ROOM = 2.**-20


def levels(ptr, col, lower=True) -> np.ndarray:
    """The level of each row of a strictly triangular pattern: one more than those it needs."""
    from schurilu.parallel import _runtime

    return _runtime.levels(np.asarray(ptr, dtype=np.int64), np.asarray(col, dtype=np.int64), len(ptr) - 1, lower)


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


def _magnitude(val: torch.Tensor) -> torch.Tensor:
    """The larger part of each number, since the magnitude of a finite complex one can overflow."""
    return torch.view_as_real(val).abs().amax(-1) if val.is_complex() else val.abs()


def _column(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return v if x.ndim == 1 else v[:, None]


class _Plan:
    """The steps of a solve in one dtype.

    With pivots, x = D (b - U x) is solved for y = x / C, where C holds D rounded up to powers
    of 2: y = (D / C) (b - (U C) y). So y is no larger than b - U x and overflows no earlier. If
    C or U C is out of range, the levels are solved one by one and scaled by D.
    """

    def __init__(self, A: Csr, D: Optional[torch.Tensor], scale: torch.Tensor, level_ptr) -> None:
        self.before = self.after = self.pivots = None
        rows, cols = rows_of(A.ptr, A.nnz), A.col.to(torch.int64)
        if D is not None:
            size = _magnitude(D)
            C = torch.where(torch.isfinite(size) & (size > 0), size, .25)
            limits = torch.finfo(size.dtype)
            tiny = limits.tiny
            # The magnitude of a complex number is up to sqrt(2) times its larger part.
            exponent = torch.frexp(C.clamp(min=tiny))[1] + int(D.is_complex())
            fits = torch.isfinite(size) & (C < limits.max / 4)
            C = torch.ldexp(torch.ones_like(C), torch.where(fits, exponent, 0))
            before = D / C
            val = A.val * C[cols] * before[rows]
            size = _magnitude(val)
            fits = torch.stack((fits.all(), (torch.isfinite(size) & (size >= tiny) | (A.val == 0)).all()))
            if bool(fits.all()):
                self.before, self.after = before, C
                A = Csr(A.ptr, A.col, val, A.shape)
            else:
                self.pivots = D
        blocks = _merge(level_ptr, 0) if self.pivots is not None else _blocks(level_ptr, A.nnz)
        inverses: dict[int, tuple] = {}
        if any(b.dense for b in blocks):
            blocks, inverses = self._invert(A, rows, cols, blocks, scale, self.after, level_ptr)
            inside, _ = _inside(rows, cols, blocks)
            rest = ~inside
            A = Csr(pointers(rows[rest], A.shape[0]), cols[rest], A.val[rest], A.shape)
        self.blocks = blocks
        self.steps = []
        ends = A.ptr[torch.tensor([0] + [b.last for b in blocks], device=A.ptr.device)].tolist()
        for (a, b, dense), e0, e1 in zip(blocks, ends, ends[1:]):
            M = None
            if e1 > e0:    # the columns are those of earlier blocks
                M = torch.sparse_csr_tensor(A.ptr[a:b + 1] - e0, A.col[e0:e1], A.val[e0:e1],
                                            size=(b - a, a), device=A.val.device,
                                            check_invariants=False)
            if M is not None or dense or self.pivots is not None:
                self.steps.append((a, b, M, inverses.get(a)))
        self.dense = bool(inverses)

    @staticmethod
    def _invert(A, rows, cols, blocks, scale, C, level_ptr):
        """The inverses of the dense blocks, but for inaccurate ones, whose levels are restored."""
        inside, starts = _inside(rows, cols, blocks)
        rows, cols, val = rows[inside], cols[inside], A.val[inside]
        ends = torch.searchsorted(rows, starts).tolist()
        tiny = torch.finfo(val.dtype).tiny
        entry = _magnitude(val)
        entry = torch.where(entry > 0, entry, 1).clamp(max=1)
        smallest = torch.stack([entry[e0:e1].min() if e1 > e0 else entry.new_ones(())
                                for e0, e1 in zip(ends, ends[1:])]).tolist()
        inverses, sizes = {}, []
        for (a, b, dense), e0, e1, least in zip(blocks, ends, ends[1:], smallest):
            if dense:
                one = torch.eye(b - a, dtype=val.dtype, device=val.device)
                T = one.clone()
                i, j = rows[e0:e1] - a, cols[e0:e1] - a
                T[i, j] = val[e0:e1]
                V = torch.linalg.solve_triangular(T, one, upper=False, unitriangular=True)
                inverses[a] = (T, V)
                size, s = V.abs().double(), scale[a:b]
                lost = size.new_zeros(())
                steps = bisect_left(level_ptr, b) - bisect_left(level_ptr, a) - 1
                if not least**steps >= tiny:
                    # A product of small entries can underflow. The solution can still depend on it.
                    paths = torch.eye(b - a, dtype=torch.float64, device=val.device)
                    paths[i, j] = -(val[e0:e1] != 0).double()
                    paths = torch.linalg.solve_triangular(paths, one.real.double(), upper=False,
                                                          unitriangular=True)
                    lost = ((paths > 0) & (size < tiny)).any().double()
                largest = size.max()
                if C is not None:    # the inverse for the unknowns x
                    c = C[a:b].double()
                    largest = torch.maximum(largest, (size * c[:, None] / c).max())
                # Badly scaled unknowns alone do no harm.
                sizes.append(torch.stack((largest, (size / s[:, None] * s).max(), lost)))
        # Refinement makes up for the rounding of an inverse unless that is too inaccurate, and
        # for entries that underflow.
        limit = torch.finfo(val.dtype).eps ** -.5
        kept: dict[int, tuple] = {}
        for (first, (T, V)), (largest, scaled, lost) in zip(inverses.items(), torch.stack(sizes).tolist()):
            if largest <= _LARGE_INVERSE and not lost:
                kept[first] = (None, V)
            elif scaled <= limit:
                kept[first] = (T, V)
        return _split(blocks, level_ptr, inverses.keys() - kept.keys()), kept


def _inside(rows, cols, blocks):
    """A mask of the entries in dense diagonal blocks, and where the blocks start."""
    starts = torch.tensor([b.first for b in blocks] + [blocks[-1].last], device=rows.device)
    dense = torch.tensor([b.dense for b in blocks], device=rows.device)
    block = torch.searchsorted(starts, rows, right=True) - 1
    return dense[block] & (cols >= starts[block]), starts


class Triangle:
    """The factor I + A or, with reciprocal pivots D, inv(D) + A, for a strictly lower triangular A.

    The levels are contiguous ranges of rows. `scale` estimates the sizes of the right-hand
    side for D, or of the unknowns without, up to a common factor. `dtype` is that of the
    factors if A holds its values in a wider one.
    """

    def __init__(self, A: Csr, level_ptr, scale: Optional[torch.Tensor] = None,
                 D: Optional[torch.Tensor] = None, dtype: Optional[torch.dtype] = None) -> None:
        self.n = A.shape[0]
        self.nnz = A.nnz
        self.largest = _magnitude(A.val).max() if A.nnz else A.val.real.new_zeros(())
        self._level_ptr = [int(v) for v in level_ptr]
        self._factors: Optional[tuple] = (A, D, scale)
        self._plans: dict[torch.dtype, _Plan] = {}
        dtype = dtype or A.val.dtype
        self.blocks = self._plan(dtype).blocks
        if dtype in (torch.float64, torch.complex128):
            self._factors = None    # there is no wider dtype

    def _plan(self, dtype) -> _Plan:
        if dtype not in self._plans:
            assert self._factors is not None
            A, D, scale = self._factors
            scale = A.val.new_ones(self.n).real if scale is None else scale
            A = Csr(A.ptr, A.col, A.val.to(dtype), A.shape)
            plan = _Plan(A, None if D is None else D.to(dtype), scale.double(), self._level_ptr)
            settle(A.val.device)    # before other threads can see the plan
            self._plans[dtype] = plan
        return self._plans[dtype]

    def solve_(self, x: torch.Tensor) -> None:
        """Overwrite (n,) or (n, k) by the solution."""
        if not x.numel():
            return
        plan = self._plan(x.dtype)
        if plan.before is not None:
            x *= _column(plan.before, x)
        room = None
        if plan.dense:
            # The products with an inverse can overflow midway where the solution does not.
            large = x.abs().amax(0) > _ROOM * torch.finfo(x.dtype).max    # for each column
            room = torch.where(large, _ROOM, 1.).to(x.real.dtype)
            x *= room
        for a, b, M, inverse in plan.steps:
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
            if plan.pivots is not None:
                part *= _column(plan.pivots[a:b], x)
        if room is not None:
            x /= room
        if plan.after is not None:
            x *= _column(plan.after, x)


class LU(GpuFactor):
    """Incomplete factors of the leading nB rows and columns, solved by levels.

    `first` holds the rows of A in the order of L, `last` the unknowns in the order in which U
    is solved, and `middle` leads from the first order to the second. The rows of U and F and
    the reciprocal pivots D have the order of `last`, and E has the columns of L. `S` is the
    Schur complement if nB < n.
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
            with full_precision(self.device):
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
