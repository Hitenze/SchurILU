from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_matrix, spmatrix
from scipy.sparse.csgraph import structural_rank
from scipy.sparse.linalg import spilu, splu

from schurilu._operators import permutation, scale_power2, superlu_solve
from schurilu.utils._helpers import _check_finite, ensure_csr
from schurilu._params import check_real
from schurilu.preconditioners._base import _magnitudes
from schurilu.reordering import ordering as _ordering


class SuperLUResult:

    def __init__(self, lu: Any, perm: npt.NDArray[np.int64], dtype: Any,
                 row_scale: Optional[npt.NDArray[np.float64]] = None) -> None:
        self.lu = lu
        self.perm = perm
        self.row_scale = row_scale
        self.n = int(perm.shape[0])
        self.dtype = np.dtype(dtype)

    def _solve_part(self, part, shift):
        """Solve for part * 2**shift. A smaller part prevents an overflow in the solution."""
        step = np.finfo(self.dtype).maxexp // 2
        x: Any = None
        done: Any = None
        for down in (0, step, 2 * step):
            y = superlu_solve(self.lu.solve, self.dtype, scale_power2(part, -down) if down else part)
            finite, y = np.isfinite(y), scale_power2(y, shift + down)
            x, done = (y, finite) if x is None else (np.where(done, x, y), done | finite)
            if done.all():
                break
        return x

    @property
    def nnz(self) -> int:
        return int(self.lu.L.nnz + self.lu.U.nnz)

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape (n,) or (n, k) with n={self.n}, got {b.shape}")
        if b.dtype.kind == "O":  # Python integers of any size and fractions
            b = b.astype(complex if any(np.iscomplexobj(v) for v in b.flat) else float)
        b = b[self.perm]
        if self.row_scale is None:
            y = superlu_solve(self.lu.solve, self.dtype, b)
        else:
            y, again = None, True
            scaled = _scale_ordinary_rhs(b, self.row_scale, self.dtype)
            if scaled is not None:
                y = superlu_solve(self.lu.solve, self.dtype, scaled)
                again = np.finfo(self.dtype).bits < 64 and not np.isfinite(y).all()
            if again:  # _solve_part leaves room for the substitution
                other = sum(self._solve_part(part, shift)
                            for part, shift in _scale_rhs(b, self.row_scale, self.dtype))
                y = other if y is None else np.where(np.isfinite(y), y, other)
        x = np.empty(y.shape, dtype=y.dtype)
        x[self.perm] = y
        return x

    def matvec(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def __matmul__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)


def _scale_ordinary_rhs(b, row_scale, dtype):
    """b with scaled rows in the precision of dtype, or None if entries leave its range.

    Most right-hand sides need no more, and this takes a fraction of the time of a solve.
    """
    limits = np.finfo(dtype)
    wide = np.result_type(b.dtype, np.float64)
    if not b.size or wide not in (np.float64, np.complex128):
        return None
    if not (b.dtype.kind == "c" or b.dtype == np.float64):
        b = b.astype(wide)
    b = np.ascontiguousarray(b)
    out = np.empty(b.shape, np.result_type(limits.dtype, np.complex64) if b.dtype.kind == "c" else limits.dtype)
    source, target = (x.view(x.real.dtype).reshape(len(b), -1) for x in (b, out))    # real and imaginary
    # Blocks that fit in the cache
    rows = max(1, 8192 // source.shape[1])
    size = np.empty((min(rows, len(b)), source.shape[1]), limits.dtype)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for i in range(0, len(b), rows):
            x, y = source[i:i+rows], target[i:i+rows]
            np.multiply(x, row_scale[i:i+rows, None], out=y, casting="unsafe")
            a = np.abs(y, out=size[:len(y)])
            if not a.max() < 2.**(limits.maxexp - 8):
                return None
            # Zeros may stay, other entries must not become too small.
            small = np.count_nonzero(a < 2. * limits.tiny)
            if small and small != x.size - np.count_nonzero(x):
                return None
    return out


def _scale_rhs(b, row_scale, dtype):
    """Parts of b with scaled rows, and the exponent of the power of two that divides each.

    There is one part and no such power if the scaled entries are in the range of dtype.
    Other columns are split by the size of the entries, so that no entry is lost.
    """
    b = b.astype(np.result_type(b.dtype, np.float64), copy=False)
    exponents = np.frexp(row_scale)[1] - 1
    if b.ndim == 2:
        exponents = exponents[:, None]
    limits = np.finfo(dtype)
    sizes = [np.where(v != 0, np.frexp(v)[1] + exponents, 0)
             for v in ((b.real, b.imag) if np.iscomplexobj(b) else (b,))]
    low, high = np.min(sizes, axis=(0, 1)), np.max(sizes, axis=(0, 1))
    split = (low <= limits.minexp) | (high > limits.maxexp - 8)
    if not split.any():
        yield scale_power2(b, exponents), 0
        return
    # Each part spans half of the range of dtype, around 1.
    width = limits.maxexp
    numbers = [np.where(split, (high - v) // width, 0) for v in sizes]
    for k in range(np.max(numbers) + 1):
        shift = np.where(split, high - k * width - width // 2, 0)
        part = [np.where(number == k, v, 0) for number, v in zip(numbers, (b.real, b.imag))]
        yield scale_power2(part[0] + 1j * part[1] if len(part) == 2 else part[0],
                           exponents - shift), shift


def _scale_rows(B):
    """Scale the rows of B by powers of two that bring their largest entries into [0.5, 1).

    Return the entries, the powers and whether B itself promises less fill: whether the diagonal
    entry is the largest in most of its columns, and in no fewer than after the scaling. Return None
    if the rows stay as they are: if their sizes differ by a factor of at most 10, as in SuperLU's
    dgssvx, or if entries would underflow.
    """
    # SuperLU returns zeros if the modulus of a complex entry exceeds the largest number.
    with np.errstate(over="ignore"):
        size = np.abs(B.data)
        half = np.isinf(size).any()
    if half:
        size = np.abs(B.data * .5)
    rows = np.zeros(B.shape[0], dtype=size.dtype)
    np.maximum.at(rows, B.indices, size)
    if not np.isfinite(rows).all() or (not half and rows.min() >= 0.1 * rows.max()):
        return None
    diagonal = np.abs(B.diagonal() * .5 if half else B.diagonal())
    plain = np.count_nonzero(diagonal >= np.maximum.reduceat(size, B.indptr[:-1]))
    scaled = _scaled(B, size, -np.frexp(rows)[1], half)
    if scaled is None:
        return None
    ratio = size / rows[B.indices]
    after = np.count_nonzero(diagonal / rows >= np.maximum.reduceat(ratio, B.indptr[:-1]))
    return (*scaled, not half and plain >= after and 2 * plain > B.shape[0])


def _scaled(B, size, exponents, half=False):
    """The entries of B with scaled rows and the scale, or None if entries underflow."""
    exponents = np.clip(exponents, -1022, 1022)
    if np.any(np.ldexp(size, exponents[B.indices]) < np.finfo(size.dtype).tiny):
        return None
    exponents -= half
    return (scale_power2(B.data, exponents[B.indices]).astype(B.dtype, copy=False),
            np.ldexp(1.0, exponents))


def _balance_rows(B):
    """Scale the rows of B like _scale_rows, by Ruiz's iteration on rows and columns."""
    size = np.abs(B.data)
    now = np.frexp(size)[1].astype(float)
    row, columns = np.zeros(B.shape[0]), np.diff(B.indptr)
    for _ in range(10):
        r = np.full(B.shape[0], -np.inf)
        np.maximum.at(r, B.indices, now)
        c = np.maximum.reduceat(now, B.indptr[:-1])
        row -= r / 2
        now -= r[B.indices] / 2 + np.repeat(c / 2, columns)
    return _scaled(B, size, np.rint(row).astype(np.int32))


def _trial_error(lu, B, sizes):
    """Componentwise backward error of solves for x with entries of the given sizes.

    Also return by how much the solutions exceed these sizes.
    """
    size = abs(B)
    with np.errstate(all="ignore"):
        x = np.asarray(sizes, dtype=size.dtype).T
        b = (size @ x) * np.random.default_rng(0).uniform(.5, 1.5, x.shape)
        x = lu.solve(b.astype(B.dtype))
        error = np.max(abs(B @ x - b) / (size @ abs(x) + b))
        growth = np.min(np.max(abs(x).T / sizes, axis=1))
    return (error if error == error else np.inf), growth


def _factor(B, perm, scale, **opts):
    """Complete LU. Scaling rows of uneven size usually gives better pivots, but not always."""
    dtype, n = B.dtype, B.shape[0]
    scaled = _scale_rows(B) if scale and n else None
    if scaled is None:
        return SuperLUResult(splu(B, permc_spec="NATURAL", **opts), perm, dtype)
    data, row_scale, plain_first = scaled
    # One unknown in large units would hide the errors in others. The units can be those of all
    # columns, before and after the scaling.
    with np.errstate(all="ignore"):
        sizes = [np.ones(n), *(1 / np.maximum.reduceat(np.abs(entries), B.indptr[:-1])
                               for entries in (data, B.data))]
    eps = np.finfo(dtype).eps
    limit = min(10 * max(n, 10) * eps, eps**.5)
    factors: Dict[str, Any] = {}
    failures: Dict[str, Exception] = {}

    def good(name):
        """Factor with these scales and look at the error."""
        entries, r, options = B.data, None, opts
        if name == "scaled":
            # A threshold below 1 keeps more pivots on the diagonal. The largest entries of the
            # scaled rows differ by a factor of up to 2.
            entries, r, options = data, row_scale, {"diag_pivot_thresh": .5, **opts}
        elif name == "balanced":
            entries, r = _balance_rows(B) or (data, row_scale)
        C = csc_matrix((entries, B.indices, B.indptr), shape=B.shape)
        try:
            lu = splu(C, permc_spec="NATURAL", **options)
        except (RuntimeError, MemoryError) as exc:
            failures[name] = exc
            return False
        factors[name] = *_trial_error(lu, C, sizes), lu, r
        return factors[name][0] <= limit

    order = ["plain", "balanced", "scaled"] if plain_first else ["scaled", "balanced", "plain"]
    name = next(filter(good, order), None)
    if name is None:
        if not factors:
            raise failures[order[0]]
        name = min(factors, key=lambda name: factors[name][0])
    elif name == "plain" and plain_first:
        # Pivots off the diagonal can fill the factors. Others may not.
        lu = factors[name][2]
        if lu.nnz > 4 * B.nnz and np.any(lu.perm_r != np.arange(n)) and good("scaled"):
            name = min(factors, key=lambda name: factors[name][2].nnz)
    error, growth, lu, r = factors[name]
    if not growth < 1e-3 / eps:
        # A singular matrix can have a rounding error for a zero pivot, with or without the scales.
        for other in ("scaled", "plain"):
            if other not in factors and other not in failures:
                good(other)
        for exc in failures.values():
            if isinstance(exc, RuntimeError):
                raise exc
    if eps**.5 < error < np.inf:  # a trial overflows with entries near the largest number
        warnings.warn(f"superlu: the factors are inaccurate, a trial solve has relative backward "
                      f"error {error:.2g}", RuntimeWarning, stacklevel=3)
    return SuperLUResult(lu, perm, dtype, r)


def superlu(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Optional[float] = 1e-4,
    fill_factor: float = 20.0,
    ordering: str = "nd",
    perm: Optional[npt.ArrayLike] = None,
    diag_pivot_thresh: Optional[float] = None,
    *,
    scale: bool = True,
    check_finite: bool = True,
) -> SuperLUResult:
    """Factor a permuted matrix with SuperLU. Set droptol to zero for full LU.

    With scale=True, full LU scales the rows of A first if their sizes differ much. A trial solve
    then checks the factors. If it fails, try another scaling and none, and keep the best factors.
    """
    if getattr(A, "tensors", False) is True:
        device = getattr(A, "device", "a GPU")
        raise TypeError(f"superlu: expected a matrix on the CPU, got one on {device}")
    if not isinstance(scale, (bool, np.bool_)):
        raise TypeError("scale must be a boolean")
    A = ensure_csr(A, finite=check_finite)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    if perm is not None:
        p = permutation(perm, n, "perm")
    elif str(ordering).lower() == "natural":
        p = np.arange(n, dtype=np.int64)
    else:
        p = _ordering.reorder(A, ordering)
    dtype = np.result_type(A.dtype, np.float64) if A.dtype.kind not in "fc" else A.dtype
    if dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        dtype = np.complex128 if A.dtype.kind == "c" else np.float64
    B = A[p][:, p].tocsc().astype(dtype)
    if droptol is not None:
        droptol = check_real(droptol, "droptol")
    fill_factor = check_real(fill_factor, "fill_factor", minimum=1.0)
    if n:
        B = B.copy()
        B.sum_duplicates()
        B.eliminate_zeros()
        if check_finite:
            _check_finite(B.data, dtype)
        if np.any(np.diff(B.indptr) == 0) or np.bincount(B.indices, minlength=n).min() == 0:
            raise RuntimeError("Factor is exactly singular (empty row or column)")
        if np.any(B.diagonal() == 0) and structural_rank(B) < n:
            raise RuntimeError("Factor is exactly singular (structural rank deficient)")
    opts = {}
    if diag_pivot_thresh is not None:
        opts["diag_pivot_thresh"] = check_real(diag_pivot_thresh, "diag_pivot_thresh")
    if droptol is None or droptol == 0:
        return _factor(B, p, scale, **opts)
    lu = spilu(B, drop_tol=float(droptol), fill_factor=float(fill_factor), permc_spec="NATURAL", **opts)
    return SuperLUResult(lu, p, dtype)
