"""Vector operations for iterations that run on MPI ranks and on PyTorch devices.

A vector object works on the local rows of (n, k) blocks and of single vectors. Only sums
and maxima cross the ranks, as small float64 arrays in host memory, so every rank sees the
same numbers and takes the same decisions.
"""

from __future__ import annotations

import sys
from functools import partial
from typing import Any, List, Optional

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu._operators import action, belongs, own_action, own_method, scale_power2, takes_blocks

from ._block_fgmres import DEFLATION
from ._common import _scaled_matrix, add_scaled, block_guess, block_rhs, iteration_limit, tolerances

# Rounding, overflow or underflow can occur on some ranks only. With NumPy set
# to raise on them, those ranks would leave the others waiting in a reduction.
quiet = np.errstate(all="ignore")


def torch_module(A, b=None) -> Any:
    """PyTorch if A works on tensors, otherwise None.

    A tensor does, and a matrix with a true attribute `tensors` or, for distributed rows, with
    a `device`. A plain function does if b is on a GPU. All other matrices take NumPy arrays,
    also for a CPU tensor b.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    if (isinstance(A, torch.Tensor) or getattr(A, "tensors", False) is True
            or layout_of(A) is not None and getattr(A, "device", None) is not None
            or isinstance(b, torch.Tensor) and b.device.type != "cpu"):
        return torch
    return None


def limit_shift(peak, n, dtype):
    """Power of two that brings entries below 2**peak away from the limits of dtype."""
    limits = np.finfo(dtype)
    if peak <= limits.minexp // 2:
        return peak
    return max(0, peak + 2 * int(n).bit_length() + 2 - limits.maxexp)


def layout_of(A) -> Any:
    """The RowLayout of a distributed matrix, otherwise None. Does not import MPI."""
    module = sys.modules.get("schurilu.distributed._layout")
    rows = getattr(A, "layout", None)
    return rows if module is not None and isinstance(rows, module.RowLayout) else None


def rows_within(op) -> Any:
    """The RowLayout of op, or of a distributed operator that op applies. Otherwise None.

    It can be the owner of a method or inside functools.partial, mixed or the operators of
    SciPy, also several of them. What a function or an object of the user calls is not known.
    """
    left = [op]
    for _ in range(1000):    # an object can hold itself
        if not left:
            break
        op = left.pop()
        rows = layout_of(op)
        if rows is not None:
            return rows
        owner = getattr(op, "__self__", None)
        if isinstance(op, (tuple, list)):
            left.extend(op)
        elif isinstance(op, partial):
            left.append(op.func)
        elif _wrapper(op):
            left.extend(vars(op).values())
        elif owner is not None:
            if layout_of(owner) is not None or _wrapper(owner):
                left.append(owner)
        else:
            for name in ("solve", "matvec", "matmat"):
                try:
                    left.append(getattr(op, name))
                except Exception:    # not there, or a property that raises
                    pass
    return None


def _wrapper(op):
    """Whether op applies what it holds: an operator of SciPy, or mixed."""
    module = type(op).__module__
    return isinstance(op, LinearOperator) and module.startswith("scipy.") or module == "schurilu.mixed"


def require_serial(advice, **operators):
    """Reject operators with rows on several processes, on all of them before any communicates.

    A process with all rows would pass every other check of a serial method and then wait in a
    product for the others.
    """
    for name, op in operators.items():
        rows = rows_within(op)
        if rows is not None and rows.size > 1:
            raise TypeError(f"{name} is distributed over {rows.size} processes, {advice}")


class OneProcess:
    """The part of RowLayout that the iterations use, for vectors that are not distributed."""

    rank, size, start = 0, 1, 0
    comm = None

    def __init__(self, n):
        self.n = self.nloc = n

    def checked(self, stage, func, *args, **kwargs):
        return func(*args, **kwargs)

    def agree(self, error, stage=""):
        if error is not None:
            raise error

    def require_same(self, value, name="options"):
        pass


class _Sums:
    """Reductions of the local numbers that a kind of vector supplies."""

    device: Any = None
    take: Any
    largest: Any
    squares: Any
    products: Any
    finite: Any
    dtype_of: Any

    def __init__(self, rows):
        self.rows = rows
        self.error: Optional[BaseException] = None

    # Collectives

    def reduce(self, buf, maximum=False):
        # The drivers derive all shapes from global numbers. These buffers always match.
        if self.rows.size > 1:
            from mpi4py import MPI

            self.rows.comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.MAX if maximum else MPI.SUM)
        return buf

    def attempt(self, func, *args, default=None):
        """Do work that can fail on some ranks. After a failure return default and go on.

        The next collective call of this object raises the first exception on all ranks. Until
        then the numbers do not matter, but the shapes do: a function that communicates still
        has to be called. A default must not need new memory, so it is a view of other data.
        """
        if self.rows.comm is None:
            return func(*args)
        from schurilu.distributed._layout import attempted

        value, error = attempted(self.rows.comm, func, *args)
        if error is None:
            return value
        if self.error is None:
            self.error = error
        return default

    def checked(self, stage, func, *args):
        """Like RowLayout.checked, and raise earlier failures too."""
        if self.rows.comm is None:
            return func(*args)
        value = self.attempt(func, *args)
        error, self.error = self.error, None
        self.rows.agree(error, stage)
        return value

    def sums(self, stage, size, func, *args, maximum=False):
        """Add up the numbers that func returns on each rank, after a check for errors.

        One reduction carries the numbers and the count of ranks where this or earlier
        local work failed.
        """
        values = self.attempt(func, *args)
        buf = np.zeros(size + 1)
        if self.error is not None:
            buf[-1] = 1.
        else:
            buf[:-1] = values
        buf = self.reduce(buf, maximum)
        if buf[-1]:
            error, self.error = self.error, None
            self.rows.agree(error, stage)
        return buf[:-1]

    @staticmethod
    def assign(B, column, values):
        B[:, column] = values

    def pick(self, B, columns):
        """Copy of some columns, after a failure a view of as many others."""
        columns = np.asarray(columns)
        number = np.count_nonzero(columns) if columns.dtype == bool else len(columns)
        return self.attempt(self.take, B, columns, default=B[:, :number])

    def exponents(self, size, largest):
        """Binary exponents of the global maxima of the numbers that largest returns."""
        def local():
            values = largest()
            return np.where(np.isnan(values), np.inf, values)    # MPI.MAX can drop NaN

        return np.frexp(self.sums("vector scale", size, local, maximum=True))[1]

    @quiet
    def powers(self, B):
        """Exponents e with largest components in [2**(e-1), 2**e), per column."""
        return self.exponents(B.shape[1], lambda: self.largest(B))

    @quiet
    def square_norms(self, B, candidate=None):
        def local():
            squares = self.squares(B)
            if candidate is not None:
                # Share the validity decision with the residual reduction. No
                # process commits a trial solution that overflowed on another rank.
                squares[~np.isfinite(squares) | ~self.finite(candidate)] = np.inf
            return squares

        return self.sums("norms", B.shape[1], local)

    @quiet
    def energy(self, U, V):
        """Return the positive Hermitian column products and a validity mask."""
        k = U.shape[1]
        if np.dtype(self.dtype_of(U)).kind == "c":
            def local():
                dot, scale = self.products(U, V)
                return np.concatenate([dot.real, dot.imag, scale])

            real, imag, scale = self.sums("inner products", 3 * k, local).reshape(3, k)
            # The rounding of A p has a complex part that can exceed any small
            # multiple of p* A p for an ill-conditioned A.
            eps = np.finfo(self.dtype_of(U)).eps
            valid = np.abs(imag) <= np.maximum(.5 * real, 256 * eps * scale)
        else:
            real = self.sums("inner products", k, lambda: self.products(U, V)[0])
            valid = np.ones(k, dtype=bool)
        return real, valid & np.isfinite(real) & (real > 0.)


class Vectors(_Sums):
    """Operations on local rows of NumPy arrays."""

    # Inputs

    def rhs(self, b):
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(b, torch.Tensor) and b.device.type != "cpu":
            raise TypeError(f"b is on {b.device}, but A takes NumPy arrays")
        return block_rhs(b)

    guess = staticmethod(block_guess)

    @staticmethod
    def start(x0, B):
        return np.array(x0, dtype=B.dtype).reshape(B.shape)

    @staticmethod
    def dtype_of(x) -> Any:
        return np.dtype(x.dtype)

    # Blocks (n, k)

    cast = staticmethod(lambda B, dtype: B.astype(dtype, copy=False))
    copy = staticmethod(lambda B: B.copy())
    zeros_like = staticmethod(np.zeros_like)

    @staticmethod
    def take(B, columns):
        return B[:, columns]

    @staticmethod
    def put(B, columns, values):
        B[:, columns] = values

    @staticmethod
    def stack(columns):
        return np.column_stack(columns)

    @staticmethod
    def columns(B):
        """Contiguous columns, which the caller may overwrite."""
        return [B[:, 0]] if B.shape[1] == 1 else list(np.array(B.T, order="C"))

    @staticmethod
    def factors(values, B):
        """One number per column, to multiply B with."""
        return values.astype(B.dtype)

    @staticmethod
    def update(X, columns, P, alpha, exponents):
        """X[:, columns] += P[:, columns] * alpha * 2**exponents, with alpha from factors."""
        for j, col in enumerate(columns):
            X[:, col] = add_scaled(X[:, col], P[:, col] * alpha[j], exponents[j])

    # All ranks use the global column maximum. A small local component may
    # round to zero in this scale, even with fully representable inputs.
    scale = staticmethod(quiet(scale_power2))
    add_scaled = staticmethod(add_scaled)

    @staticmethod
    def largest(B):
        largest = np.max(np.abs(B.real), axis=0, initial=0.)
        if np.iscomplexobj(B):
            largest = np.maximum(largest, np.max(np.abs(B.imag), axis=0, initial=0.))
        return largest

    @staticmethod
    def finite(B):
        return np.isfinite(B).all(axis=0)

    @staticmethod
    def squares(B):
        b = B.astype(np.result_type(B, np.float64), copy=False)
        return np.einsum("ij,ij->j", b.conj(), b).real

    @staticmethod
    def products(U, V):
        """Column products U* V and, for complex columns, |U|* |V|."""
        u = U.astype(np.result_type(U, np.float64), copy=False)
        v = V.astype(np.result_type(V, np.float64), copy=False)
        dot = np.einsum("ij,ij->j", u.conj(), v)
        return dot, np.sum(np.abs(u) * np.abs(v), axis=0) if np.iscomplexobj(dot) else None

    # Vectors (n,) and bases (m, n) of them

    @staticmethod
    def basis(m, n, dtype):
        return np.empty((m, n), dtype)

    @staticmethod
    def dots(V, w):
        """Products of w with the rows of V, conjugated."""
        return (V @ w.conj()).conj() if np.iscomplexobj(w) else V @ w

    @staticmethod
    def square(w):
        w = w.astype(np.result_type(w, np.float64), copy=False)
        return np.vdot(w, w).real

    @staticmethod
    def combine(h, V):
        """Sum of h[i] * V[i]."""
        return h.astype(V.dtype) @ V

    def subtract(self, w, h, V):
        """w -= combine(h, V) in place."""
        w -= self.combine(h, V)

    @staticmethod
    def host(parts: List[Any]) -> np.ndarray:
        """Numbers from dots and square as one float64 array, complex ones as pairs."""
        return np.concatenate([np.atleast_1d(p).astype(np.result_type(p, np.float64))
                               .view(np.float64) for p in parts])


class TorchVectors(_Sums):
    """The same operations on tensors of one device. Scalars go through host memory."""

    def __init__(self, rows, torch, device):
        super().__init__(rows)
        self.torch = torch
        self.device = torch.empty(0, device=device).device
        if self.device.type == "mps":
            raise NotImplementedError("MPS devices have no double precision, which the sums need")
        names = ("float32", "float64", "complex64", "complex128")
        self.kinds = {np.dtype(name): getattr(torch, name) for name in names}

    # Inputs

    def _tensor(self, x, name):
        torch = self.torch
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch tensor on {self.device}, "
                            f"got {type(x).__name__}")
        if x.device != self.device:
            raise ValueError(f"{name} must be on {self.device}, got {x.device}")
        if x.layout != torch.strided:
            raise TypeError(f"{name} must be a dense tensor")
        if x.requires_grad:
            raise ValueError(f"autograd is unsupported; pass a detached {name}")
        return x

    def rhs(self, b):
        b = self._tensor(b, "b")
        if b.ndim not in (1, 2):
            raise ValueError(f"b must have shape (n,) or (n, k), got {tuple(b.shape)}")
        if b.ndim == 2 and b.shape[1] == 1:
            b = b[:, 0]
        self.dtype_of(b)
        if not self.torch.isfinite(b).all():
            raise ValueError("b contains NaN or Inf")
        return b

    def guess(self, x0, b):
        x0 = self._tensor(x0, "x0")
        if b.ndim == 1 and x0.shape == (len(b), 1):
            x0 = x0[:, 0]
        if x0.shape != b.shape:
            raise ValueError(f"x0 must have shape {tuple(b.shape)}, got {tuple(x0.shape)}")
        if not self.torch.isfinite(x0).all():
            raise ValueError("x0 contains NaN or Inf")
        return x0

    def start(self, x0, B):
        return x0.to(B.dtype, copy=True).reshape(B.shape)

    def dtype_of(self, x):
        kind = x.dtype
        if isinstance(kind, self.torch.dtype):
            for name, value in self.kinds.items():
                if kind == value:
                    return name
            if kind.is_floating_point or kind.is_complex:
                raise TypeError(f"unsupported dtype {kind}")
            return np.dtype(np.int64)
        return np.dtype(kind)

    # Blocks

    def cast(self, B, dtype):
        return B.detach().to(self.kinds[np.dtype(dtype)])

    def copy(self, B):
        return B.clone()

    def zeros_like(self, B):
        return self.torch.zeros_like(B)

    def _index(self, columns):
        columns = np.asarray(columns)
        if columns.dtype == bool:
            columns = np.flatnonzero(columns)
        return self.torch.as_tensor(columns, device=self.device)

    def take(self, B, columns):
        return B[:, columns] if isinstance(columns, slice) else B[:, self._index(columns)]

    def put(self, B, columns, values):
        B[:, self._index(columns)] = values

    def stack(self, columns):
        return self.torch.stack(list(columns), dim=1)

    def columns(self, B):
        return [B[:, 0]] if B.shape[1] == 1 else list(B.T.contiguous())

    def factors(self, values, B):
        return self.torch.as_tensor(np.asarray(values), device=self.device).to(B.dtype)

    def scale(self, B, exponents):
        """B * 2**exponents, per column, without overflow of the powers themselves."""
        left = np.asarray(exponents, dtype=np.int64)
        if not left.any():
            return B
        out = B.to(self.torch.complex128 if B.is_complex() else self.torch.float64)
        while left.any():
            part = np.clip(left, -1000, 1000)
            out = out * self.torch.as_tensor(np.ldexp(1., part), device=self.device)
            left = left - part
        return out.to(B.dtype)

    def update(self, X, columns, P, alpha, exponents):
        step = self.take(P, columns) * alpha
        self.put(X, columns, self.add_scaled(self.take(X, columns), step, exponents))

    def add_scaled(self, x, step, exponent):
        torch = self.torch
        delta = self.scale(step, exponent)
        result = x + delta
        overflow = ~torch.isfinite(delta) & torch.isfinite(step)
        if overflow.any():
            other = self.scale(self.scale(x, -np.asarray(exponent)) + step, exponent)
            result = torch.where(overflow, other, result)
        return result

    def _parts(self, B):
        """Real numbers of B, those of one column in one row."""
        torch = self.torch
        B = torch.view_as_real(B.resolve_conj()) if B.is_complex() else B[..., None]
        return B.transpose(0, 1).flatten(1)

    def largest(self, B):
        if not B.numel():
            return np.zeros(B.shape[1])
        return self._parts(B).abs().amax(dim=1).double().cpu().numpy()

    def finite(self, B):
        return self.torch.isfinite(B).all(dim=0).cpu().numpy()

    def squares(self, B):
        return self._parts(B).double().square().sum(dim=1).cpu().numpy()

    def products(self, U, V):
        torch = self.torch
        if not U.is_complex():
            return (U.double() * V.double()).sum(dim=0).cpu().numpy(), None
        u, v = U.to(torch.complex128), V.to(torch.complex128)
        dot = (u.conj() * v).sum(dim=0)
        both = torch.stack([dot, (u.abs() * v.abs()).sum(dim=0).to(dot.dtype)]).cpu().numpy()
        return both[0], both[1].real

    # Vectors and bases

    def basis(self, m, n, dtype):
        return self.torch.empty((m, n), dtype=self.kinds[np.dtype(dtype)], device=self.device)

    def full_precision(self):
        """A context without autocast, which would run matrix products in half precision."""
        return self.torch.autocast(self.device.type, enabled=False)

    def dots(self, V, w):
        with self.full_precision():
            return self.torch.mv(V, w.conj().resolve_conj()).conj() if w.is_complex() else (
                self.torch.mv(V, w))

    def square(self, w):
        return (self.torch.view_as_real(w) if w.is_complex() else w).double().square().sum()

    def combine(self, h, V):
        with self.full_precision():
            return self.torch.mv(V.T, self.torch.as_tensor(h, device=self.device).to(V.dtype))

    def subtract(self, w, h, V):
        with self.full_precision():
            w.addmv_(V.T, self.torch.as_tensor(h, device=self.device).to(V.dtype), alpha=-1)

    def host(self, parts):
        torch = self.torch
        flat = [torch.view_as_real(p.resolve_conj().to(torch.complex128)).reshape(-1)
                if p.is_complex() else p.double().reshape(-1) for p in parts]
        return torch.cat(flat).cpu().numpy()

    def action(self, op, name, inverse):
        """Apply a matrix, function or solve to (n,) and, if it takes them, (n, k) tensors.

        Return the function and whether it takes blocks.
        """
        torch = self.torch
        where = getattr(op, "device", None)
        if where is not None and torch.empty(0, device=where).device != self.device:
            raise ValueError(f"{name} must be on {self.device}, got {where}")
        if isinstance(op, torch.Tensor):
            if op.requires_grad:
                raise ValueError(f"autograd is unsupported; pass a detached {name}")
            copies = {}

            def apply(x):
                if x.dtype not in copies:
                    copies[x.dtype] = op.to(x.dtype)
                with self.full_precision():
                    return copies[x.dtype] @ x
            return self._checked(apply, name), True
        factor = not inverse or hasattr(op, "solve")
        apply = both = action(op, inverse)
        if (apply == getattr(op, "matvec", None) and callable(getattr(op, "matmat", None))
                and belongs(op, "matmat", "matvec")):
            both = op.matmat
        own = factor and own_action(op, inverse) and (both is apply or own_method(both))
        # Matrices and factors of this package take blocks without saying so. A matmat needs
        # no further sign, but accepts_blocks = False rules blocks out.
        blocks = factor and own_action(op, inverse, blocks=True) or (
            takes_blocks(op, inverse) if hasattr(op, "accepts_blocks") else both is not apply)
        call = self._checked(lambda x: (apply if x.ndim == 1 else both)(x), name)
        # A function may overwrite its argument or return the same buffer each time. The solvers
        # hand M a copy, because a copy that fails here would keep a rank out of M.
        if own:
            return call, blocks
        return (lambda x: call(x if inverse else x.clone()).clone()), blocks

    def _checked(self, apply, name):
        torch = self.torch

        def call(x):
            shape, dtype = x.shape, x.dtype
            y = apply(x)
            if not isinstance(y, torch.Tensor) or y.device != self.device:
                got = y.device if isinstance(y, torch.Tensor) else type(y).__name__
                raise TypeError(f"{name} must return a torch tensor on {self.device}, got {got}")
            if y.shape != shape:
                raise ValueError(f"{name} output must have shape {tuple(shape)}, "
                                 f"got {tuple(y.shape)}")
            if y.is_complex() and not dtype.is_complex:
                raise TypeError(f"{name} returned complex values in a real solve; use fgmrez")
            if not torch.isfinite(y).all():
                raise ValueError(f"{name} returned NaN or Inf")
            return y.detach()    # a module with parameters records gradients

        return call


def columns_only(where, columns, method, **options):
    """Check the options of a solver that has separate recurrences only."""
    if method not in ("auto", "pseudo", "block"):
        raise ValueError(f'method must be "auto", "pseudo" or "block", got {method!r}')
    if options.get("block_size") is not None:
        iteration_limit(options["block_size"], "block_size", 1)
    deflation = options.get("deflation")
    if deflation not in (None, *DEFLATION):
        raise ValueError(f"deflation must be one of {tuple(DEFLATION)}, got {deflation!r}")
    given = [name for name, value in options.items() if value is not None]
    if method == "pseudo" and given:
        raise ValueError(f'{given[0]} is not an option of method="pseudo"')
    if columns >= 2 and (method == "block" or given):
        what = 'method="block"' if method == "block" else f"the block option {given[0]}"
        raise NotImplementedError(f'{where} has no block method yet, so {what} is not available; '
                                  'use method="pseudo"')


def blocks_and_tolerances(v, b, x0, tol, atol, dtype):
    """Columns of b, a start that may be overwritten and one pair of tolerances per column."""
    scalar = b.ndim == 1
    B = v.cast(b[:, None] if scalar else b, dtype)
    k = B.shape[1]
    X = v.zeros_like(B) if x0 is None else v.start(x0, B)
    if np.iscomplexobj(tol) or np.iscomplexobj(atol):
        raise ValueError("tol and atol must be real")
    return (scalar, B, X, tolerances(tol, k, "tol"),
            tolerances(0. if atol is None else atol, k, "atol"))


class TensorOperator:
    """A square matrix that maps tensors of one process, with the products of a RowOperator."""

    def __init__(self, v, A):
        self.v = v
        self.apply, self.blocks = v.action(A, "operator", False)
        self.shape = tuple(getattr(A, "shape", (v.rows.n,) * 2))
        if self.shape != (v.rows.n, v.rows.n):
            raise ValueError(f"operator must have shape ({v.rows.n}, {v.rows.n}), "
                             f"got {self.shape}")
        self.layout = v.rows
        self.matrix = A
        # A stored matrix can be applied in double precision for the residuals.
        own = type(A).__module__.startswith("schurilu.")
        self._local_rows = A if isinstance(A, v.torch.Tensor) else (
            getattr(A, "_matrix", None) if own else None)

    def scaled(self, dtype):
        """This operator divided by 2**shift, and shift, if entries are near the limits of dtype."""
        A, v, torch = self.matrix, self.v, self.v.torch
        if isinstance(A, torch.Tensor):
            if A.layout not in (torch.strided, torch.sparse_csr) or v.dtype_of(A).kind not in "fc":
                return self, 0
            kind = v.dtype_of(A)
            dense = A.layout == torch.strided
            values = (A if dense else A.values()).detach().reshape(-1, 1)
            shift = limit_shift(int(v.powers(values)[0]), self.shape[0], dtype)
            if not shift:
                return self, 0
            values = v.scale(v.cast(values, np.result_type(kind, np.float64)), -shift)
            values = v.cast(values, np.result_type(kind, dtype))
            return TensorOperator(v, values.reshape(A.shape) if dense else torch.sparse_csr_tensor(
                A.crow_indices(), A.col_indices(), values[:, 0], size=A.shape,
                device=A.device)), shift
        rows = self._local_rows
        if rows is None:
            return self, 0
        peak = int(Vectors(v.rows).powers(rows.data.reshape(-1, 1))[0])
        shift = limit_shift(peak, self.shape[0], dtype)
        if not shift:
            return self, 0
        return TensorOperator(v, type(A)(_scaled_matrix(rows, dtype, shift), device=A.device)), shift

    def matvec(self, x):
        return self.apply(x)

    def matmat(self, X):
        if self.blocks:
            return self.apply(X)
        return self.v.stack([self.apply(X[:, j].clone()) for j in range(X.shape[1])])
