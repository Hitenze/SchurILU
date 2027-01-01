"""PCG and FGMRES in single precision on an Apple GPU, with accurate residuals.

A cycle solves A d = r in float32 on the GPU. Then x += d and r = b - A x are computed in double
precision on the CPU, or on the GPU with x as the sum of two float32 vectors if the solution is
wanted in single precision. So the rounding of a cycle costs steps but no accuracy. Within a cycle
the CPU reads the residual norms of several steps at once, since every look waits for the GPU.
"""
from __future__ import annotations

from math import ceil, fsum, log
from typing import Any, NamedTuple, Optional

import numpy as np
from scipy.sparse import csr_matrix, issparse

from schurilu._operators import action, check_shape, csr
from schurilu.krylov._common import (
    Tolerance, check_tolerances, initial_state, iteration_limit, parallel_inputs,
)
from schurilu.krylov._vectors import columns_only
from schurilu.mixed import Mixed, _exponents, _times_power2, is_mixed
from schurilu.preconditioners._base import _on_gpu
from schurilu.utils._helpers import _canonical_csr

from ._csr import (
    Csr, GpuMatrix, common_dtype, exponents, full_precision, is_gpu_matrix, power2, tensor, torch,
)
from ._metal import CGNumbers, add_rows, dots

# Most steps between two looks at the residual norms.
_LOOK = 10

# A cycle of PCG ends when its residual has fallen by this factor or after this many steps. Longer
# ones took up to ten times as many steps for ill-conditioned matrices.
_PCG_DROP, _PCG_STEPS = .1, 100

# An FGMRES cycle ends at restart, or earlier at the accuracy that float32 can give it.
_FGMRES_DROP = 1e-4

# Steps without a residual half as large, after which the solver on the CPU goes on.
_PATIENCE = 5000

# If A x0 can be larger than b by 2 to this power, no digit of b is left in b - A x0.
_FAR = 60

_EPS = float(np.finfo(np.float32).eps)

# The exponent field of 2**-90 in float32.
_TINY = 127 - 90


class _Cycle(NamedTuple):
    change: Any             # d, or None without a step
    steps: int
    norm: float             # the norm of r - A d that the iteration gives
    failed: bool = False    # single precision gives no further step
    broken: bool = False    # A or M is not positive definite
    fresh: bool = True      # it depends on r alone, so the same r gives the same cycle


class _Look:
    """The number of steps until the next look at the residual norms."""

    def __init__(self, norm: float, goal: float) -> None:
        self.norm, self.goal = norm, goal
        self.size = _LOOK // 2

    def next(self, norm: float) -> int:
        """Aim at the step that reaches the goal, if the residual goes on falling as it did."""
        rate = log(self.norm / norm) / self.size if 0 < norm < self.norm else 0.
        left = log(norm / self.goal) / rate if rate and self.goal and norm > self.goal else _LOOK
        self.norm, self.size = norm, min(max(ceil(left), 1), _LOOK)
        return self.size


class _PCG:
    """The search direction is kept across the corrections, which saves many steps."""

    drop = _PCG_DROP
    setbacks = 2.

    def __init__(self, A, product, solve, n, restart, device) -> None:
        self.A, self.product, self.solve = A, product, solve
        self.p = torch.empty(n, dtype=torch.float32, device=device)
        self.rho = 0.
        self.exponent = 0

    def run(self, r, norm, exponent, goal, limit, report) -> _Cycle:
        shift = min(max(self.exponent - exponent, -60), 60)
        rho = self.rho * 4. ** shift
        fresh = not 1e-30 < rho < 1e30
        if fresh:
            self.p.zero_()
        else:
            self.p.mul_(2. ** shift)
        self.exponent = exponent
        numbers = CGNumbers(0. if fresh else rho, r.device)
        p, d = self.p, torch.zeros_like(r)
        limit = min(limit, _PCG_STEPS)
        look, done, size = _Look(norm, goal), 0, min(_LOOK // 2, limit)
        last: list = []    # its place takes the norm in double precision if the cycle ends here
        while True:
            squares = []
            for _ in range(size):
                z = self.solve(r)
                numbers.direction(p, z, torch.dot(r, z))
                q = self.A @ p
                numbers.step(d, r, p, q, torch.dot(p, q))
                squares.append(torch.dot(r, r))
            self.rho, alive, steps, values = numbers.read(squares)
            norms = np.sqrt(values[:steps - done]).tolist()
            done = steps
            if norms:
                report(last + norms[:-1])
                last, norm = norms[-1:], norms[-1]
            if not alive or norm <= goal or done >= limit:
                break
            size = min(look.next(norm), limit - done)
        if alive:
            return _Cycle(d, done, norm, fresh=fresh)
        self.forget()
        if norm > goal and self._breaks(r, fresh and not done):
            report(last)
            return _Cycle(d, done + 1, norm, broken=True)
        return _Cycle(d if done else None, done, norm, failed=fresh and not done, fresh=fresh)

    def forget(self) -> None:
        self.rho = 0.

    def _breaks(self, r, first) -> bool:
        """Whether the last step also fails in double precision, so A or M is not definite."""
        z = self.solve(r).cpu().numpy().astype(np.float64)
        v = r.cpu().numpy().astype(np.float64)
        if first and not np.isfinite(z).all():
            raise ValueError("preconditioner returned NaN or Inf")
        if not (np.isfinite(v).all() and np.isfinite(z).all()):
            return False
        if not np.dot(v, z) > 0:
            return True
        p = self.p.cpu().numpy().astype(np.float64)
        return bool(np.isfinite(p).all()) and not np.dot(p, self.product(p)) > 0


class _FGMRES:
    drop = _FGMRES_DROP
    setbacks = np.inf

    def __init__(self, A, product, solve, n, restart, device) -> None:
        self.A, self.solve = A, solve
        self.m = min(restart, n)
        self.V = torch.empty((self.m + 1, n), dtype=torch.float32, device=device)
        self.Z = torch.empty((self.m, n), dtype=torch.float32, device=device)

    def run(self, r, norm, exponent, goal, limit, report) -> _Cycle:
        V, Z, m = self.V, self.Z, min(self.m, limit)
        torch.mul(r, 1 / norm, out=V[0])
        H = np.zeros((m + 1, m))
        reduced = _Hessenberg(norm, m)
        look, done, size = _Look(norm, goal), 0, min(_LOOK // 2, m)
        start = norm
        last: list = []
        while True:
            columns: list = []
            for i in range(done, done + size):
                Z[i] = self.solve(V[i])
                w = self.A @ Z[i]
                h = dots(V[:i + 1], w)
                add_rows(w, h, V[:i + 1], -1.)
                more = dots(V[:i + 1], w)
                add_rows(w, more, V[:i + 1], -1.)
                length = torch.linalg.vector_norm(w)
                torch.div(w, length, out=V[i + 1])
                columns.extend((h + more, length[None]))
            values = torch.cat(columns).cpu().numpy().astype(np.float64)
            norms: list = []
            finished = False
            for i in range(done, done + size):
                column, values = values[:i + 2], values[i + 2:]
                if not np.isfinite(column).all():
                    if i == 0 and not torch.isfinite(Z[0]).all():
                        raise ValueError("preconditioner returned NaN or Inf")
                    finished = True
                    break
                H[:i + 2, i] = column
                norm = reduced.add(column, i)
                norms.append(norm)
                exhausted = column[-1] <= _EPS * np.linalg.norm(column)
                finished = exhausted or norm <= goal or i + 1 == m
                if finished:
                    break
            done += len(norms)
            if norms:
                report(last + norms[:-1])
                last = norms[-1:]
            if finished:
                break
            size = min(look.next(norm), m - done)
        if not done:
            return _Cycle(None, 0, norm, failed=True)
        rhs = np.zeros(done + 1)
        rhs[0] = start
        y = np.linalg.lstsq(H[:done + 1, :done], rhs, rcond=1e-12)[0]
        d = torch.zeros_like(r)
        add_rows(d, tensor(y.astype(np.float32), r.device), Z[:done])
        # A space that A maps into itself holds the solution, unless A is singular.
        return _Cycle(d, done, norm, failed=done < m and norm > goal and norm > .5 * start)

    def forget(self) -> None:
        pass


class _Hessenberg:
    """Residual norms of the least-squares problems of FGMRES by Givens rotations."""

    def __init__(self, norm: float, m: int) -> None:
        self.rest = norm
        self.c, self.s = np.zeros(m), np.zeros(m)

    def add(self, column, i) -> float:
        column = column.copy()
        for j in range(i):
            a, b = column[j], column[j + 1]
            column[j + 1] = self.c[j] * b - self.s[j] * a
        length = np.hypot(column[i], column[i + 1])
        self.c[i], self.s[i] = (column[i] / length, column[i + 1] / length) if length else (1., 0.)
        self.rest *= abs(self.s[i])
        return float(self.rest)


def _iterate(cycles, system, x, tolerance, limit, callback):
    """Correct x by cycles. Return x, info and the steps, with info None if the cycles fail.

    They fail where float32 is too coarse, for d or for the x that the caller gets, or if the
    residual is not halved in system.patience steps. Then fewer steps than limit are used, so
    another solver can go on. Without one, up to cycles.setbacks cycles may make x worse, and x is
    the best one in the end. If that number has no limit, the cycles go on after the first one until
    x is as good as float32 can hold it or the steps are used.
    """
    def report(norms, exponent):
        if callback is not None:
            for norm in norms:
                callback(np.ldexp(norm, exponent))

    used = lost = since = 0
    r, norm, exponent, _ = system.residual(x)
    if not np.isfinite(norm):
        raise ValueError("the residual contains NaN or Inf")
    if norm <= tolerance(exponent):
        after, power = system.returned(x, norm, exponent)
        if after <= tolerance(power):
            return x, 0, 0
        # x0 solves the system, but not as the caller gets it back: rounded, and from an Apple GPU
        # without its numbers below 2**-126. The cycles go on from that x.
        x = system.kept(x)
        r, norm, exponent, _ = system.residual(x)
    best, unit, share = norm, exponent, 1.
    # After a cycle that makes x worse: the best x, with the norm and exponent of its residual as the
    # caller gets it.
    kept: Any = None
    setbacks = 0
    if not limit:
        return x, 1, 0

    def stop(x, info):
        return x if kept is None else kept[0], info, used

    while True:
        goal = max(share * tolerance(exponent), cycles.drop * norm)
        cycle = cycles.run(r, norm, exponent, goal, limit - used,
                           lambda norms: report(norms, exponent))
        used += cycle.steps
        if cycle.change is None:
            if cycle.failed:
                return stop(x, None)
            r, norm, exponent, _ = system.residual(x)    # the cycle has overwritten r
            continue
        y = system.add(x, cycle.change, exponent)
        r, after, power, rounding = system.residual(y)
        finite = bool(np.isfinite(after))
        reached = after <= share * tolerance(power)
        exhausted = rounding > max(after, tolerance(power))
        final = reached or exhausted or used == limit or cycle.broken
        if final:
            after, power = system.returned(y, after, power)
        report([after if finite else cycle.norm], power if finite else exponent)
        if final and after <= tolerance(power):
            return y, 0, used
        if kept is not None and finite:
            size, place = (after, power) if final else system.returned(y, after, power)
            if np.ldexp(size, place - kept[2]) < kept[1]:
                kept = y, size, place
        if exhausted:
            return stop(y, used if used == limit else None)
        if reached and used < limit:    # the rounding of x for the caller matters
            share *= .5
            r, after, power, _ = system.residual(y)
            if not after:    # nothing is left to correct
                return y, None, used
        # Usually the residual of the iteration is within 2% of the true one, also in hard
        # problems. Otherwise the last direction does not fit it, and CG would hardly move.
        true = np.ldexp(after, power - exponent) if finite else np.inf
        if not .98 * cycle.norm < true < 1.02 * cycle.norm:
            cycles.forget()
        drifted = not finite or true > 2 * cycle.norm and true > .5 * norm
        useless = drifted and not true < norm
        if (useless and finite and cycle.fresh and not cycle.broken and used < limit
                and system.patience == np.inf and setbacks < cycles.setbacks):
            # A first d can be all rounding in the rows with large entries. The next cycles remove
            # that error, as in the solvers on the CPU.
            setbacks += 1
            kept = kept or (x, *system.returned(x, norm, exponent))
            x, norm, exponent = y, after, power
            continue
        if not useless:
            x = y
        if cycle.broken:
            return stop(x, -used)
        if used == limit:
            return stop(x, used)
        if useless:
            if cycle.fresh:
                return stop(x, None)
            r, after, power, _ = system.residual(x)
        norm, exponent = after, power
        if setbacks and cycles.setbacks == np.inf:
            continue
        size = np.ldexp(norm, exponent - unit)
        if size < .5 * best:
            best, lost, since = size, 0, used
        elif drifted or cycle.failed:
            lost += 1
        if lost == 2 or used - since > system.patience:
            return stop(x, None)


class _OnCpu:
    """The system in double precision on the CPU, for vectors d and r on the GPU."""

    def __init__(self, product, b, scale, device, dtype) -> None:
        self.product, self.b = product, b.astype(np.float64, copy=False)
        self.patience = min(5 * len(b), _PATIENCE)
        self.scale, self.device, self.dtype = scale, device, dtype

    def residual(self, x):
        """b - A x with a largest entry in [0.5, 1), its norm and the exponent taken out.

        The last value is the norm of the part of A x that is lost when x is rounded for the caller.
        """
        if not np.isfinite(x).all():    # from an overflow in the cycle
            return None, np.inf, 0, 0.
        rounding = 0.
        with np.errstate(over="ignore", invalid="ignore"):
            r = self.b - self.product(x)
            if self.dtype != x.dtype:
                rounding = float(np.linalg.norm(self.product(x - self.rounded(x))))
        exponent = int(_exponents(r))
        r = _times_power2(r, -exponent, np.float64)
        return (tensor(r.astype(np.float32), self.device), float(np.linalg.norm(r)), exponent,
                float(np.ldexp(rounding, -exponent)))

    def add(self, x, d, exponent):
        with np.errstate(over="ignore", invalid="ignore"):
            return x + _times_power2(d.cpu().numpy(), exponent - self.scale, np.float64)

    def returned(self, x, norm, exponent):
        """The residual of x as the caller gets it, from that of x here."""
        if self.dtype == x.dtype:
            return norm, exponent
        return self.residual(self.kept(x))[1:3]

    def kept(self, x):
        """x as the caller gets it, in the form that the cycles correct."""
        return self.rounded(x).astype(x.dtype)

    def rounded(self, x):
        with np.errstate(over="ignore", under="ignore"):
            return x.astype(self.dtype, copy=False)


class _OnGpu:
    """The same with all vectors on the GPU, in units of 2**unit for b and 2**shift for x.

    x is a pair (high, low), whose sum has about twice the digits of a float. The caller gets high
    without the unit.
    """

    patience = np.inf    # no other solver can go on

    def __init__(self, A, b, unit, shift) -> None:
        self.A, self.b, self.unit, self.shift = A, b, unit, shift

    def residual(self, x):
        high, low = x
        r, rest = self.A.subtract_from(self.b, high), None
        if low is not None:
            rest = self.A @ low
            r -= rest
        r, norm, exponent, rounding = _scaled(r, rest)
        return r, norm, exponent + self.unit, rounding

    def add(self, x, d, exponent):
        high, low = x
        high, rest = _add(high, _ldexp(d, exponent - self.unit))
        return _add(high, rest if low is None else low + rest)

    def returned(self, x, norm, exponent):
        return self.residual(self.kept(x))[1:3]

    def kept(self, x):
        return _ldexp(self.rounded(x), -self.shift), None

    def rounded(self, x):
        return _ldexp(x[0], self.shift)


def _add(a, b):
    """a + b rounded, and the rounding error."""
    sum = a + b
    used = sum - a
    return sum, (a - (sum - used)) + (b - used)


def _ldexp(x, exponent: int):
    half = exponent // 2    # 2**exponent can be out of range where the result is not
    return x * 2. ** half * 2. ** (exponent - half) if exponent else x


def _scaled(x, other=None):
    """x with a largest entry in [0.5, 1), its norm, the exponent taken out, and the norm of other."""
    peak = x.abs().amax()
    exponent = exponents(peak)
    half = exponent >> 1
    x = x * power2(-half, x.dtype) * power2(half - exponent, x.dtype)
    square = torch.zeros_like(peak) if other is None else dots(other[None], other)[0]
    shift, norm, peak, rest = torch.stack((exponent.to(torch.float32), dots(x[None], x)[0], peak,
                                           square)).tolist()
    if not peak < np.inf:
        return x, np.inf, 0, 0.
    shift = int(shift) if peak else 0
    return x, norm ** .5, shift, float(np.ldexp(rest ** .5, -shift))


def _rounding(A, x) -> float:
    """A bound for the norm of the rounding errors in A.subtract_from(b, x)."""
    size = Csr(A.ptr, A.col, A.val.abs(), A.shape) @ x.abs()
    terms = (A.ptr.diff() + 2).to(size.dtype)    # else the product has the default dtype of PyTorch
    _, norm, exponent, _ = _scaled(size * (terms * (_EPS / 2)) ** 2)
    return float(np.ldexp(norm, exponent))


def _residual_norm(A, b, x, small) -> float:
    """The norm of b - A x on the CPU for float32 data, with an error of at most small."""
    A, x = csr_matrix((A.data.astype(np.float64), A.indices, A.indptr), A.shape), x.astype(np.float64)
    r = b - A @ x
    error = (np.diff(A.indptr) + 2) * 2.**-53 * (abs(A) @ np.abs(x))
    for i in np.flatnonzero(error > small / len(b) ** .5):
        row = slice(A.indptr[i], A.indptr[i + 1])
        r[i] = fsum((b[i], *-A.data[row] * x[A.indices[row]]))    # these products are exact
    return float(np.linalg.norm(r))


class _Action:
    """M on tensors, times a power of 2 that brings its results near 1."""

    def __init__(self, M, device) -> None:
        where = getattr(M, "device", None)
        if where is not None and torch.empty(0, device=where).device != device:
            raise ValueError(f"preconditioner must be on {device}, got {where}")
        # A solve that the user has put on the instance is not ours: it can overwrite its input.
        self.own = type(M).__module__.startswith("schurilu.") and "solve" not in getattr(M, "__dict__", ())
        if self.own and not getattr(M, "tensors", False):
            raise TypeError(f"preconditioner must be on {device}; make it from the matrix on the GPU")
        self.apply, self.device = action(M), device
        self.exponent: Optional[int] = None
        self.lift = 0    # exponent for r, since M can take a number near 1 out of range

    def __call__(self, r):
        if self.exponent is None:
            peak = float(self._apply(r).abs().amax())
            self.lift = -64 if not peak < np.inf else 64 if peak < 2. ** -64 else 0
        z = self._apply(_ldexp(r, self.lift))
        if self.exponent is None:
            peak = float(z.abs().amax() / r.abs().amax())
            exponent = int(np.frexp(peak)[1]) if 0 < peak < np.inf else 0
            self.exponent = exponent if abs(exponent) > 20 else 0
        return _ldexp(z, -self.exponent)

    def _apply(self, r):
        z = self.apply(r if self.own else r.clone())
        if not isinstance(z, torch.Tensor) or z.device != self.device:
            got = z.device if isinstance(z, torch.Tensor) else type(z).__name__
            raise TypeError(f"preconditioner must return a torch tensor on {self.device}, got {got}")
        if z.shape != r.shape:
            raise ValueError(f"preconditioner output must have shape {tuple(r.shape)}, "
                             f"got {tuple(z.shape)}")
        if z.is_complex():
            raise TypeError("preconditioner returned complex values in a real solve")
        return z.detach().to(torch.float32).resolve_neg().contiguous()    # the kernels take no strides


def _identity(r):
    return r


def _scale(A) -> int:
    """An exponent to divide A by if its entries are far from 1, so that no product overflows."""
    exponent = int(_exponents(A.data)) if A.nnz else 0
    return min(max(exponent, -126), 126) if abs(exponent) > 30 else 0


def _matrix_range(A):
    """_scale(A._matrix), and whether the GPU then takes a nonzero entry for 0. Kept, as both take time."""
    if "_range" not in vars(A):
        values = A._matrix.data
        scale = _scale(A._matrix)
        size = np.abs(values)
        A._range = scale, bool(((size > 0) & (size < 2. ** (scale - 126))).any())
    return A._range


def _run(A, solve, system, x, tolerance, restart, maxiter, callback, product):
    n = A.shape[0]
    method: Any = _FGMRES if restart else _PCG
    device = A.val.device
    with full_precision(device):
        return _iterate(method(A, product, solve, n, restart, device), system, x, tolerance,
                        maxiter, callback)


def corrected(A, M: Mixed, b, x0, dtype, tol, atol, maxiter, restart, callback):
    """Solve in double precision with cycles on the GPU that holds M. restart is 0 for PCG.

    Return x, info and the number of steps. info is None if the cycles cannot go on, so another
    solver has to continue from x. This includes problems that they do not take.
    """
    from schurilu.parallel import _runtime

    A, n = parallel_inputs(A, None)[0], len(b)
    state = None
    if (issparse(A) and A.shape == (n, n) == M.shape and 0 < A.nnz < 2**31
            and not any(np.iscomplexobj(v) for v in (A, b, x0)) and M.dtype == np.float32):
        state = initial_state(A, b, x0, dtype, tol, atol)
    if state is None or state.lift or state.x.dtype not in (np.float32, np.float64):
        return x0, None, 0
    if A.format != "csr":    # duplicates are added in double precision, as on the CPU
        A = _canonical_csr(A, np.float64)
    A = csr_matrix(A)
    if A.dtype.kind not in "fc":
        A = A.astype(np.float64)
    device, scale = torch.device(M.M.device), _scale(A)
    with np.errstate(over="ignore", under="ignore"):
        single = csr_matrix((_times_power2(A.data, -scale, np.float32), A.indices, A.indptr), A.shape)
    product = _runtime.prepare(("csr", csr(A, np.dtype(np.float64), compact=True)), np.empty(n), n)
    system = _OnCpu(product, state.b, scale, device, state.x.dtype)
    x, info, used = _run(Csr.from_scipy(single, device), _Action(M.M, device), system,
                         state.x.astype(np.float64), state.tolerance, restart, maxiter, callback,
                         product)
    return system.rounded(x), info, used


def _vector(v, n, device, name):
    """A tensor of shape (n,) or (n, 1) as a scaled vector, with its norm and exponent."""
    if not isinstance(v, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor on {device}, got {type(v).__name__}")
    if v.device != device:
        raise ValueError(f"{name} must be on {device}, got a tensor on {v.device}")
    if v.layout != torch.strided:
        raise TypeError(f"{name} must be a dense tensor")
    if v.requires_grad:
        raise ValueError(f"autograd is unsupported; pass a detached {name}")
    if v.is_complex():
        raise TypeError(f"{name} is complex, but the solvers on an Apple GPU are real")
    if v.shape not in ((n,), (n, 1)):
        if name == "b" and v.ndim == 2 and len(v) == n:
            raise NotImplementedError("the solvers on an Apple GPU take one right-hand side at a time")
        raise ValueError(f"{name} must have shape ({n},), got {tuple(v.shape)}")
    v = v.reshape(n).to(common_dtype(v, torch.float32, device, name))
    v, lift = v.resolve_neg(), 0
    # The GPU takes numbers below 2**-126 for 0, also when it compares them, so their bits tell the
    # largest one. Below 2**-90 the numbers that it would lose matter, and the CPU scales the vector.
    if n and int(v.view(torch.int32).bitwise_and(0x7fffffff).amax()) >> 23 < _TINY:
        host = v.cpu().numpy()
        lift = int(_exponents(host))
        v = tensor(_times_power2(host, -lift, np.float32), device)
    v, norm, exponent, _ = _scaled(v) if n else (v, 0., 0, 0.)
    if not np.isfinite(norm):
        raise ValueError(f"{name} contains NaN or Inf")
    return v, norm, exponent + lift


def single(A, b, x0, M, tol, atol, maxiter, restart, callback, backend, **options):
    """Solve for tensors on the GPU that holds the GpuMatrix A. restart is 0 for PCG."""
    _on_gpu(A, backend)
    if not is_gpu_matrix(A):
        raise TypeError(f'A must be a matrix from sip.SpMV(A, device="mps"), got {type(A).__name__}')
    if "matvec" in vars(A) or getattr(type(A), "matvec", None) is not GpuMatrix.matvec:
        raise TypeError("the solvers on an Apple GPU take no matrix with a product of its own")
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    columns_only("A solver on an Apple GPU", 1, **options)
    n, device, host = A.shape[0], A.device, A._matrix
    check_shape(A, n)
    if is_mixed(M) and getattr(M.M, "tensors", False):
        M = M.M
    if M is not None:
        check_shape(M, n)
    tol, atol = check_tolerances(tol, 0. if atol is None else atol)
    given = b
    with full_precision(device):
        b, norm, unit = _vector(b, n, device, "b")
        if not n:
            return b, 0
        fraction, exponent = np.frexp(tol)
        tolerance = Tolerance(atol, fraction * norm, int(exponent) + unit)
        (scale, incomplete), work = _matrix_range(A), A._csr
        if scale:
            work = Csr(work.ptr, work.col, tensor(_times_power2(host.data, -scale, np.float32), device),
                       work.shape)
        x = torch.zeros_like(b)
        if x0 is not None:
            x, size, exponent = _vector(x0, n, device, "x0")
            exponent += scale
            if norm and exponent - unit > _FAR:
                size, x = 0., torch.zeros_like(b)
            if size:    # b and x take the larger one of their units
                larger = max(unit, exponent) if norm else exponent
                b, x, unit = _ldexp(b, unit - larger), _ldexp(x, exponent - larger), larger

        def product(p):
            return host.astype(np.float64) @ p

        solve = _identity if M is None else _Action(M, device)
        system = _OnGpu(work, b, unit, unit - scale)
        x, info, used = _run(work, solve, system, (x, None), tolerance, restart, maxiter, callback,
                             product)
        exact = info != 0 or not incomplete and _rounding(work, x[0]) <= 1e-3 * tolerance(unit)
        x = system.rounded(x)
        if not torch.isfinite(x).all():
            raise ValueError("the solution is too large for float32")
        if not exact:    # the residual on the GPU leaves out entries of A or is all rounding
            v, y = (w.resolve_neg().cpu().double().numpy().reshape(n) for w in (given, x))
            wanted = max(atol, tol * np.linalg.norm(v))
            if not _residual_norm(host, v, y, 1e-3 * wanted) <= 1.001 * wanted:
                info = None
        return x, max(used, 1) if info is None else info
