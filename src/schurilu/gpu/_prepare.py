"""Factors computed on the CPU, with solves on a torch device."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.sparse import csr_matrix

from schurilu._operators import describe_python, has_own_solve
from schurilu.preconditioners._base import ILUResult
from schurilu.preconditioners._storage import factor_nnz
from schurilu.preconditioners.arms import ARMSResult
from schurilu.preconditioners.gemslr import GeMSLR

from ._csr import (
    TORCH_DTYPES, Csr, GpuFactor, check_dtype, distinct, rows_of, settle, tensor, torch, torch_device,
)
from ._trisolve import LU, Triangle, by_level, levels


_SINGLE = ("Factor A.astype(np.float32) instead, and pass si.mixed(M) to a solver in double "
           "precision.")


def _entries(A, device):
    """Rows, columns and values of a host matrix on the device."""
    A = distinct(A, device)
    ptr = tensor(A.indptr, device, torch.int64)
    return rows_of(ptr, A.nnz), tensor(A.indices, device, torch.int64), tensor(A.data, device)


def _schedule(A, device, lower):
    """Order the rows of a triangular factor by level: the rows, their new places, the levels."""
    order, level_ptr = by_level(levels(A.indptr, A.indices, lower))
    place = np.empty_like(order)
    place[order] = np.arange(len(order))
    return tensor(order, device), tensor(place, device), level_ptr


def lu_from_host(L, U, D, device, E=None, F=None, S=None, p=None, cls=LU) -> LU:
    """Strict triangles L and U, reciprocal pivots D, and the coupling blocks if there are any.

    They are the factors of A[p][:, p].
    """
    nB = L.shape[0]
    n = nB if E is None else nB + E.shape[0]
    D = tensor(D[:nB], device)
    row_l, place_l, level_l = _schedule(L.tocsr(), device, True)
    row_u, place_u, level_u = _schedule(U.tocsr(), device, False)
    i, j, v = _entries(L, device)
    lower = Csr.from_entries(place_l[i], place_l[j], v, L.shape)
    i, j, v = _entries(U, device)
    upper = Csr.from_entries(place_u[i], place_u[j], v, U.shape)
    if E is not None:
        i, j, v = _entries(E, device)
        E = Csr.from_entries(i, place_l[j], v, E.shape)
        i, j, v = _entries(F, device)
        F = Csr.from_entries(place_u[i], j, v, F.shape)
    if S is not None:
        dtype = S.dtype
        S = Csr.from_scipy(S, device)
        S.val = S.val.to(TORCH_DTYPES.get(dtype, S.val.dtype))
    first, last = row_l, row_u
    if p is not None:
        q = tensor(p, device)
        first, last = q[row_l], q[row_u]
    scale = D.abs().rsqrt()
    return cls(n, nB, Triangle(lower, level_l, scale[row_l], dtype=D.dtype),
              Triangle(upper, level_u, scale[row_u], D[row_u], D.dtype), D[row_u], first, last,
              place_l[row_u], E, F, S)


class _Permute:
    """x[p] goes in, and the result comes back as out[q]."""

    def __init__(self, p, q, device) -> None:
        self.p, self.q = (None if v is None else tensor(v, device) for v in (p, q))

    def _down(self, x):
        return None, x if self.p is None else x[self.p]

    def _up(self, state, y):
        if self.q is None:
            return y
        out = torch.empty_like(y)
        out[self.q] = y
        return out


class _Scale:
    """Scaling and orders of one ARMS level."""

    def __init__(self, p, q, d1, d2, device) -> None:
        self.p, self.q, self.d1, self.d2 = (
            None if v is None else tensor(v, device) for v in (p, q, d1, d2))

    @staticmethod
    def _times(x, d):
        if d is None:
            return x
        d = d.to(x.real.dtype)
        return x * (d if x.ndim == 1 else d[:, None])

    def _down(self, x):
        x = self._times(x, self.d1)
        if self.p is None:
            return None, x
        out = torch.empty_like(x)
        out[self.p] = x
        return None, out

    def _up(self, state, y):
        return self._times(y if self.q is None else y[self.q], self.d2)


class _Eliminate:
    """Block elimination with a solver for the leading unknowns and an optional correction."""

    def __init__(self, k, solve, E, F, correction=None) -> None:
        self.k, self.solve, self.E, self.F = k, solve, E, F
        self.correction = correction

    def _down(self, x):
        z = self.solve(x[:self.k])
        g = x[self.k:] - self.E @ z
        return z, g if self.correction is None else self.correction(g)

    def _up(self, z, y):
        return torch.cat((z - self.solve(self.F @ y), y))


class _Correction:
    """The low-rank correction of a GeMSLR level. The rows of Z are the basis vectors."""

    def __init__(self, n, rank, Z, G, shift, device) -> None:
        self.Z = tensor(Z, device).reshape(rank, n)
        self.G = tensor(G, device).reshape(rank, rank)
        self.shift = shift

    def __call__(self, x):
        if not len(self.Z):
            return self.shift * x
        Z, G = self.Z.to(x.dtype), self.G.to(x.dtype)
        ZH = Z.conj()
        c = ZH @ x
        y = Z.T @ (G @ c)
        if Z.shape[0] == Z.shape[1]:
            return y
        rest = x - Z.T @ c
        if self.shift != 1:
            rest = rest - Z.T @ (ZH @ rest)
        return y + self.shift * rest


class _Chain:
    """The operators of a descriptor, one inside the other. Loops allow any number of levels."""

    def __init__(self, stages, inner) -> None:
        self.stages, self.inner = stages, inner

    def __call__(self, x):
        states = []
        for stage in self.stages:
            state, x = stage._down(x)
            states.append(state)
        y = self.inner(x)
        for stage, state in zip(reversed(self.stages), reversed(states)):
            y = stage._up(state, y)
        return y


def _operator(op, n: int, device):
    """Move the operator that a descriptor for the C++ solves describes to the device."""
    stages: list[Any] = []

    def matrix(arrays, rows, cols):
        ptr, col, val = arrays
        return csr_matrix((val, col, ptr), shape=(rows, cols))

    def product(arrays, rows, cols):
        return Csr.from_scipy(matrix(arrays, rows, cols), device)

    def triangles(op, n, E=None, F=None):
        _, k, L, U, D = op
        L, U = matrix(L, n, n)[:k, :k], matrix(U, n, n)[:k, :k]
        if E is not None:
            E, F = matrix(E, n - k, k), matrix(F, k, n - k)
        return lu_from_host(L, U, D, device, E, F)

    while True:
        name = op[0]
        if name == "parallel":
            op = op[2]
        elif name == "permute":
            _, p, q, op = op
            stages.append(_Permute(p, q, device))
        elif name == "scaled_order":
            _, p, q, d1, d2, op = op
            stages.append(_Scale(p, q, d1, d2, device))
        elif name == "schur":
            _, f, E, F, op = op
            stages.append(triangles(f, n, E, F))
            n -= f[1]
        elif name == "armsc":
            _, k, f, E, F, op = op
            m = n - k
            stages.append(lu_from_host(matrix(f[2], k, k), matrix(f[3], k, k), f[4], device,
                                       matrix(E, m, k), matrix(F, k, m)))
            n = m
        elif name in ("arms", "gemslr"):
            k, f, E, F, inner = op[1:6]
            m = n - k
            correction = None
            if name == "gemslr":
                rank, Z, G, shift = op[6]
                correction = _Correction(m, rank, Z, G, float(shift), device)
            stages.append(_Eliminate(k, _operator(f, k, device), product(E, m, k), product(F, k, m),
                                     correction))
            op, n = inner, m
        else:
            break
    if name == "identity":
        return _Chain(stages, torch.clone)
    if name == "csr":
        return _Chain(stages, product(op[1], n, n).__matmul__)
    if name == "dense":
        A = tensor(op[1], device).reshape(n, n)
        return _Chain(stages, lambda x: A.to(x.dtype) @ x)
    if name == "fsai":
        L = product(op[1], n, n)
        LH = L.adjoint()
        return _Chain(stages, lambda x: LH @ (L @ x))
    if name == "ilu":
        k = op[1]
        if k < n:
            return _Chain(stages, _leading(triangles(op, n)._solve, k))
        return _Chain(stages, triangles(op, n)._solve)
    if name == "callback":
        raise TypeError("a Python function inside a preconditioner cannot move to a GPU")
    raise TypeError(f"cannot move the operator {name!r} to a GPU")


def _leading(solve, k):
    """Apply solve to the first k rows and leave the others."""
    return lambda x: torch.cat((solve(x[:k]), x[k:]))


class HostFactor(GpuFactor):
    """A preconditioner from the CPU that solves on the device."""

    def __init__(self, op, n, dtype, device, factor) -> None:
        super().__init__(n, TORCH_DTYPES[dtype], device)
        self._apply = _operator(op, n, device)
        self._name = type(factor).__name__
        settle(device)
        self.nnz = self._stored = factor_nnz(factor)

    def _solve(self, x):
        return self._apply(x) if x.numel() else x.clone()

    def __repr__(self) -> str:
        return f"HostFactor({self._name}, n={self.n}, dtype={self.dtype}, device={self.device})"


def from_factor(F: ILUResult, device, p=None, cls=LU) -> Any:
    """Move ILU factors of A[p][:, p] to the device. p holds the leading nB rows, or all."""
    dtype, nB = np.dtype(F.dtype), F.nB
    if dtype not in TORCH_DTYPES:
        raise TypeError(f"unsupported dtype {dtype} on a GPU")
    check_dtype(dtype, device, "the factors", _SINGLE)
    L, U = (T.tocsr().astype(dtype, copy=False) for T in (F.L, F.U))
    D = F._diagonal().astype(dtype, copy=False)    # the three can differ in dtype
    E = G = None
    if nB < F.n:
        L, U = L[:nB, :nB], U[:nB, :nB]
        # A solve with the Schur complement takes E and F, which can differ from L and U.
        E, G = (T.tocsr().astype(dtype, copy=False) if T is not None else V
                for T, V in ((F.E, F.L.tocsr()[nB:, :nB]), (F.F, F.U.tocsr()[:nB, nB:])))
    M = lu_from_host(L, U, D, device, E, G, F.S if nB < F.n else None, None if p is None else p[:nB], cls)
    M.n_pivot_replaced, M.first_pivot_replaced = F.n_pivot_replaced, F.first_pivot_replaced
    return M


def _description(factor, dtype):
    """The descriptor for the C++ solves, also of factors that solve in Python."""
    token = describe_python.set(True)
    try:
        return factor._native(dtype)
    finally:
        describe_python.reset(token)


def prepare(factor, device="cuda") -> GpuFactor:
    """Copy factors from the CPU to the device and build the schedule of their solves."""
    device = torch_device(device)
    p: Optional[np.ndarray] = None
    host, op = factor, None
    if not hasattr(factor, "_native"):
        raise TypeError("expected SchurILU factors with a native solve")
    if not has_own_solve(factor):    # the descriptor leaves out what was replaced
        raise TypeError(f"the solve of {type(factor).__name__} is a Python function and cannot move to a GPU")
    if getattr(factor, "backend", None) == "parallel" and hasattr(factor, "factor"):
        # With readonly=False the plan has a copy of its own, and `factor` can have changed since.
        host, p, op = getattr(factor, "_own", factor.factor), factor.p, factor._op
    if type(host) is ILUResult and (op is None or factor.readonly or hasattr(factor, "_own")):
        return from_factor(host, device, p)
    dtype = np.dtype(host.dtype)
    if isinstance(host, ARMSResult):
        dtype = np.result_type(dtype, np.float64)
        if device.type == "mps":
            raise TypeError("ARMS solves in double precision, which an Apple GPU does not have")
    if dtype not in TORCH_DTYPES:
        raise TypeError(f"unsupported dtype {dtype} on a GPU")
    hint = _SINGLE
    if isinstance(host, GeMSLR) and host.rank_k:
        hint = "Low-rank corrections of GeMSLR take double precision, rank_k=0 has none."
    check_dtype(dtype, device, "the factors", hint)
    M = HostFactor(_description(host, dtype) if op is None else op, host.n, dtype, device, host)
    for name in ("n_pivot_replaced", "first_pivot_replaced"):
        if hasattr(host, name):
            setattr(M, name, getattr(host, name))
    return M
