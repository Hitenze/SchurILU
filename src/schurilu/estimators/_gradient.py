"""Trace derivatives from independently converged linear solves."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.sparse import issparse

from schurilu import distributed, krylov
from schurilu._operators import on_columns
from schurilu._params import check_int, check_real

from ._probes import _Probes, _mean, _real, _stderr
from ._slq import _factor

_NATIVE_NAMES = ("length_scale", "amplitude", "noise")


def _parameters(A, parameters, derivatives):
    if parameters is None:
        if derivatives is not None:
            parameters = tuple(derivatives)
        else:
            parameters = []
            for name in _NATIVE_NAMES:
                if name not in getattr(A, "derivative_names", ()):
                    continue
                if name == "length_scale" and np.ndim(A.length_scale):
                    parameters.extend((name, j) for j in range(len(A.length_scale)))
                else:
                    parameters.append(name)
    if isinstance(parameters, str):
        parameters = [parameters]
    keys = tuple(parameters)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("supply distinct nonempty derivative parameters")
    for key in keys:
        if isinstance(key, tuple):
            if len(key) != 2 or key[0] != "length_scale":
                raise ValueError("axis keys must be ('length_scale', j)")
            check_int(key[1], "axis")
        elif not isinstance(key, str) or not key or key in ("x", "y", "xy"):
            raise ValueError("expected kernel hyperparameter names")
        if derivatives is not None and key not in derivatives:
            raise ValueError(f"derivative missing for {key}")
    if derivatives is None and not callable(getattr(A, "derivative", None)):
        raise TypeError("provide A.derivative or a mapping of derivative operators")
    return keys


def _partial(A, key):
    if isinstance(key, tuple):
        return A.derivative(key[0], axis=key[1])
    return A.derivative(key)


def _columns(plan, X, Y):
    dt = np.result_type(X, Y, np.float64)
    local = np.einsum("ij,ij->j", X.conj(), Y, dtype=dt).real
    return local if plan.rows is None else plan.rows.sum(local)


def _apply(plan, D, V, *, dtype=None):
    # A derivative can be a general LinearOperator, a column callback, or
    # a reusable factor derivative that implements just @.
    if dtype is None:
        dtype = np.result_type(plan.dtype, V.dtype)

    def product():
        if callable(getattr(D, "__matmul__", None)) and not hasattr(D, "matvec"):
            out = D @ V.copy()
        else:
            out = on_columns(D, plan.nloc, dtype, False)(V)
        return _validate(out, V.shape, dtype)
    return plan.local("parameter product", product)


def _validate(value, shape, dtype):
    array = np.asarray(value)
    if (array.shape != shape or array.dtype.kind not in "fiuc"
            or not np.can_cast(array.dtype, dtype, casting="same_kind")
            or not np.isfinite(array).all()):
        raise ValueError("expected a finite derivative product with compatible shape and dtype")
    return np.array(array, dtype=dtype, copy=True)


class _Differentials:
    """Reusable parameter operators and analytic control variates."""

    def __init__(self, plan, A, P, parameters, derivatives, control):
        self.plan, self.P = plan, P

        def prepare():
            keys = _parameters(A, parameters, derivatives)
            if not isinstance(control, bool):
                raise TypeError("control_variate must be boolean")
            mode = "none"
            if control:
                if not callable(getattr(P, "factor", None)):
                    raise TypeError("control_variate requires P.factor")
                if callable(getattr(P, "derivative", None)):
                    mode = "single"
                elif (callable(getattr(P, "derivatives", None)) and
                      callable(getattr(P, "gradient_traces", None)) and
                      all(key in _NATIVE_NAMES for key in keys)):
                    mode = "native"
                else:
                    raise TypeError("P must expose its derivatives and analytic logdet gradients")
            return keys, mode, derivatives is None

        self.keys, self.mode, automatic = plan.all("derivative options", prepare)
        plan.same((self.keys, self.mode, automatic), "derivative options")
        self.dA, self.dP = [], []
        self.offset = np.zeros(len(self.keys))
        for j, key in enumerate(self.keys):
            D = (plan.all("kernel derivative", _partial, A, key) if automatic else
                 plan.all("kernel derivative", lambda: derivatives[key]))

            def check():
                if getattr(D, "shape", A.shape) != A.shape:
                    raise ValueError("parameter derivative must match the operator")
                layout = getattr(D, "layout", plan.rows)
                if (layout is not plan.rows and
                        (plan.rows is None or not plan.rows.compatible(layout))):
                    raise ValueError("parameter derivative layout must match the operator")
            plan.all("derivative shape", check)
            self.dA.append(D)
            if self.mode == "single":
                DP = plan.all("control derivative", _partial, P, key)
                self.dP.append(DP)
                self.offset[j] = plan.all("control trace",
                                          lambda: _real(DP.logdet_derivative(), "trace"))
        if self.mode == "native":
            self.indices = [_NATIVE_NAMES.index(k) for k in self.keys]
            self.offset[:] = plan.all("control traces", lambda: [
                _real(v, "trace") for v in np.asarray(P.gradient_traces())[self.indices]])
        plan.same(self.offset, "control traces")

    def products(self, V):
        return [_apply(self.plan, D, V) for D in self.dA]

    def correction(self, V):
        samples = np.broadcast_to(self.offset, (V.shape[1], len(self.offset))).copy()
        if self.mode == "native":
            def native():
                values = self.P.derivatives(V.copy())
                return [_validate(values[i], V.shape, self.plan.dtype) for i in self.indices]
            products = self.plan.local("native derivatives", native)
        else:
            products = [_apply(self.plan, D, V) for D in self.dP]
        for j, action in enumerate(products):
            samples[:, j] -= _columns(self.plan, V, action)
        return samples

    def forms(self, X, products):
        return np.column_stack([_columns(self.plan, X, action) for action in products])


@dataclass(frozen=True)
class GradientEstimate:
    """One row per probe, one column per parameter, in input order."""

    parameters: tuple[Any, ...]
    samples: np.ndarray
    offset: np.ndarray
    relative_residuals: np.ndarray
    seed: Optional[int]
    probe_ids: np.ndarray
    probe_kind: str

    @property
    def value(self) -> np.ndarray:
        return _mean(self.samples)

    @property
    def stderr(self) -> Optional[np.ndarray]:
        if self.seed is None or len(self.samples) < 2:
            return None
        return _stderr(self.samples)


def logdet_gradient(A, *, parameters=None, derivatives=None, P=None,
                    control_variate: bool = False, probes=16, seed: int = 0,
                    probe_start: int = 0, probe_comm=None, batch_size: int = 8,
                    tol=1.e-8, maxiter: int = 1000) -> GradientEstimate:
    """Estimate tr(A^-1 dA) for each real parameter of a positive definite A.

    Supply derivative operators keyed by parameter name, or use A.derivative.
    With a differentiable preconditioner, control_variate=True uses its
    analytic log determinant derivatives. Each probe requires one PCG solve,
    shared across all parameters. An unconverged solve raises LinAlgError.
    """
    plan = _Probes(A, probes, seed, probe_start, probe_comm, P)

    def controls():
        return (check_int(batch_size, "batch_size", 1), check_real(tol, "tol"),
                check_int(maxiter, "maxiter", 1))
    width, rt, limit = plan.all("gradient options", controls)
    plan.same((width, rt, limit), "gradient options")
    # A single-precision iterate cannot generally attain a sub-epsilon
    # residual. Keep the original operator, including its product precision.
    if rt < np.finfo(plan.dtype).eps:
        plan.dtype = np.result_type(plan.dtype, np.float64)
    diff = _Differentials(plan, A, P, parameters, derivatives, control_variate)
    solver = (krylov if plan.rows is None else distributed).pcg

    def evaluate(Z, ids):
        B, V = Z, Z
        if control_variate:
            B = _factor(plan, P, Z)
            V = _factor(plan, P, Z, True)
        X, info = solver(A, B, M=P, method="pseudo", tol=rt, maxiter=limit)
        if np.any(np.asarray(info) != 0):
            raise np.linalg.LinAlgError(f"gradient PCG did not converge for batch {ids}: {info}")
        X = X.reshape(B.shape)
        # Match PCG's true residual precision for explicit matrices. Callbacks
        # receive the actual iterate, so fixed-precision providers stay fixed.
        wide = np.result_type(X, np.float64)
        verify = X.astype(wide, copy=False) if isinstance(A, np.ndarray) or issparse(A) else X
        residual = plan.column_norms(_apply(plan, A, verify, dtype=wide) - B)
        initial = plan.column_norms(B)
        relative = residual / np.where(initial > 0., initial, 1.)
        if not np.all(relative <= rt):
            raise np.linalg.LinAlgError("gradient PCG failed independent residual verification")
        scores = diff.forms(X, diff.products(V)) + diff.correction(V)
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite derivative samples")
        return list(zip(scores, relative))

    draws, errors = zip(*plan.map_batches(width, evaluate))
    return GradientEstimate(diff.keys, np.asarray(draws), diff.offset.copy(), np.asarray(errors),
                            plan.seed if plan.kind == "random" else None,
                            np.arange(plan.count, dtype=np.int64) + plan.start, plan.kind)
