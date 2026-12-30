"""Explicit contracts for user-supplied covariance blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Tuple

import numpy as np

from schurilu._params import check_int


@dataclass(frozen=True, eq=False)
class CustomKernel:
    """Describe a pointwise signal callback and the partials it implements.

    The callback receives X and Y blocks in (samples, coordinates) order and
    the keyword length_scale. It returns a full (len(X), len(Y)) signal block
    without amplitude or observation noise. Derivative callbacks additionally
    receive axis when differentiating a coordinate or an individual ARD scale.
    Inputs and outputs use one of the declared dtypes. The engine determines
    whether they are NumPy arrays or CPU Torch tensors.
    """

    evaluate: Callable[..., Any]
    symmetric: bool
    smoothness: int = 0
    dtypes: Tuple[Any, ...] = (np.float64,)
    derivatives: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    engine: str = "scipy"
    name: str = "custom"

    def __post_init__(self):
        if not callable(self.evaluate):
            raise TypeError("evaluate must be callable")
        if not isinstance(self.symmetric, bool):
            raise TypeError("symmetric must be a boolean")
        if self.engine not in ("scipy", "torch"):
            raise ValueError("custom kernel engine must be 'scipy' or 'torch'")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string")
        order = check_int(self.smoothness, "smoothness")
        dtypes = tuple(np.dtype(t) for t in self.dtypes)
        allowed = (np.dtype(np.float32), np.dtype(np.float64))
        if not dtypes or any(t not in allowed for t in dtypes):
            raise ValueError("declare at least one of float32 and float64")
        partials = dict(self.derivatives)
        for key, fn in partials.items():
            if not isinstance(key, str) or not key.strip() or key in ("amplitude", "noise"):
                raise ValueError(f"invalid or reserved derivative name {key!r}")
            if not callable(fn):
                raise TypeError(f"derivative {key!r} must be callable")
            required = {"x": 1, "y": 1, "xy": 2}.get(key, 0)
            if order < required:
                raise ValueError(f"derivative {key!r} requires smoothness >= {required}")
        object.__setattr__(self, "dtypes", dtypes)
        object.__setattr__(self, "derivatives", MappingProxyType(partials))

    def __reduce__(self):
        return (CustomKernel, (self.evaluate, self.symmetric, self.smoothness,
                               self.dtypes, dict(self.derivatives), self.engine, self.name))

    def _block(self, op, rows, cols):
        x, y = op.X[rows], op.Y[cols]
        shape = len(x), len(y)
        if op.derivative_name == "noise" or not op.amplitude:
            return np.zeros(shape, dtype=op.dtype)
        fn = self.derivatives.get(op.derivative_name, self.evaluate)
        kwargs = {} if op.derivative_axis is None else {"axis": op.derivative_axis}
        if self.engine == "torch":
            import torch

            # Copies prevent an in-place callback from modifying a snapshot.
            tx = torch.from_numpy(x.copy())
            ty = torch.from_numpy(y.copy())
            with torch.no_grad(), torch.autocast("cpu", enabled=False):
                result = fn(tx, ty, length_scale=tx.new_tensor(op.length_scale), **kwargs)
            if (not isinstance(result, torch.Tensor) or result.device.type != "cpu"
                    or result.requires_grad):
                raise TypeError(f"{self.name} must return a detached CPU tensor")
            result = result.numpy()
        else:
            result = fn(x, y, length_scale=op.length_scale, **kwargs)
        values = np.asarray(result)
        if values.shape != shape:
            raise ValueError(f"{self.name} must return shape {shape}, got {values.shape}")
        if values.dtype != op.dtype:
            raise TypeError(f"{self.name} must return {op.dtype}, got {values.dtype}")
        # The caller can reuse its output, or return a view or a read-only array.
        out = np.array(values, order="C", copy=True)
        factor = 2. * op.amplitude if op.derivative_name == "amplitude" else op.amplitude**2
        out *= factor
        if not np.isfinite(out).all():
            raise ValueError(f"{self.name} returned non-finite kernel values")
        return out
