from __future__ import annotations

import contextlib
import os
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Iterator, Optional

import numpy as np

__all__ = ["get_backend", "set_backend", "use_backend", "compiled_available"]

_VALID = ("auto", "cpp", "python")

_import_error: Optional[BaseException] = None
try:
    from schurilu import _core
except ImportError as exc:
    if not TYPE_CHECKING:
        _core = None
    _import_error = exc

_executor: ContextVar[Any] = ContextVar("schurilu_executor", default=None)

_SUPPORTED = frozenset(
    np.dtype(t) for t in (np.float32, np.float64, np.complex64, np.complex128)
)


def _normalize(name: str) -> str:
    key = str(name).strip().lower()
    aliases = {"c++": "cpp", "compiled": "cpp", "py": "python", "pure": "python"}
    key = aliases.get(key, key)
    if key not in _VALID:
        raise ValueError(f"backend must be one of {_VALID}, got {name!r}")
    return key


_default = os.environ.get("SCHURILU_BACKEND", "auto")
_mode: ContextVar[Optional[str]] = ContextVar("schurilu_backend", default=None)


def compiled_available() -> bool:
    return _core is not None


def get_backend() -> str:
    """Return the active backend name."""
    return _resolve()


def _resolve(name=None, dtype=None) -> str:
    if name is None:
        name = _mode.get() or _default
    key = _validate(name)
    if key == "python" or _core is None:
        return "python"
    if dtype is None or np.dtype(dtype) in _SUPPORTED:
        return "cpp"
    if key == "cpp":
        raise TypeError(f"C++ kernels do not support dtype {dtype}")
    return "python"


def set_backend(name: str) -> None:
    """Set the default backend."""
    global _default
    _default = _validate(name)


def _validate(name: str) -> str:
    key = _normalize(name)
    if key == "cpp" and _core is None:
        raise ImportError(
            "schurilu was installed without its compiled kernels"
        ) from _import_error
    return key


@contextlib.contextmanager
def use_backend(name: str) -> Iterator[None]:
    """Select the backend for the current context."""
    token = _mode.set(_validate(name))
    try:
        yield
    finally:
        _mode.reset(token)


def _use_compiled(dtype, name=None) -> bool:
    return _resolve(name, dtype) == "cpp"


def _csr_args(A) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indptr = A.indptr
    indices = A.indices
    if indptr.dtype != indices.dtype or indptr.dtype not in (np.int32, np.int64):
        indptr = indptr.astype(np.int64)
        indices = indices.astype(np.int64)
    return (
        np.ascontiguousarray(indptr),
        np.ascontiguousarray(indices),
        np.ascontiguousarray(A.data),
    )


def _runtime():
    execution = _executor.get()
    return execution.runtime if execution is not None else None


def _factorize(name, A, nB, *options):
    execution = _executor.get()
    if execution is not None:
        return execution.factorize(name, A, nB, *options)
    return getattr(_core, name)(*_csr_args(A), A.shape[0], int(nB), *options)
