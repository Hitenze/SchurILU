"""Select C++ or Python kernels for the current thread or async task."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import os
from typing import Iterator, Optional

import numpy as np

__all__ = ["get_backend", "set_backend", "use_backend", "compiled_available"]

_VALID = ("auto", "cpp", "python")

_core = None
_import_error: Optional[BaseException] = None
try:  # pragma: no cover - depends on how the package was built
    from schurilu import _core  # type: ignore[attr-defined, no-redef]
except ImportError as exc:  # pragma: no cover
    _import_error = exc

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


def _initial() -> str:
    env = os.environ.get("SCHURILU_BACKEND", "auto")
    try:
        key = _normalize(env)
    except ValueError:
        key = "auto"
    return key


_mode = ContextVar("schurilu_backend", default=_initial())


def compiled_available() -> bool:
    """Return True if the compiled kernels were built and import cleanly."""
    return _core is not None


def get_backend() -> str:
    """Return the backend in effect: ``'cpp'`` or ``'python'``."""
    if _mode.get() == "python" or _core is None:
        return "python"
    return "cpp"


def set_backend(name: str) -> None:
    """
    Select the backend for subsequent calls.

    Parameters
    ----------
    name : {'auto', 'cpp', 'python'}
        ``'auto'`` uses the compiled kernels when available. ``'cpp'``
        requires them and raises ImportError if they are missing.
        ``'python'`` always uses the pure-Python reference code.
    """
    _mode.set(_validate(name))


def _validate(name: str) -> str:
    key = _normalize(name)
    if key == "cpp" and _core is None:
        raise ImportError(
            "schurilu was installed without its compiled kernels"
        ) from _import_error
    return key


@contextlib.contextmanager
def use_backend(name: str) -> Iterator[None]:
    """Context manager that temporarily selects a backend."""
    token = _mode.set(_validate(name))
    try:
        yield
    finally:
        _mode.reset(token)


def _use_compiled(dtype) -> bool:
    return get_backend() == "cpp" and np.dtype(dtype) in _SUPPORTED


def _csr_args(A):
    """CSR arrays with matching index dtypes, contiguous, for the kernels."""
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
