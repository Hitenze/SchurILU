"""
Choose between the compiled C++ kernels and the pure-Python reference code.

schurilu ships optional compiled kernels (``schurilu._core``) for the ILU
factorizations and the triangular solves. They produce the same factors as
the pure-Python implementation. When the extension is not available (for
example on Python < 3.10, or a platform without a prebuilt wheel and no C++
compiler), schurilu falls back to pure Python automatically.

The backend can be chosen with :func:`set_backend`, the :func:`use_backend`
context manager, or the ``SCHURILU_BACKEND`` environment variable
(``auto``, ``cpp`` or ``python``).
"""

from __future__ import annotations

import contextlib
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
    # Keep explicit requests distinct for Python-only operations such as ILUTP.
    # get_backend() still resolves available kernels for the other methods.
    return key


_mode = _initial()


def compiled_available() -> bool:
    """Return True if the compiled kernels were built and import cleanly."""
    return _core is not None


def get_backend() -> str:
    """Return the backend in effect: ``'cpp'`` or ``'python'``."""
    if _mode == "python" or _core is None:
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
    global _mode
    key = _normalize(name)
    if key == "cpp" and _core is None:
        raise ImportError(
            "schurilu was installed without its compiled kernels"
        ) from _import_error
    _mode = key


@contextlib.contextmanager
def use_backend(name: str) -> Iterator[None]:
    """Context manager that temporarily selects a backend."""
    global _mode
    previous = _mode
    set_backend(name)
    try:
        yield
    finally:
        _mode = previous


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
