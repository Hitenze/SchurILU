# SPDX-License-Identifier: LGPL-2.1-only
"""Result containers, warnings and errors shared by all solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Iterator, Optional, Tuple

import numpy as np

__all__ = ["EigResult", "SliceResult", "NoConvergence", "DDQualityWarning"]


@dataclass
class EigResult:
    """Eigenpairs from a solver.

    ``eigenvalues`` are ascending, or descending when the largest ones were
    requested. Column ``j`` of ``eigenvectors`` belongs to ``eigenvalues[j]``.
    Eigenvectors are in the original ordering and satisfy
    ``V.T @ M @ V = I`` (2-norm orthonormal for the standard problem).
    ``residuals[j] = ||A v_j - lam_j M v_j||_2``.

    Unpacks like :func:`scipy.sparse.linalg.eigsh`: ``w, V = result``, and
    also reads like a dict: ``result["eigenvalues"]``.
    """

    eigenvalues: np.ndarray
    eigenvectors: Optional[np.ndarray]
    residuals: Optional[np.ndarray]
    info: Dict[str, Any] = field(default_factory=dict)

    _KEYS: ClassVar[Tuple[str, ...]] = ("eigenvalues", "eigenvectors", "residuals", "info")

    def __iter__(self) -> Iterator[Any]:
        yield self.eigenvalues
        yield self.eigenvectors

    def __getitem__(self, key: str) -> Any:
        if key not in self._KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return key in self._KEYS

    def keys(self) -> Tuple[str, ...]:
        return self._KEYS

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self._KEYS else default

    def __len__(self) -> int:
        return int(self.eigenvalues.shape[0])


@dataclass
class SliceResult:
    """Per-slice record of the EVSL driver."""

    interval: Tuple[float, float]
    eigenvalues: np.ndarray
    residuals: np.ndarray
    nev_estimate: int
    filter_degree: int
    matvecs: int
    converged: bool


class NoConvergence(RuntimeError):
    """A Krylov solve stopped before it found all requested eigenpairs.

    ``partial`` holds whatever was computed (an :class:`EigResult` or ``None``).
    """

    def __init__(self, message: str, partial: Optional[EigResult] = None) -> None:
        super().__init__(message)
        self.partial = partial


class DDQualityWarning(RuntimeWarning):
    """The interval reaches the interior spectrum, so S(sigma) is not well defined."""
