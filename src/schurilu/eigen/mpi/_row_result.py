"""Eigenpairs whose vectors stay on the processes that own their rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterator, Optional

import numpy as np

if TYPE_CHECKING:
    from schurilu.distributed import RowLayout


@dataclass
class RowEigResult:
    """Eigenvalues and residuals on all ranks, with optional local vector rows.

    Unpacking yields `(eigenvalues, local_eigenvectors)`. Collect full vectors
    explicitly with `gather_vectors`. Diagnostics, such as the number of
    converged pairs, are meaningful only when reported by the driver.
    """

    eigenvalues: np.ndarray
    local_eigenvectors: Optional[np.ndarray]
    residuals: Optional[np.ndarray]
    info: Dict[str, Any]
    layout: RowLayout

    def __iter__(self) -> Iterator[Any]:
        yield self.eigenvalues
        yield self.local_eigenvectors

    def __len__(self) -> int:
        return len(self.eigenvalues)

    @property
    def converged(self) -> Optional[bool]:
        return self.info.get("converged")

    @property
    def nconv(self) -> Optional[int]:
        return self.info.get("nconv")

    @property
    def matvecs(self) -> Optional[int]:
        return self.info.get("matvecs")

    @property
    def restarts(self) -> Optional[int]:
        return self.info.get("restarts")

    def gather_vectors(self, root: int = 0) -> Optional[np.ndarray]:
        """Collectively assemble the eigenvectors on one rank."""
        self.layout.require_same(self.local_eigenvectors is None, "eigenvector availability")
        if self.local_eigenvectors is None:
            raise ValueError("eigenvectors were omitted from the result")
        return self.layout.gather(self.local_eigenvectors, root=root)
