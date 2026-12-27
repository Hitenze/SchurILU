"""General eigenpairs on distributed row operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from schurilu.distributed import as_row_operator
from schurilu.eigen._eigs import _eigs

from ._row_result import RowEigResult


@dataclass
class RowGeneralEigResult(RowEigResult):
    """General eigenpairs including local rows of the right invariant basis."""

    local_schur_vectors: np.ndarray
    local_left_eigenvectors: Optional[np.ndarray]
    left_residuals: Optional[np.ndarray]
    condition_numbers: Optional[np.ndarray]

    def gather_left_vectors(self, root: int = 0) -> Optional[np.ndarray]:
        """Collectively gather the optional left eigenvectors at the root."""
        self.layout.require_same(self.local_left_eigenvectors is None, "left vector availability")
        if self.local_left_eigenvectors is None:
            raise ValueError("left eigenvectors were omitted")
        return self.layout.gather(self.local_left_eigenvectors, root=root)

    def gather_schur_vectors(self, root: int = 0) -> Optional[np.ndarray]:
        """Collectively gather the orthonormal right invariant basis."""
        return self.layout.gather(self.local_schur_vectors, root=root)


def eigs(A: Any, k: int, *, which: str = "LM", sigma: Any = None,
         left: bool = False, solve_shift: Any = None, solve_adjoint_shift: Any = None,
         shift_tol: float = 1e-8, tol: Optional[float] = None, m: Optional[int] = None,
         maxiter: int = 300, v0: Any = None, seed: int = 0,
         allow_dense: bool = False, comm: Any = None) -> RowGeneralEigResult:
    """Run `eigen.eigs` collectively with vectors stored by row.

    `A` must use a RowLayout. `v0` and both sides of each shifted solve
    hold local vector rows. Provide `solve_shift` for a shifted search
    and `solve_adjoint_shift` for the corresponding left search.
    """
    rows = as_row_operator(A, comm=comm).layout
    w, X, res, info, S, Y, lr, cond = _eigs(A, k, which, sigma, left, solve_shift,
                                            solve_adjoint_shift, shift_tol, tol, m, maxiter,
                                            v0, seed, allow_dense, rows=rows)
    return RowGeneralEigResult(w, X, res, info, rows, S, Y, lr, cond)
