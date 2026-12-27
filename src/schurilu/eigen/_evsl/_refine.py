# SPDX-License-Identifier: LGPL-2.1-only
"""Optional mass-orthogonality check and Rayleigh-Ritz refinement after slicing."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.linalg as la

from schurilu.eigen._evsl._ops import column_norms


def check_refinement(value: Any) -> str:
    if not isinstance(value, str) or value not in ("none", "check", "ritz"):
        raise ValueError("refinement must be 'none', 'check' or 'ritz'")
    return value


def _measure(G: np.ndarray, values: np.ndarray, cuts: np.ndarray) -> Dict[str, float]:
    """Count both triangular parts of the Gram error, split by spectral cut."""
    ids = np.searchsorted(cuts[1:-1], values, side="right")
    err = G - np.eye(len(values))
    return {"orthogonality": float(np.linalg.norm(err)),
            "cross_slice": float(np.linalg.norm(err[ids[:, None] != ids]))}


def _rayleigh_ritz(H: np.ndarray, G: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    try:
        return la.eigh(0.5 * (H + H.conj().T), 0.5 * (G + G.conj().T))
    except np.linalg.LinAlgError:
        # Losing rank can silently change a repeated eigenvalue's multiplicity.
        return None


def refine_pairs(mode: str, A: Any, M: Any, values: np.ndarray, X: np.ndarray,
                 residuals: np.ndarray, cuts: np.ndarray, tol: float, slack: float,
                 layout: Any = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Refine only the validated, merged pairs in original coordinates.

    With a row layout, X and the products stay distributed. Small dense
    eigenproblems are solved once to make the acceptance decision collective.
    """
    report: Dict[str, Any] = dict(mode=mode, status="disabled", products=0)
    original = (values, X, residuals, report)
    if mode == "none":
        return original
    if not values.size:
        report.update(status="empty", orthogonality=0., cross_slice=0.)
        return original

    def gram(Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return Y.conj().T @ Z if layout is None else layout.dot(Y, Z)

    G = gram(X, X if M is None else M @ X)
    before = _measure(G, values, cuts)
    report.update(status="checked", **before)
    if mode == "check":
        return original
    report["before"] = before
    H = gram(X, A @ X)
    report["products"] = len(values)
    if layout is None:
        pair = _rayleigh_ritz(H, G)
    else:
        pair = layout.checked("Rayleigh-Ritz", lambda: _rayleigh_ritz(H, G)
                              if layout.rank == 0 else None)
        pair = layout.comm.bcast(pair, root=0)
    if pair is None:
        report.update(status="singular_projection")
        return original
    mu, Z = pair
    if not np.all((mu >= cuts[0] - slack) & (mu <= cuts[-1] + slack)):
        report.update(status="outside_interval")
        return original
    Y = X @ Z
    # Reapply both operators to the returned vectors. Rotations inside a
    # multiple eigenspace can spoil a previously acceptable single residual.
    MY = Y if M is None else np.array(M @ Y, copy=True)
    R = A @ Y - MY * mu
    report["products"] += len(values)
    res = column_norms(R) if layout is None else layout.column_norms(R)
    if not np.all(res < tol):
        report.update(status="residual_rejected")
        return original
    after = _measure(gram(Y, MY), mu, cuts)
    floor = 64 * np.finfo(float).eps * len(values)
    if not after["orthogonality"] <= max(before["orthogonality"], floor):
        report.update(status="orthogonality_rejected")
        return original
    report.update(status="applied", **after)
    return mu, Y, res, report
