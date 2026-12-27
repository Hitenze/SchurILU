# SPDX-License-Identifier: LGPL-2.1-only
"""Public eigensolver interfaces."""

import os
import numpy as np
import pytest

import schurilu as si
import schurilu.eigen as ae
from schurilu.eigen.utils import laplacian


def test_exports():
    assert si.eigen is ae
    for name in ("schurcheb", "SchurCheb", "evsl", "EigResult", "NoConvergence"):
        assert hasattr(ae, name)


def test_backend_switch():
    env = os.environ.get("SCHURILU_BACKEND", "auto").strip().lower()
    expected = "cpp" if ae.backend.compiled_available() and env not in ("python", "py", "pure") else "python"
    assert ae.get_backend() == expected
    with ae.use_backend("python"):
        assert ae.get_backend() == "python"
    assert ae.get_backend() == expected
    with pytest.raises(ValueError):
        ae.set_backend("fortran")
    if not ae.backend.compiled_available():
        with pytest.raises(ImportError):
            ae.set_backend("cpp")


def test_result_unpacks_like_eigsh():
    r = ae.EigResult(np.array([1.0, 2.0]), np.eye(2), np.zeros(2))
    w, V = r
    assert w.shape == (2,) and V.shape == (2, 2) and len(r) == 2
    assert r["eigenvalues"] is r.eigenvalues and "eigenvectors" in r
    with pytest.raises(KeyError):
        r["values"]


def test_laplacian_is_spd():
    A = laplacian(6, 5).toarray()
    assert np.allclose(A, A.T)
    assert np.linalg.eigvalsh(A).min() > 0


@pytest.mark.parametrize("kwargs, err", [
    (dict(a=1.0, b=0.0), ValueError),
    (dict(a=1.0, b=1.0), ValueError),
    (dict(neig=0), ValueError),
    (dict(krylov="lobpcg"), ValueError),
    (dict(partition="metis"), ValueError),
])
def test_schurcheb_rejects_bad_arguments(kwargs, err):
    with pytest.raises(err):
        ae.schurcheb(laplacian(8, 8), **kwargs)


def test_evsl_rejects_bad_arguments():
    A = laplacian(8, 8)
    with pytest.raises(ValueError):
        ae.evsl(A, a=0.5, b=0.1)
    with pytest.raises(ValueError):
        ae.evsl(A, M=laplacian(4, 4), a=0.1, b=0.5)
    with pytest.raises(ValueError):
        ae.evsl(A, a=0.1, b=0.5, dos="exact")
    with pytest.raises(ValueError):
        ae.evsl(A, a=0.1, b=0.5, method="FEAST")


def test_one_shared_backend():
    assert ae.backend is si.backend
    assert ae.use_backend is si.use_backend
    assert ae.set_backend is si.set_backend
    assert ae.get_backend is si.get_backend
