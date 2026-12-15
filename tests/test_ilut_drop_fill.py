"""ilut(drop_fill=True): skips small new fill during elimination."""

import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, ilut
from schurilu.utils import fd3d, rlap2d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _random(n, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.15, random_state=rng, format="csr")
    if complex_:
        A = A + 1j * sparse.random(n, n, density=0.1, random_state=rng, format="csr")
    return (A + sparse.diags(rng.uniform(1, 3, n))).tocsr()


def _factors(A, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ilut(A, **kw)
    return [r.L.toarray(), r.D, r.U.toarray()] + ([r.S.toarray()] if r.S is not None else [])


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("A", [fd3d(6, 6), rlap2d(6, 6, 1e-2, np.pi / 6), _random(40, 1), _random(30, 2, True)],
                         ids=["lap", "rlap", "rand", "complex"])
@pytest.mark.parametrize("nB", [None, 20])
def test_drop_fill_exact_at_droptol_zero(backend_name, A, nB):
    n = A.shape[0]
    with backend.use_backend(backend_name):
        r = ilut(A, droptol=0.0, lfil=n, nB=nB, drop_fill=True)
        x = r.solve(np.ones(n))
    if nB is None:
        assert np.linalg.norm(A @ x - 1) < 1e-10 * np.sqrt(n)
    else:
        L, U, Ad = r.L.toarray(), r.U.toarray(), A.toarray()
        Ub = U[:nB].copy()
        Ub[:, :nB] += np.diag(1 / r.D[:nB])
        top = (np.eye(nB) + L[:nB, :nB]) @ Ub
        bottom = L[nB:, :nB] @ Ub
        bottom[:, nB:] += r.S.toarray()
        np.testing.assert_allclose(top, Ad[:nB], atol=1e-12)
        np.testing.assert_allclose(bottom, Ad[nB:], atol=1e-12)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_drop_fill_reduces_fill(backend_name):
    A = fd3d(30, 30)
    with backend.use_backend(backend_name):
        a = ilut(A, droptol=1e-2, lfil=40)
        b = ilut(A, droptol=1e-2, lfil=40, drop_fill=True)
    assert b.nnz <= a.nnz


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("seed", range(40))
def test_drop_fill_backends_agree(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 50))
    A = _random(n, seed, complex_=bool(seed % 4 == 3))
    kw = dict(droptol=[0.05, 0.1, 0.02][: 1 + seed % 3], lfil=int(rng.integers(2, 10)),
              nB=int(rng.integers(0, n + 1)), modified=bool(seed % 2), drop_fill=True)
    out = {}
    for b in BACKENDS:
        with backend.use_backend(b):
            out[b] = _factors(A, **kw)
    for p, c in zip(out["python"], out["cpp"]):
        np.testing.assert_array_equal(p, c)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_default_unchanged(backend_name):
    A = _random(40, 5)
    with backend.use_backend(backend_name):
        a = _factors(A, droptol=0.05, lfil=5, nB=25)
        b = _factors(A, droptol=0.05, lfil=5, nB=25, drop_fill=False)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
