"""ARMS: exact settings give one-step convergence; both backends agree."""

import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import arms, backend, fgmres
from schurilu.utils import fd3d, rlap2d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _weak(n=80, seed=0):
    # Weak diagonal: ddPQ finds small B blocks and the last Schur complement needs pivoting.
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.06, random_state=rng) + sparse.diags(rng.uniform(0.2, 1.0, n))
    return A.tocsr()


def _cd(m=12):
    # Convection-diffusion: nonsymmetric, several levels.
    T = sparse.diags([-1.3, 2.0, -0.7], [-1, 0, 1], shape=(m, m))
    I = sparse.identity(m)
    return (sparse.kron(I, T) + sparse.kron(T, I)).tocsr()


MATRICES = {
    "lap2d": lambda: fd3d(8, 8),
    "fd3d_shifted": lambda: fd3d(6, 6, shift=1.0),
    "helmholtz": lambda: fd3d(6, 6, shift=-(0.8 + 0.05j), dtype=np.complex128),
    "rlap2d": lambda: rlap2d(8, 8, 1e-3, np.pi / 6),
    "cd": _cd,
    "weak0": lambda: _weak(seed=0),
    "weak1": lambda: _weak(seed=1),
    "weak2": lambda: _weak(seed=2),
}


def _exact(A, tol, nlev, last="superlu"):
    n = A.shape[0]
    return arms(A, nlev=nlev, tol_ind=tol, droptol=0.0, lfil=n, droptol_last=0.0, lfil_last=n, last=last)


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("tol", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("nlev", [1, 2, 4])
@pytest.mark.parametrize("matrix", list(MATRICES))
def test_exact_arms_one_step(backend_name, tol, nlev, matrix):
    A = MATRICES[matrix]()
    with backend.use_backend(backend_name), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = _exact(A, tol, nlev)
        b = np.ones(A.shape[0], dtype=np.result_type(A.dtype, np.float64))
        r = np.linalg.norm(b - A @ M.solve(b)) / np.linalg.norm(b)
        assert r < 1e-10
        count = [0]
        x, info = fgmres(A, b, M=M, tol=1e-10, maxiter=20, callback=lambda _: count.__setitem__(0, count[0] + 1))
    assert info == 0 and count[0] <= 1


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("drop_fill", [False, True])
@pytest.mark.parametrize("last", ["superlu", "ilut"])
@pytest.mark.parametrize("matrix", list(MATRICES))
def test_arms_backends_agree(matrix, last, drop_fill):
    A = MATRICES[matrix]()
    out = {}
    for b in BACKENDS:
        with backend.use_backend(b), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M = arms(A, nlev=3, tol_ind=0.5, droptol=1e-2, lfil=10, droptol_last=1e-3, lfil_last=20, last=last,
                     drop_fill=drop_fill)
            out[b] = (M, M.solve(np.arange(A.shape[0], dtype=float)))
    (Mp, xp), (Mc, xc) = out["python"], out["cpp"]
    assert [lv.nB for lv in Mp.levels] == [lv.nB for lv in Mc.levels]
    for a, c in zip(Mp.levels, Mc.levels):
        assert np.array_equal(a.p, c.p) and np.array_equal(a.q, c.q)
    np.testing.assert_array_equal(xp, xc)


def test_arms_input_checks():
    with pytest.raises(ValueError):
        arms(fd3d(4, 4), last="dense")
    with pytest.raises(ValueError):
        arms(sparse.csr_matrix(np.ones((2, 3))))


def test_arms_superlu_failure_falls_back(monkeypatch):
    import sys

    slu = sys.modules["schurilu.preconditioners.superlu"]
    real = slu.superlu
    A = fd3d(6, 6)

    def fail_incomplete(S, droptol=1e-4, **kw):
        if droptol:
            raise RuntimeError("Factor is exactly singular")
        return real(S, droptol=droptol, **kw)

    monkeypatch.setattr(slu, "superlu", fail_incomplete)
    with pytest.warns(RuntimeWarning, match="complete LU"):
        M = arms(A)
    assert np.allclose(A @ M.solve(np.ones(36)), 1)

    def fail_all(S, **kw):
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(slu, "superlu", fail_all)
    with pytest.warns(RuntimeWarning, match="using ILUT"):
        M = arms(A)
    assert np.isfinite(M.solve(np.ones(36))).all()
