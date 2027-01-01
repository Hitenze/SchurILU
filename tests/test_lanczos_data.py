import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, lil_matrix
from scipy.sparse.linalg import splu

import schurilu as si


@pytest.fixture(params=["python"] + (["cpp"] if si.backend.compiled_available() else []))
def backend(request):
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("reorth", [None, 0, 1, 3, 5])
def test_moments_and_prefixes(backend, dtype, reorth):
    rng = np.random.default_rng(1234)
    X = rng.normal(size=(20, 20))
    if np.dtype(dtype).kind == "c":
        X = X + 1j * rng.normal(size=X.shape)
    A = (X @ X.conj().T / 20 + np.eye(20)).astype(dtype)
    v = (2 * X[:, 1]).astype(dtype)
    inv = np.linspace(1., 1.3, len(A)).astype(dtype)
    calls = []
    def p(x):
        calls.append(1)
        return x * inv
    r = si.lanczos_tridiagonal(A, v, p, m=10, backend=backend, reorth=reorth)
    assert r.steps == 10 and r.reason == "steps" and len(calls) == 10
    assert r.backend == backend and r.reorth == (10 if reorth is None else reorth)
    assert r.d.dtype == np.finfo(dtype).dtype and r.e.dtype == r.d.dtype
    err = 8e-5 if np.finfo(dtype).eps > 1e-10 else 1e-12
    np.testing.assert_allclose(r.weight, np.vdot(v, inv*v).real, rtol=err)
    expected = np.vdot(inv*v, A @ (inv*v)).real
    for k in range(1, r.steps + 1):
        w, weights = r.nodes_weights(k)
        assert w.shape == weights.shape == (k,)
        np.testing.assert_allclose(weights.sum(), 1., atol=err)
        tridiag = np.diag(r.d[:k]) + np.diag(r.e[:k-1], 1) + np.diag(r.e[:k-1], -1)
        mu, U = eigh(tridiag)
        np.testing.assert_allclose(r.quadrature(np.log, k, normalized=True),
                                   U[0]**2 @ np.log(mu), atol=err)
        np.testing.assert_allclose(r.quadrature(lambda x: x, k=k), expected, rtol=err)
    if reorth is None:
        np.testing.assert_allclose(w, si.planczos(A, v, p, 10, backend=backend), rtol=err)


def test_breakdown_prefix_and_validation(backend):
    r = si.lanczos_tridiagonal(np.eye(5), [1., 0., 0., 0., 0.], backend=backend)
    assert r.steps == 1 and r.reason == "invariant_subspace"
    assert r.weight == 1. and r.e.size == 0
    assert r.quadrature(np.log) == 0
    with pytest.raises(ValueError, match="steps"):
        r.nodes_weights(2)
    with pytest.raises(ValueError, match="one number"):
        r.quadrature(lambda w: w[0])
    with pytest.raises(ValueError, match="finite"):
        r.quadrature(lambda w: w + np.inf)
    for v, opts, exc in [(np.ones(3), dict(reorth=-1), ValueError),
                         (np.ones(3), dict(reorth=True), TypeError),
                         (np.ones(3), dict(m=0), ValueError),
                         (np.ones(3), dict(M=lambda x: -x), ValueError),
                         (np.ones(3) * 1e280, {}, FloatingPointError),
                         (np.zeros(3), {}, ValueError),
                         (np.ones(0), {}, ValueError)]:
        with pytest.raises(exc):
            si.lanczos_tridiagonal(np.eye(len(v)), v, backend=backend, **opts)


@pytest.mark.parametrize("e", [-600, 600])
def test_scaling_of_weight_and_spectrum(backend, e):
    A = np.diag([1., 2., 4.]) * (2.**-e)
    P = np.diag([2., 3., 5.]) * (2.**e)
    v = np.array([1., 2., -1.]) * (2.**(-e//2))
    r = si.lanczos_tridiagonal(A, v, P, backend=backend)
    np.testing.assert_allclose(r.weight, 19.)
    np.testing.assert_allclose(r.nodes_weights()[0], [2., 6., 20.], atol=1e-12)
    assert r.reason == "dimension"
    np.testing.assert_allclose(r.quadrature(np.reciprocal), 1 + 2 + .25, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("method", [si.planczos, si.lanczos_tridiagonal])
def test_quadratic_form_must_be_real(backend, dtype, method):
    x = np.array([1., 2.j, -3.j, 1.], dtype=dtype)
    A = np.eye(len(x), dtype=dtype)
    with pytest.raises(ValueError, match="A must be Hermitian"):
        method((1.+.3j)*A, x, m=1, backend=backend)
    with pytest.raises(ValueError, match="M must be Hermitian"):
        method(A, x, M=(1.+.2j)*A, m=1, backend=backend)
    with pytest.raises(ValueError, match="M must be Hermitian"):
        method(A, x, M=lambda b: b*(1.+.6j), m=1, backend=backend)
    # Do not reject an indefinite Hermitian form with cancelling real parts.
    B = np.diag([1., 2., -1., 0.]).astype(dtype)
    method(B, x, m=2, backend=backend)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("method", [si.planczos, si.lanczos_tridiagonal])
def test_start_in_small_eigenspaces(backend, dtype, method):
    # The products are rounding errors with an arbitrary phase.
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.normal(size=(30, 30)) + 1j*rng.normal(size=(30, 30)))[0]
    for small in (0., 10*np.finfo(dtype).eps):
        A = (Q * np.r_[small, np.linspace(-1., 1., 29)]) @ Q.conj().T
        P = (Q * np.r_[max(small, 1e-4), np.linspace(1., 2., 29)]) @ Q.conj().T
        for scale in (1., 2.**100):
            args = scale*A.astype(dtype), Q[:, 0].astype(dtype)
            eigs = method(*args, m=1, backend=backend)
            eigs = eigs if method is si.planczos else eigs.d
            assert abs(eigs[0]) < 100*np.finfo(dtype).eps*scale
            method(*args, P.astype(dtype), m=2, backend=backend)


@pytest.mark.parametrize("dtype,condition", [(np.complex64, 1e7), (np.complex64, 2e7),
                                             (np.complex128, 1e15)])
def test_solves_with_ill_conditioned_matrices(backend, dtype, condition):
    for seed in range(8):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.normal(size=(60, 60)) + 1j*rng.normal(size=(60, 60)))[0]
        A = (Q * np.geomspace(1./condition, 1., 60)) @ Q.conj().T
        A = ((A + A.conj().T)/2).astype(dtype)
        b = (rng.normal(size=60) + 1j*rng.normal(size=60)).astype(dtype)
        lu = splu(csc_matrix(A))
        ritz = si.planczos(A, b, lu, m=20, backend=backend)
        np.testing.assert_allclose(ritz, 1., atol=20.*condition*np.finfo(dtype).eps)
        for op, M in ((np.eye(60, dtype=dtype), lu), (lu.solve, None)):
            si.lanczos_tridiagonal(op, b, M, m=20, backend=backend)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("wrap", [np.asarray, csc_matrix, lil_matrix])
def test_explicit_matrix_that_is_not_hermitian(backend, dtype, wrap):
    # The quadratic forms of a large random skew part average out.
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(2, 200, 200))
    H = X @ X.T/200 + np.eye(200)
    b, eye = np.ones(200, dtype=dtype), np.eye(200, dtype=dtype)
    skew = 1j*(Y + Y.T)*np.linalg.norm(H)/np.linalg.norm(Y + Y.T)
    for size, fails in ((.1, True), (.01, False)):
        op = wrap((H + size*skew).astype(dtype))
        for name, args in (("A", (op, b)), ("M", (eye, b, op))):
            if fails:
                with pytest.raises(ValueError, match=f"{name} must be Hermitian"):
                    si.planczos(*args, m=3, backend=backend)
            else:
                si.planczos(*args, m=3, backend=backend)


def test_complex_operator_with_a_wrong_shape():
    b, eye = np.ones(3, dtype=complex), np.eye(3, dtype=complex)
    wide = np.ones((3, 4), dtype=complex)
    for args in ((wide, b), (csc_matrix(wide), b), (eye, b, wide)):
        with pytest.raises(ValueError, match="must have shape|mismatch"):
            si.planczos(*args, m=1)


def test_lanczos_checks_declared_symmetry(backend):
    from scipy.sparse.linalg import LinearOperator
    A = LinearOperator((3, 3), matvec=lambda x: x, dtype=float)
    A.is_symmetric = False
    with pytest.raises(ValueError, match="A must be Hermitian"):
        si.lanczos_tridiagonal(A, np.ones(3), m=1, backend=backend)


@pytest.mark.parametrize("method", [si.planczos, si.lanczos_tridiagonal])
@pytest.mark.parametrize("dtype,flag", [(float, False), (np.dtype(float), np.bool_(False))])
def test_lanczos_accepts_numpy_metadata_before_actions(backend, method, dtype, flag):
    def forbidden(x):
        raise AssertionError("invalid metadata must be checked before products")

    forbidden.dtype = dtype
    forbidden.is_symmetric = flag
    x = np.ones(3)
    with pytest.raises(ValueError, match="A must be Hermitian"):
        method(forbidden, x, m=1, backend=backend)
    with pytest.raises(ValueError, match="M must be Hermitian"):
        method(np.eye(3), x, M=forbidden, m=1, backend=backend)
    forbidden.dtype = complex
    forbidden.is_hermitian = np.bool_(False)
    with pytest.raises(ValueError, match="A must be Hermitian"):
        method(forbidden, x, m=1, backend=backend)

    def hermitian(v):
        return np.array([v[0] + 1j*v[1], v[1] - 1j*v[0], v[2]])

    hermitian.dtype = complex
    hermitian.is_hermitian = True
    hermitian.is_symmetric = False
    method(hermitian, x, m=1, backend=backend)
