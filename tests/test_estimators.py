from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

from schurilu import estimators as est, kernels, lanczos_tridiagonal


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_hermitian_basis_and_probes(dtype):
    n = 9
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(n, n))
    if np.dtype(dtype).kind == "c":
        Z = Z + 1j*Z[::-1]
    H = (Z @ Z.conj().T + np.eye(n)).astype(dtype)
    tol = 1.e-4 if np.finfo(dtype).eps > 1e-9 else 1.e-11
    for fn in [np.log, np.reciprocal, np.sqrt]:
        out = est.slq(H, fn, m=n, probes="basis")
        assert out.stderr is None and out.seed is None
        np.testing.assert_allclose(out.value, fn(np.linalg.eigvalsh(H)).sum(), rtol=tol)
    for opts in [dict(probes="basis"), dict(probes=np.sqrt(n)*np.eye(n))]:
        result = est.trace(H, batch_size=4, **opts)
        np.testing.assert_allclose(result.value, np.trace(H), rtol=tol)
        assert result.stderr is None
    out = est.trace(H, batch_size=3, probes=14, seed=42)
    assert out.stderr == pytest.approx(out.samples.std(ddof=1) / np.sqrt(14))
    assert out.seed == 42
    for begin in (0, 4, 11):
        other = est.trace(H, probes=3, seed=42, probe_start=begin)
        np.testing.assert_array_equal(other.probe_ids, out.probe_ids[begin:begin+3])
        np.testing.assert_allclose(other.samples, out.samples[begin:begin+3], rtol=tol)
    assert est.trace(H, probes=1).stderr is None


@pytest.mark.parametrize("scale", [1.e-270, 1.e308])
def test_trace_and_gradient_moments_at_extreme_scales(scale):
    A = np.array([[0., scale/2], [scale/2, 0.]])
    trace = est.trace(A, probes=7, seed=0)
    grad = est.logdet_gradient(np.eye(2), derivatives={"a": A}, probes=7, seed=0)
    unit = trace.samples/scale
    expected = unit.std(ddof=1)/np.sqrt(len(unit))
    assert expected > 0.
    for result in (trace, grad):
        np.testing.assert_allclose(result.value/scale, unit.mean(), rtol=1.e-12)
        np.testing.assert_allclose(result.stderr/scale, expected, rtol=1.e-12)
    constant = est.trace(np.array([[scale]]), probes=7)
    np.testing.assert_allclose(constant.value/scale, 1.)
    assert constant.stderr == 0.


def test_preconditioned_logdet_and_offset():
    x = np.random.default_rng(3).normal(size=(13, 2))
    K = kernels.matrix(x, noise=.2, amplitude=.7, length_scale=1.3)
    H = K @ np.eye(13)
    P = kernels.nystrom(K, rank=6)
    ref = np.linalg.slogdet(H)[1]
    for prec in [None, P]:
        out = est.logdet(K, P=prec, probes="basis")
        np.testing.assert_allclose(out.value, ref, atol=1.e-10)
        assert out.offset == (0 if prec is None else P.logdet())
    partial = SimpleNamespace(solve=P.solve, factor=P.factor)
    out = est.logdet(K, P=partial, probes="basis", logdet_P=P.logdet())
    np.testing.assert_allclose(out.value, ref, atol=1.e-10)
    w = est.slq(K, np.log, P=partial, probes="basis")
    np.testing.assert_allclose(w.value, ref-P.logdet(), atol=1.e-10)
    with pytest.raises(TypeError, match="logdet"):
        est.logdet(K, P=partial)
    with pytest.raises(TypeError, match="factor"):
        est.logdet(K, P=SimpleNamespace(solve=P.solve))
    with pytest.raises(ValueError, match="factor"):
        est.logdet(K, P=SimpleNamespace(solve=P.solve, factor=lambda b, **kw: b[:-1]), logdet_P=1.)


def test_exact_factor_and_user_probes():
    n = 7
    rng = np.random.default_rng(332)
    L = np.tril(rng.normal(size=(n, n))*.1) + 2.*np.eye(n)
    H = L @ L.T
    P = SimpleNamespace(factor=lambda x, **kw: L @ x, solve=lambda x: np.linalg.solve(H, x),
                        logdet=lambda: 2*np.log(L.diagonal()).sum())
    out = est.logdet(H, P=P, probes=10)
    np.testing.assert_allclose(out.samples, P.logdet(), atol=1.e-12)
    assert out.stderr < 1e-12
    probes = np.column_stack([np.zeros(n), np.eye(n)])
    result = est.slq(H, np.sqrt, probes=probes)
    assert result.steps[0] == result.samples[0] == 0.
    np.testing.assert_allclose(result.samples.sum(), np.sqrt(np.linalg.eigvalsh(H)).sum())


def test_no_materialization_and_early_invariance():
    n = 47
    count = []

    def op(x):
        count.append(x.shape)
        return 2.*x
    A = LinearOperator((n, n), matvec=op, dtype=float)
    for fn in (est.trace, est.logdet):
        count.clear()
        out = fn(A, probes=8)
        ref = 2.*n if fn is est.trace else n*np.log(2.)
        np.testing.assert_allclose(out.samples, ref)
        assert out.stderr < 1.e-12
        assert np.max(out.steps) <= 2 and len(count) <= 16


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("reorth", [None, 0, 3])
def test_block_of_probes_agrees_with_single_lanczos_runs(dtype, reorth):
    rng = np.random.default_rng(5)
    Q = rng.normal(size=(60, 60))
    if dtype == np.complex128:
        Q = Q + 1j*rng.normal(size=(60, 60))
    Q = np.linalg.qr(Q)[0]
    A = ((Q * np.repeat([1., 2., 5., 7., 11.], 12)) @ Q.conj().T).astype(dtype)
    A[:, :] = (A + A.conj().T)/2
    # The Krylov spaces of an eigenvector, of a sum of two and of a full vector differ in size.
    V = np.column_stack([Q[:, 0], Q[:, 0] + Q[:, 20], np.zeros(60), rng.normal(size=60)])
    V = V.astype(dtype)
    wide = est.slq(A, np.sqrt, probes=V, m=30, reorth=reorth)
    alone = est.slq(A, np.sqrt, probes=V, m=30, reorth=reorth, batch_size=1)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(wide.samples, alone.samples, rtol=tol)
    for v, sample in zip(V.T, wide.samples):
        expected = lanczos_tridiagonal(A, v, m=30).quadrature(np.sqrt) if np.any(v) else 0.
        np.testing.assert_allclose(sample, expected, rtol=tol)
    assert wide.steps[2] == 0


def test_one_product_per_step():
    X = np.random.default_rng(8).random((50, 2))
    K = kernels.matrix(X, length_scale=.3, noise=.1)
    shapes = []

    class Counted(LinearOperator):
        accepts_blocks = True

        def _matvec(self, x):
            return self._matmat(x.reshape(50, 1))[:, 0]

        def _matmat(self, V):
            shapes.append(V.shape)
            return K @ V
    r = est.logdet(Counted(float, (50, 50)), probes=10, m=7, batch_size=5)
    assert shapes == [(50, 5)]*14
    np.testing.assert_allclose(r.samples, est.logdet(K, probes=10, m=7).samples, rtol=1e-12)


def test_indefinite_preconditioner():
    P = SimpleNamespace(solve=lambda x: -x, factor=lambda x, **kw: x, logdet=lambda: 0.)
    with pytest.raises(ValueError, match="positive definite"):
        est.logdet(2*np.eye(4), P=P)


def test_trace_rejects_nonhermitian_forms_and_markers():
    with pytest.raises(ValueError, match="Hermitian"):
        est.trace(1j*np.eye(3), probes="basis")
    A = LinearOperator((2, 2), matvec=lambda x: x, dtype=float)
    A.is_hermitian = np.bool_(False)
    with pytest.raises(ValueError, match="Hermitian"):
        est.trace(A)


def test_tiny_nonzero_probe_does_not_skip_quadrature():
    # The squared norm cannot be represented in the Lanczos weight.
    with pytest.raises(FloatingPointError, match="quadratic form"):
        est.slq(np.array([[1.e300]]), lambda x: x, probes=np.array([[1.e-200]]))


def test_bad_options():
    H = np.eye(4)
    with pytest.raises(np.linalg.LinAlgError):
        est.logdet(-H, probes=1)
    for probes in [0, "rademacher", np.ones((3, 2)), np.zeros((4, 0)), [[np.nan]]*4]:
        with pytest.raises(ValueError):
            est.trace(H, probes=probes)
    with pytest.raises(ValueError):
        est.logdet(H, probes="basis", probe_start=2)
    with pytest.raises(ValueError):
        est.logdet(H, m=0)
    with pytest.raises(ValueError):
        est.logdet(H, logdet_P=0.)
    with pytest.raises(ValueError):
        est.slq(H, lambda x: x+1j)
    with pytest.raises(ValueError):
        est.trace(H[:, :2])


def test_truncation_bounds_the_bias_of_few_steps():
    d = np.geomspace(1e-4, 1., 200)
    A = np.diag(d)
    exact = est.logdet(A, probes=4, m=200).value
    for m in (10, 20, 40, 80):
        r = est.logdet(A, probes=4, m=m)
        assert abs(r.value - exact) <= r.truncation + 1e-9*abs(exact)
    # Three distinct eigenvalues end the recurrence early with the exact value.
    r = est.logdet(np.diag(np.repeat([1., 2., 3.], 20)), probes=4, m=30)
    assert r.truncation == 0. and max(r.steps) <= 4
