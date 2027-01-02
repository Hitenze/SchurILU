from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from schurilu import estimators as est, kernels, lanczos_tridiagonal
from schurilu.estimators._probes import _Probes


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
        assert np.isnan(out.stderr) and out.seed is None
        np.testing.assert_allclose(out.value, fn(np.linalg.eigvalsh(H)).sum(), rtol=tol)
    for opts in [dict(probes="basis"), dict(probes=np.sqrt(n)*np.eye(n))]:
        result = est.trace(H, batch_size=4, **opts)
        np.testing.assert_allclose(result.value, np.trace(H), rtol=tol)
        assert np.isnan(result.stderr)
    out = est.trace(H, batch_size=3, probes=14, seed=42)
    assert out.stderr == pytest.approx(out.samples.std(ddof=1) / np.sqrt(14))
    assert out.seed == 42
    for begin in (0, 4, 11):
        other = est.trace(H, probes=3, seed=42, probe_start=begin)
        np.testing.assert_array_equal(other.probe_ids, out.probe_ids[begin:begin+3])
        np.testing.assert_allclose(other.samples, out.samples[begin:begin+3], rtol=tol)
    assert np.isnan(est.trace(H, probes=1).stderr)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_nonsymmetric_matrices(dtype):
    """Without the check, this upwind matrix has an estimate 30 standard errors from the value."""
    A = (2.*sparse.eye(300) - sparse.eye(300, k=-1)).tocsr().astype(dtype)
    for matrix in (A, A.toarray()):
        for solve in (est.logdet, lambda X: est.slq(X, np.log),
                      lambda X: est.logdet_gradient(X, derivatives={"a": X})):
            with pytest.raises(ValueError, match="A must be (symmetric|Hermitian)"):
                solve(matrix)
        H = matrix + matrix.conj().T
        assert np.isfinite(est.logdet(H).value)
    real = A.real.astype(float)
    assert abs(est.trace(real).value - 600.) < 5*est.trace(real).stderr


def test_rounded_entries_are_symmetric():
    """Entries computed in float32 differ from their mirror images by about 1e-7."""
    x = np.random.default_rng(0).random((200, 2))
    A = np.exp(-4*((x[:, None] - x)**2).sum(2)) + .1*np.eye(200)
    A += np.triu(3e-7*A, 1)
    exact = np.linalg.slogdet(A)[1]
    assert est.logdet(A, probes="basis", m=60).value == pytest.approx(exact, abs=1e-3)
    est.logdet_gradient(A, derivatives={"a": np.eye(200)})


def test_truncation_of_unfinished_runs():
    A = sparse.diags(np.linspace(1., 50., 60)).tocsr()
    exact = np.log(np.linspace(1., 50., 60)).sum()
    assert est.logdet(A, m=1).truncation == np.inf
    full = est.logdet(A, m=60, probes="basis")
    assert full.truncation == 0. and full.value == pytest.approx(exact)
    assert est.logdet(A, m=60, reorth=0).truncation > 0.


def test_default_batches():
    widths = []

    class Operator:
        shape, dtype, accepts_blocks = (30, 30), np.dtype(float), True

        def matvec(self, x):
            widths.append(1 if x.ndim == 1 else x.shape[1])
            return 2.*x

    est.logdet(Operator(), probes=10)
    assert max(widths) == 8
    A = np.diag(np.arange(1., 31.))
    dense, one = (est.logdet(X, probes=10, seed=1) for X in (A, sparse.csr_matrix(A)))
    np.testing.assert_allclose(one.samples, dense.samples, rtol=1e-10)
    for X, width in (A, 8), (sparse.csr_matrix(A), 1):
        widths.clear()
        est.logdet_gradient(X, derivatives={"a": Operator()}, probes=10)
        assert max(widths) == width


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


class Scaled:
    """Diagonal products that are right for a vector only, as a matrix with @ and as P."""

    shape, dtype = (3, 3), float
    d = np.array([1., 2., 8.])

    def __matmul__(self, x):
        return self.d * x

    def solve(self, x):
        return x / self.d

    def factor(self, x, inverse_transpose=False):
        return x / np.sqrt(self.d) if inverse_transpose else x * np.sqrt(self.d)

    def logdet(self):
        return float(np.log(self.d).sum())


@pytest.mark.parametrize("width", [1, 3])
def test_operators_for_one_vector(width):
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    K, Z = Q * Scaled.d @ Q.T, Q * np.sqrt(3.)
    options = dict(probes=Z, batch_size=width)
    assert est.trace(Scaled(), **options).value == pytest.approx(11.)
    assert est.logdet(Scaled(), **options).value == pytest.approx(np.log(16.))
    assert est.logdet(K, P=Scaled(), **options).value == pytest.approx(np.log(16.))
    grad = est.logdet_gradient(np.diag(Scaled.d), derivatives={"a": Scaled()}, **options)
    assert grad.value == pytest.approx([3.])


def test_pole_at_a_ritz_value_of_the_first_half():
    A = np.diag([-2., -1., 1., 2.])
    r = est.slq(A, lambda t: 1. / t, m=2, probes=np.ones((4, 1)))
    assert r.value == pytest.approx(0., abs=1e-12) and np.isinf(r.truncation)


def test_singular_to_rounding():
    with pytest.raises(np.linalg.LinAlgError, match="positive Ritz values"):
        est.logdet(np.diag([0., 1.]))
    # Small, but far above the rounding errors.
    r = est.logdet(np.diag([1e-12, 1.]), probes="basis")
    assert r.value == pytest.approx(np.log(1e-12), 1e-4)


def test_complex_forms_of_an_operator():
    """The operator gives no entries to compare, but x* A x is clearly complex."""
    A = np.diag([1., 2., 3.]) + .3j*np.eye(3)
    op = LinearOperator((3, 3), matvec=lambda x: A @ x, dtype=complex)
    for run in (est.trace, est.logdet):
        with pytest.raises(ValueError, match="Hermitian"):
            run(op)


def test_finished_probes_cost_nothing(monkeypatch):
    from schurilu.estimators import _lanczos

    counts = []
    subtract = _lanczos._Basis.subtract

    def counted(self, W, C, columns):
        counts.append(len(columns))
        return subtract(self, W, C, columns)

    monkeypatch.setattr(_lanczos._Basis, "subtract", counted)
    Z = np.ones((40, 4))
    Z[1:, 1:] = 0.    # an eigenvector, which ends after one step
    est.logdet(np.diag(np.arange(1., 41.)), probes=Z, batch_size=4, m=20)
    assert counts[0] == 4 and set(counts[2:]) == {1}


def test_factor_returns_its_work_array():
    """Solvers with work space return the same array each time."""
    class Reused(Scaled):
        work = np.empty(3)

        def factor(self, x, inverse_transpose=False):
            self.work[:] = super().factor(x, inverse_transpose)
            return self.work

    A = np.diag(Scaled.d) + .1
    for probes in ("basis", 4):
        r, expected = (est.logdet(A, P=P, probes=probes) for P in (Reused(), Scaled()))
        np.testing.assert_array_equal(r.samples, expected.samples)


def test_width_of_the_products(monkeypatch):
    """A SciPy matrix gains nothing from several columns, and the preconditioners here do."""
    widths = []
    batches = _Probes.map_batches
    monkeypatch.setattr(_Probes, "map_batches", lambda self, width, evaluate:
                        widths.append(width) or batches(self, width, evaluate))
    A = sparse.diags(np.arange(1., 9.)).tocsr()
    for run in (est.trace, est.logdet):
        run(A, probes=6)
        run(A, probes=6, batch_size=3)
        run(A.toarray(), probes=6)
    assert widths == [1, 3, 8]*2

    K = kernels.matrix(np.random.default_rng(8).random((40, 2)), length_scale=.3, noise=.1)
    P = kernels.nystrom(K, rank=5)
    apply = type(P)._apply
    monkeypatch.setattr(type(P), "_apply", lambda self, b, mode:
                        widths.append((mode, *np.shape(b)[1:])) or apply(self, b, mode))
    widths.clear()
    est.logdet(K, P=P, probes=6)
    assert ("factor", 6) in widths and ("factor",) not in widths and ("factor", 1) not in widths
