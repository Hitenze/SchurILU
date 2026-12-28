"""Selected PCG iterates must match independently truncated solves."""
import numpy as np
import pytest
import schurilu as si


@pytest.fixture(params=["python"] + (["cpp"] if si.backend.compiled_available() else []))
def backend(request):
    return request.param


@pytest.mark.parametrize("width", [None, 1, 5, 13])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
def test_fixed_depth_and_expectation(backend, width, dtype):
    rng = np.random.default_rng(48)
    a = np.geomspace(.5, 80., 42).astype(dtype)
    A = np.diag(a)
    b = rng.normal(size=(42, width or 1)).astype(dtype)
    if np.iscomplexobj(b):
        b += 1j * rng.normal(size=b.shape)
    if width is None:
        b = b[:, 0]
    elif width > 1:
        b[:, 1] = 0.
        b[1:, 2] = 0.
    ids = [5, 6, 3, 4, 6]
    weights = [1., 2., 3., 4.]
    s = si.pcg_snapshots(A, b, base=2, maxiter=6, depths=ids, probabilities=weights,
                         tol=1e-6, backend=backend)
    assert s.x_base.shape == b.shape
    assert s.x_diff.shape == (5,) + b.shape == s.x_prev.shape
    np.testing.assert_allclose(s.prob, [.3, .4, .1, .2, .4])
    sols = {j: si.pcg(A, b, method="pseudo", maxiter=j, tol=1e-6, backend=backend)[0]
            .reshape(b.shape) for j in range(2, 7)}
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(s.x_base, sols[2], atol=tol)
    for i, j in enumerate(ids):
        np.testing.assert_allclose(s.x_prev[i], sols[j-1], atol=tol)
        np.testing.assert_allclose(s.x_diff[i], sols[j]-sols[j-1], atol=tol)
    mean = s.x_base + sum(s.prob[i] * (s.x_diff[i] / s.prob[i]) for i in range(4))
    np.testing.assert_allclose(mean, sols[6], atol=tol)
    if width and width > 1:
        assert s.steps[1] == 0 and s.steps[2] == 1
        assert np.count_nonzero(s.x_diff[:, :, 1:3]) == 0


def test_cap_sampling_and_no_repeated_solves(backend):
    calls = []
    def product(x):
        calls.append(x.shape)
        return np.arange(1., 26.) * x
    b = np.ones(25)
    s = si.pcg_snapshots(product, b, base=0, maxiter=20, depths=[1, 2, 3, 4, 5, 5],
                         backend=backend)
    assert s.steps.tolist() == [5]
    assert 5 <= len(calls) <= 7
    assert not s.x_base.any() and not s.x_prev[0].any()
    one = si.pcg_snapshots(np.eye(25), b, base=0, maxiter=4, depths=[1, 2, 3, 4],
                           backend=backend)
    np.testing.assert_allclose(one.estimate(), b)
    args = dict(base=3, maxiter=14, nsamples=20, seed=19, backend=backend)
    first = si.pcg_snapshots(product, b, **args)
    second = si.pcg_snapshots(product, b, **args)
    np.testing.assert_array_equal(first.samples, second.samples)
    assert np.all((3 < first.samples) & (first.samples <= 14))
    with pytest.raises(np.linalg.LinAlgError):
        si.pcg_snapshots(-np.eye(4), np.ones(4), base=0, maxiter=3, backend=backend)


@pytest.mark.parametrize("opts", [
    dict(base=1, maxiter=1), dict(depths=[2]), dict(depths=8), dict(depths=[3.]),
    dict(depths=[4], nsamples=2), dict(probabilities=[1., 2.]),
    dict(probabilities=[1., 0., 2.]), dict(probabilities=[1., np.nan, 3.]),
])
def test_bad_samples(opts):
    with pytest.raises(ValueError):
        si.pcg_snapshots(np.eye(4), np.ones(4), **dict({"base": 2, "maxiter": 5}, **opts))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_depths_past_convergence(dtype, backend):
    eps = np.finfo(dtype).eps
    for n in (1, 3, 10, 30):
        for condition in (10., 1.e3):
            rng = np.random.default_rng(n)
            Z = rng.normal(size=(n, n))
            if dtype is np.complex128:
                Z = Z + 1j*rng.normal(size=(n, n))
            Q = np.linalg.qr(Z)[0]
            A = (Q*np.geomspace(1., condition, n)) @ Q.conj().T
            A = ((A + A.conj().T)/2).astype(dtype)
            b = rng.normal(size=(n, 2)).astype(dtype)
            s = si.pcg_snapshots(A, b, base=2, maxiter=5000, depths=[1000, 5000], backend=backend)
            assert condition > 10. or np.all(s.info == 0)
            limit = 1.e2*condition*eps*np.linalg.norm(b, axis=0)
            # Rounding can keep the residual above tol. The iterate stays accurate.
            for x in (*s.x_prev, *(s.x_prev + s.x_diff)):
                assert np.all(np.linalg.norm(A @ x - b, axis=0) < limit)
