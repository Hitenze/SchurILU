import numpy as np
import pytest

from schurilu import estimators as est, kernels


@pytest.mark.parametrize("base", [0, 2, 4])
@pytest.mark.parametrize("precondition", [True, False])
def test_finite_mean(base, precondition):
    m = 7
    X = np.random.default_rng(4).normal(size=(19, 2))
    A = kernels.matrix(X, noise=.15)
    P = kernels.nystrom(A, rank=6) if precondition else None
    probes = np.random.default_rng(32).normal(size=(len(X), 4))
    kwargs = dict(probes=probes, P=P)
    dist = np.arange(1, m-base+1)
    result = est.ptss_logdet(A, base=base, maxiter=m, depths=range(base+1, m+1),
                              probabilities=dist, **kwargs)
    exp = result.plan.probabilities @ result.draws
    ref = est.logdet(A, m=m, **kwargs)
    np.testing.assert_allclose(exp, ref.samples, atol=1.e-11)
    if base:
        np.testing.assert_allclose(result.baselines, est.logdet(A, m=base, **kwargs).samples)
    else:
        np.testing.assert_allclose(result.baselines, ref.offset)
    for j, k in enumerate(result.plan.depths):
        lower = est.logdet(A, m=int(k-1), **kwargs).samples if k > 1 else ref.offset
        upper = est.logdet(A, m=int(k), **kwargs).samples
        np.testing.assert_allclose(result.increments[j], upper-lower, atol=5.e-12)
    assert result.value == pytest.approx(result.draws.mean())


def test_seed_and_stopping():
    A = 2.*np.eye(8)
    params = dict(base=2, maxiter=12, nsamples=10, seed=487, probes=6)
    x = est.ptss_logdet(A, **params)
    y = est.ptss_logdet(A, **params)
    np.testing.assert_array_equal(x.plan.depths, y.plan.depths)
    np.testing.assert_allclose(x.value, 8*np.log(2.))
    np.testing.assert_allclose(x.increments, 0., atol=1e-12)
    np.testing.assert_allclose(x.plan.probabilities.sum(), 1.)
    replay = est.depth_plan(2, 12, depths=x.plan.depths, probabilities=x.plan.probabilities)
    np.testing.assert_allclose(x.plan.prob, replay.prob)
    assert replay.seed is None and x.plan.seed is not None
    assert len(np.unique(x.plan.depths)) < len(x.plan.depths)
    with pytest.raises(ValueError):
        replay.depths[0] = 1
    with pytest.raises(ValueError):
        replay.corrected(1., np.ones(1))


def test_support_is_checked():
    np.testing.assert_allclose(est.truncation_probabilities(4, 8, decay=0), .25)
    for kw in [dict(probabilities=[1, 0, 1]), dict(depths=[2]), dict(depths=[3.5]),
               dict(depths=[6]), dict(probabilities=[.5, .5])]:
        with pytest.raises(ValueError):
            est.depth_plan(2, 5, **kw)
    with pytest.raises(ValueError, match="zero probability"):
        est.truncation_probabilities(3, 100, decay=2000.)
