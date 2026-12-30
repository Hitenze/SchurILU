import numpy as np
import pytest
from scipy.spatial.distance import cdist

import schurilu as si
from schurilu import kernels


@pytest.mark.parametrize("neighbors", [0, 1, 6, 34, 500])
@pytest.mark.parametrize("metric", ["euclidean", "scaled"])
@pytest.mark.parametrize("ties", [False, True])
def test_reference_predecessors(neighbors, metric, ties):
    rng = np.random.default_rng(107)
    X = rng.normal(size=(232, 3))
    if ties:
        X = np.round(X)
        X[70:123] = X[0]
    ell = np.array([.5, 1., 2.])
    K = kernels.matrix(X, length_scale=ell)
    skip = [23, 0, 42, 215]
    pat = kernels.neighbor_pattern(K, neighbors, landmarks=skip, workers=2, metric=metric)
    assert pat.pattern_bytes >= pat.indices.nbytes
    Y = X if metric == "euclidean" else X/ell
    dist = cdist(Y, Y)
    ids = np.setdiff1d(np.arange(len(X)), skip)
    for i, row in enumerate(pat.indices):
        if i in skip:
            assert np.all(row == -1)
            continue
        choices = ids[ids < i]
        top = choices[np.argsort(dist[i, choices], kind="stable")[:neighbors]]
        np.testing.assert_array_equal(row[row >= 0], np.r_[np.sort(top), i])
        assert pat.counts[i] == len(top)+1
    with pytest.raises(ValueError):
        pat.indices[0, 0] = 0
    pat.check(K.with_params(amplitude=2., noise=.1))
    pat.check(K.with_params(length_scale=[4., 2., 1.]))
    with pytest.raises(ValueError, match="coordinates"):
        pat.check(kernels.matrix(X[::-1]))


def test_geometry_extremes():
    X = np.random.default_rng(11).random((203, 2))
    ref = kernels.neighbor_pattern(kernels.matrix(X), 8).indices
    for p in [930, -950]:
        K = kernels.matrix(np.ldexp(X, p))
        np.testing.assert_array_equal(kernels.neighbor_pattern(K, 8).indices, ref)


@pytest.mark.parametrize("step", [1., 1.e-200])
def test_neighbor_order_with_widely_separated_coordinate_scales(step):
    # A large constant coordinate must not turn the small distances into ties.
    n = 201
    X = np.column_stack((np.full(n, 1.e200), np.arange(n) * step))
    pattern = kernels.neighbor_pattern(kernels.matrix(X), neighbors=1)
    np.testing.assert_array_equal(pattern.indices[:, 0], np.arange(n) - 1)


def test_scaled_neighbors_are_invariant_to_large_common_offset():
    X = np.column_stack((np.arange(201.), np.ones(201)))
    K = kernels.matrix(X, length_scale=[3., 4.])
    args = dict(neighbors=3, metric="scaled", landmarks=[0])
    expected = kernels.neighbor_pattern(K, **args)
    X[1:, 0] += 2.**53 - 1024
    shifted = kernels.neighbor_pattern(kernels.matrix(X, length_scale=[3., 4.]), **args)
    np.testing.assert_array_equal(shifted.indices, expected.indices)


def test_reject_bad_inputs():
    X = np.arange(10.)[:, None]
    K = kernels.matrix(X)
    for opts in [dict(neighbors=-1), dict(landmarks=[0, 0]), dict(landmarks=[10]),
                 dict(workers=0), dict(metric="unknown")]:
        with pytest.raises(ValueError):
            kernels.neighbor_pattern(K, **opts)
    with pytest.raises(ValueError):
        kernels.neighbor_pattern(kernels.matrix(X, X))
    np.testing.assert_array_equal(kernels.neighbor_pattern(K, landmarks=np.arange(10)).counts, 0)


@pytest.mark.parametrize("build", [kernels.fsai, kernels.AFN])
def test_default_neighbors_follow_the_length_scales(build):
    rng = np.random.default_rng(3)
    K = kernels.matrix(rng.random((600, 2)), kind="matern32", length_scale=[1., .05], noise=1e-2)
    b = rng.standard_normal(600)
    steps = []
    for options in ({}, dict(metric="euclidean")):
        P = build(K, **options) if build is kernels.fsai else build(K, rank=20, **options)
        norms = []
        _, info = si.pcg(K, b, M=P, tol=1e-8, maxiter=400, callback=norms.append)
        assert info == 0
        steps.append(len(norms))
    assert 2*steps[0] < steps[1]


@pytest.mark.parametrize("build", [kernels.fsai, kernels.AFN, kernels.afn])
def test_reject_the_pattern_of_other_points(build):
    X = np.random.default_rng(4).random((30, 2))
    K = kernels.matrix(X, noise=.1, length_scale=.2)
    pattern = kernels.neighbor_pattern(K, 4, landmarks=None if build is kernels.fsai else [3, 7])
    build(K.with_params(noise=.2), pattern=pattern)
    with pytest.raises(ValueError, match="coordinates"):
        build(kernels.matrix(X[::-1], noise=.1, length_scale=.2), pattern=pattern)


def test_batches_shrink_with_many_neighbors():
    X = np.random.default_rng(4).random((300, 2))
    K = kernels.matrix(X, noise=.1, length_scale=.2)
    b = np.ones(300)
    for k in (5, 299):
        P = kernels.fsai(K, k)
        np.testing.assert_allclose(P.solve(b), kernels.fsai(K, k, batch_size=9).solve(b),
                                   rtol=1e-10)
    np.testing.assert_allclose(K @ P.solve(b), b, atol=1e-10)
