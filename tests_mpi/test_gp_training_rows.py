"""One optimizer, shared physical trial points and collective failure paths."""

import warnings

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from schurilu import estimators, gp, kernels
from schurilu.distributed import RowLayout
from schurilu.gp._common import options
from schurilu.gp._training import objective, train


def systems(K, Y):
    return [(K, Y)]


def problem():
    rows = RowLayout.from_global_size(6)
    X = np.linspace(-1., 1., 6)[:, None]
    y = np.sin(3.*X)
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=.9, noise=.3)
    return K, X, y


def test_distributed_scores_against_dense():
    K, X, y = problem()
    rows = K.layout
    opts = options(K, 3, None, 1.e-10, 50, 9)
    result = objective(K, rows.local(y), systems, opts,
                       dict(probes="basis", m=len(X), control_variate=True))
    rows.require_same(result, "scores")
    A = np.exp(-.5*((X-X.T)/K.length_scale)**2) + K.noise*np.eye(len(X))
    weight = np.linalg.solve(A, y)
    value = .5*((y*weight).sum()+np.linalg.slogdet(A)[1]+len(X)*np.log(2.*np.pi))
    np.testing.assert_allclose(result.loss, value, atol=1.e-8)
    dnoise = .5*(np.trace(np.linalg.inv(A))-np.sum(weight**2))
    np.testing.assert_allclose(result.gradient[-1], dnoise, atol=1.e-8)


def test_training_trials_and_bound():
    K, X, y = problem()
    rows = K.layout
    seen = []

    def factory(A):
        seen.append(A.length_scale)
        return lambda x: x

    opts = options(K, None, factory, 1.e-10, 50, 19)
    config = dict(parameters=["length_scale"], bounds={"length_scale": (.25, 1.5)},
                  max_steps=2, probes="basis")
    fitted, result = train(K, rows.local(y), systems, opts, config)
    rows.require_same((result, seen), "training history")
    assert len(seen) == len(result.history) > 1
    assert result.final.loss < result.initial.loss and result.iterations <= 2
    assert all(.25 <= value <= 1.5 for value in seen)
    assert result.final.values[0] == fitted.length_scale and K.length_scale == .9


def test_worker_error_during_line_search():
    K, _, y = problem()
    rows = K.layout
    called = []

    def bad(A):
        called.append(1)
        if rows.rank == rows.size-1 and len(called) == 2:
            raise ValueError("injected factory failure")
        return lambda x: x

    opts = options(K, None, bad, 1.e-10, 30, 19)
    config = dict(parameters=["length_scale"], max_steps=2, probes=2)
    with pytest.raises(ValueError, match="injected"):
        train(K, rows.local(y), systems, opts, config)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            train(K, rows.local(y), systems, opts, config if rows.rank else False)
    assert rows.sum(1) == rows.size


def test_solve_that_fails_on_one_rank_during_line_search():
    K, _, y = problem()
    rows = K.layout
    called = []

    def factory(A):
        called.append(1)
        if rows.rank == rows.size-1 and len(called) == 2:
            raise np.linalg.LinAlgError("injected singular factor")
        return lambda x: x

    opts = options(K, None, factory, 1.e-10, 50, 19)
    config = dict(parameters=["length_scale"], probes="basis")
    fitted, result = train(K, rows.local(y), systems, opts, config)
    rows.require_same((result, len(called)), "training history")
    assert result.converged and result.final.loss < result.initial.loss
    (values, reason), = result.failures
    assert "injected" in reason and len(called) == len(result.history) + 1


def test_warning_as_an_error_is_raised_by_all():
    K, X, y = problem()
    config = dict(parameters="amplitude", bounds={"amplitude": (.99, 1.01)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises((RuntimeError, RuntimeWarning), match="bound of amplitude"):
            gp.fit_regressor(K, K.layout.local(y), optimize=config)


@pytest.mark.parametrize("name", ["opts", "fitting", "unknown"])
def test_wrong_option_on_one_rank(name):
    K, X, y = problem()
    with pytest.raises(TypeError, match=name):
        gp.regression_loss(K, K.layout.local(y), **({name: 1} if K.layout.rank == 0 else {}))


def test_preconditioner_of_each_process_is_not_used_for_the_determinant():
    K, X, y = problem()
    rows = K.layout

    class Local:
        """Twice the identity, whose determinant here counts only the rows of the process."""
        def solve(self, x):
            return x/2.
        matvec = solve

        def factor(self, x, inverse_transpose=False):
            return x/2.**.5 if inverse_transpose else x*2.**.5

        def logdet(self):
            return np.log(2.)

    options = dict(probes="basis", m=6)
    loss = gp.regression_loss(K, rows.local(y), preconditioner=lambda A: Local(), **options).loss
    np.testing.assert_allclose(loss, gp.regression_loss(K, rows.local(y), **options).loss)
    with pytest.raises(TypeError, match="layout"):
        estimators.logdet(K, P=Local())
