"""Distributed GP classification with local labels and local test points."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.gp._classification import fit_classifier


@pytest.mark.parametrize("count", [2, 3])
def test_local_class_subsets_match_serial(count):
    rows = RowLayout.from_global_size(count*4)
    test = RowLayout.from_global_size(3)
    X = np.linspace(-1., 1., rows.n)[:, None]
    Z = np.array([[-.8], [.2], [.95]])
    labels = np.repeat(["first", "second", "third"][:count], 4)
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=.33, noise=.02, block_size=4)
    model = fit_classifier(K, labels[rows.rows], rank=3, tol=1.e-10, seed=7)
    p = model.predict(test.local(Z), batch_size=2, samples=53)
    rows.require_same(p.info, "GPC diagnostics")
    assert p.mean.shape == (test.nloc, count)
    assert p.info["solves"] == 3*count
    serial = fit_classifier(kernels.matrix(X, length_scale=.33, noise=.02), labels,
                            rank=3, tol=1.e-10, seed=7)
    expected = serial.predict(Z, batch_size=3, samples=53)
    np.testing.assert_array_equal(p.labels, expected.labels[test.rows])
    np.testing.assert_allclose(model.coefficients, rows.local(serial.coefficients), atol=1.e-9)
    for name in ("mean", "variance", "probabilities", "probability_error"):
        np.testing.assert_allclose(getattr(p, name), test.local(getattr(expected, name)),
                                   atol=1.e-9)


def test_empty_rank_labels_and_failures():
    comm = MPI.COMM_WORLD
    rows = RowLayout.from_local_size(6 if not comm.rank else 0)
    X = np.arange(rows.start, rows.stop)[:, None]
    K = kernels.matrix(X, layout=rows)
    labels = ["odd", "even"]*3 if rows.nloc else []
    model = fit_classifier(K, labels)
    np.testing.assert_array_equal(model.classes, ["even", "odd"])
    with pytest.raises(ValueError, match="local labels"):
        fit_classifier(K, labels[:-1])
    with pytest.raises(ValueError, match="alpha"):
        fit_classifier(K, labels, alpha=0. if not rows.rank else .1)

    def factory(A):
        if rows.rank == rows.size-1:
            raise ValueError("injected")
        return lambda x: x

    with pytest.raises(ValueError, match="injected"):
        fit_classifier(K, labels, preconditioner=factory)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            model.predict(X, seed=rows.rank)
        with pytest.raises(ValueError, match="same"):
            fit_classifier(K, labels, alpha=1.+rows.rank)
    assert rows.sum(1) == rows.size


def test_shared_classifier_training():
    from schurilu.gp._classification import classification_loss

    rows = RowLayout.from_global_size(6)
    X = np.linspace(-1., 1., rows.n)[:, None]
    labels = rows.local((X[:, 0] > 0.).astype(int))
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=.35, amplitude=.8)
    config = dict(parameters="amplitude", bounds={"amplitude": (.5, 3.)},
                  max_steps=1, probes="basis", m=6)
    model = fit_classifier(K, labels, rank=3, optimize=config, tol=1.e-10)
    rows.require_same(model.training, "classification optimizer")
    assert model.training.final.loss < model.training.initial.loss
    score = classification_loss(model.kernel, labels, probes="basis", parameters="amplitude",
                                tol=1.e-10)
    np.testing.assert_allclose(score.loss, model.training.final.loss, atol=1.e-8)
    np.testing.assert_allclose(score.gradient, model.training.final.gradient, atol=1.e-8)
    np.testing.assert_array_equal(model.predict(rows.local(X)).labels, labels)
