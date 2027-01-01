"""Compressed kernels when the processes disagree or one of them fails."""
from fractions import Fraction

import numpy as np
import pytest
from schurilu import kernels
from schurilu.distributed import RowLayout


def problem(noise=1.):
    rows = RowLayout.from_global_size(2*RowLayout.from_local_size(1).size)
    X = np.arange(float(rows.n))[rows.rows, None]
    return rows, kernels.matrix(X, layout=rows, noise=noise)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_every_process_needs_the_same_matrix(compress):
    rows, K = problem()
    if rows.size == 1:
        pytest.skip("needs two processes")
    G = K.with_params(noise=2.)
    H, other = compress(K), compress(G)
    first = rows.rank == 0
    with pytest.raises(ValueError, match="same on all ranks"):
        (H if first else other) @ np.ones(rows.nloc)
    with pytest.raises(ValueError, match="same on all ranks"):
        compress(K if first else G)
    with pytest.raises(TypeError, match="compression requires"):
        compress(H if first else K)


def test_subclasses_are_rejected():
    rows, K = problem()

    class Doubled(type(K)):
        def _product(self, rhs, reverse):
            return 2*super()._product(rhs, reverse)
    with pytest.raises(TypeError, match="subclass"):
        kernels.hss(Doubled(np.zeros((rows.nloc, 1)), layout=rows))


def test_log_determinant_that_fails_on_one_process(monkeypatch):
    rows, K = problem()
    H = kernels.hss(K)

    def fail(*args, **kwargs):
        raise MemoryError("injected")
    if rows.rank == 0:
        monkeypatch.setattr(np, "log", fail)
    with pytest.raises(MemoryError, match="injected"):
        H.factorize()


def test_tolerance_of_another_type_on_one_process():
    rows, K = problem(.25)
    tol = Fraction(1, 2**20) if rows.rank == 0 else 2.**-20
    H = kernels.hss(K, leaf_size=2, max_rank=1, compression_tol=tol)
    if rows.size == 1:
        return
    with pytest.warns(RuntimeWarning, match="relative residual"):
        H.solve(np.ones(rows.nloc))


def test_rank_limit_of_another_type_on_one_process():
    rows, K = problem()
    H = kernels.hss(K, max_rank=np.int64(1) if rows.rank else 1)
    np.testing.assert_allclose(H @ np.ones(rows.nloc), K @ np.ones(rows.nloc), rtol=1.)
