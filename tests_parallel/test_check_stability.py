"""check_stability=False reaches the factorizations behind schurilu.parallel."""
import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import parallel as sip
from schurilu.utils import fd3d


def _growth(n=40, factor=1e10):
    return (sparse.eye(n) - factor * sparse.eye(n, k=-1)).tocsr()


def _messages(build, A, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        M = build(A, **kw)
    return M, [str(w.message) for w in caught]


@pytest.mark.parametrize("build", [sip.ilu0, lambda A, **kw: sip.iluk(A, lfil=1, **kw),
                                   lambda A, **kw: sip.ilut(A, droptol=0.0, **kw)],
                         ids=["ilu0", "iluk", "ilut"])
def test_parallel_switch(build):
    on, messages = _messages(build, _growth())
    assert any("triangular solves overflow" in m for m in messages)
    off, messages = _messages(build, _growth(), check_stability=False)
    assert not any("triangular solves overflow" in m for m in messages)
    A = fd3d(10, 10, 10)
    b = np.ones(A.shape[0])
    np.testing.assert_array_equal(build(A).solve(b), build(A, check_stability=False).solve(b))


@pytest.mark.parametrize("build", [
    lambda A, **kw: sip.GeMSLR(A, nlev=2, rank_k=2, **kw),
    lambda A, **kw: sip.arms(A, nlev=2, variant="armsc", last="ilut", **kw),
], ids=["gemslr", "armsc"])
def test_parallel_multilevel_accept_switch(build):
    A = fd3d(12, 12, 4)
    b = np.ones(A.shape[0])
    np.testing.assert_array_equal(build(A).solve(b), build(A, check_stability=False).solve(b))
