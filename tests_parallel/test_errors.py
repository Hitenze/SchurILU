import re
import warnings

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
import schurilu.parallel as sip

MESSAGE = "^" + re.escape("array must not contain infs or NaNs") + "$"
BUILDERS = {
    "ilu0": sip.ilu0,
    "ilu0_nd": lambda A, **kw: sip.ilu0(A, ordering="nd", **kw),
    "iluk": sip.iluk,
    "ilut": sip.ilut,
    "fsai0": sip.fsai0,
    "arms": sip.arms,
    "GeMSLR": sip.GeMSLR,
}


def _tridiagonal(n=400):
    return sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_check_finite(name, bad):
    A = _tridiagonal()
    A.data[11] = bad
    with pytest.raises(ValueError, match=MESSAGE):
        BUILDERS[name](A)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_check_finite_false_matches_default(name):
    A = _tridiagonal()
    b = np.arange(1.0, 401.0)
    np.testing.assert_array_equal(BUILDERS[name](A, check_finite=False)(b), BUILDERS[name](A)(b))


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
def test_check_finite_false_skips(name):
    A = _tridiagonal()
    A.data[11] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert BUILDERS[name](A, check_finite=False).n == 400


@pytest.mark.parametrize("call", [
    lambda A: sip.ilu0(A, backend="cpp"),
    lambda A: sip.iluk(A, backend="python"),
    lambda A: sip.ilut(A, backend="cpp"),
    lambda A: sip.fsai0(A, backend="cpp"),
    lambda A: sip.arms(A, backend="cpp"),
    lambda A: sip.GeMSLR(A, backend="cpp"),
    lambda A: sip.SpMV(A, backend="cpp"),
    lambda A: sip.prepare(si.iluc(A, backend="cpp"), backend="cpp"),
])
def test_backend_keyword_is_rejected(call):
    with pytest.raises(TypeError, match="always uses the C\\+\\+ backend; remove backend="):
        call(_tridiagonal())


def test_arms_reports_the_smallest_zero_row(threads):
    A = _tridiagonal(4000).tolil()
    for row in (3100, 1700, 2900):
        A[row, :] = 0
    A = A.tocsr()
    for count in (1, 2, 4):
        threads(count)
        with pytest.raises(ValueError, match=r"zero row \(row 1700\)"):
            sip.arms(A)


def _native_arms(A):
    import importlib

    module = importlib.import_module("schurilu.preconditioners.arms")
    params = si.arms(_tridiagonal(), backend="cpp").params
    setup = sip._Setup()
    token = si.backend._executor.set(setup)
    try:
        return module._native_itsol(A, params, params["bsize"], "ilutp")
    finally:
        si.backend._executor.reset(token)


@pytest.mark.parametrize("first, later, message", [
    ("empty", "nan", "empty row"), ("nan", "empty", "infs or NaNs"),
])
def test_arms_kernel_reports_the_first_bad_row(threads, first, later, message):
    # The kernel checks rows in parallel; the error must come from the lowest row.
    A = _tridiagonal(4000).tolil()
    for row, kind in ((500, first), (3000, later), (3500, later)):
        if kind == "empty":
            A[row, :] = 0
        else:
            A[row, row] = np.nan
    A = A.tocsr()
    A.eliminate_zeros()
    for count in (1, 2, 4):
        threads(count)
        with pytest.raises(ValueError, match=message):
            _native_arms(A)


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.parametrize("bad", [complex(np.nan, 0), complex(0, np.inf)])
def test_check_finite_complex(name, bad):
    A = _tridiagonal().astype(np.complex128)
    A.data[11] = bad
    with pytest.raises(ValueError, match=MESSAGE):
        BUILDERS[name](A)


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_check_finite_torch(name, layout):
    A = torch.from_numpy(_tridiagonal(64).toarray())
    A[5, 5] = float("nan")
    if layout == "csr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # torch: CSR support is beta
            A = A.to_sparse_csr()
    with pytest.raises(ValueError, match=MESSAGE):
        BUILDERS[name](A)


@pytest.mark.parametrize("name", ["ilu0", "ilu0_nd", "iluk", "ilut", "arms"])
def test_check_finite_after_float32_overflow(name):
    # fsai0 and GeMSLR take no dtype option.
    A = _tridiagonal()
    A.data[11] = 1e100
    message = re.escape("array must not contain infs or NaNs after conversion to float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="^" + message + "$"):
            BUILDERS[name](A, dtype=np.float32)
