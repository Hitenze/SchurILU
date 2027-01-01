"""NaN/Inf input follows scipy.linalg: ``check_finite=True`` raises, ``False`` skips."""

import re
import warnings

import numpy as np
import pytest
from scipy import sparse

import schurilu as si
from schurilu import backend

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])
MESSAGE = "^" + re.escape("array must not contain infs or NaNs") + "$"
FACTORIZATIONS = {
    "ilu0": si.ilu0,
    "iluk": si.iluk,
    "ilut": si.ilut,
    "iluc": si.iluc,
    "ilutp": si.ilutp,
    "fsai0": si.fsai0,
    "arms": si.arms,
    "arms_armsc": lambda A, **kw: si.arms(A, variant="armsc", **kw),
    "GeMSLR": si.GeMSLR,
}
ILU = ("ilu0", "iluk", "ilut", "iluc", "ilutp")


def _matrix(bad, dtype=float):
    A = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(40, 40), format="csr", dtype=dtype)
    A.data[7] = bad
    return A


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("name", list(FACTORIZATIONS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, complex(np.nan, 1)])
def test_default_rejects_nonfinite(backend_name, name, bad):
    A = _matrix(bad, complex if isinstance(bad, complex) else float)
    with pytest.raises(ValueError, match=MESSAGE):
        FACTORIZATIONS[name](A, backend=backend_name)
    with pytest.raises(ValueError, match=MESSAGE):
        FACTORIZATIONS[name](A, backend=backend_name, check_finite=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_superlu_default_rejects_nonfinite(bad):
    with pytest.raises(ValueError, match=MESSAGE):
        si.superlu(_matrix(bad))


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("name", ILU)
def test_skipping_the_check_factors_anyway(backend_name, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = FACTORIZATIONS[name](_matrix(np.nan), backend=backend_name, check_finite=False)
    assert result.n == 40


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("name", list(FACTORIZATIONS))
def test_skipping_the_check_keeps_finite_results(backend_name, name):
    A = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(300, 300), format="csr")
    b = np.arange(1.0, 301.0)
    checked = FACTORIZATIONS[name](A, backend=backend_name)
    skipped = FACTORIZATIONS[name](A, backend=backend_name, check_finite=False)
    np.testing.assert_array_equal(skipped.solve(b), checked.solve(b))


def test_superlu_skipping_the_check():
    with pytest.raises(RuntimeError, match="singular"):
        si.superlu(_matrix(np.nan), check_finite=False)


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut", "ilutp"])
def test_overflow_in_working_precision(name):
    with pytest.raises(ValueError, match="infs or NaNs after conversion to float32"):
        FACTORIZATIONS[name]([[1e100]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        FACTORIZATIONS[name]([[1e100]], dtype=np.float32, check_finite=False)


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut", "iluc", "ilutp", "arms"])
def test_duplicates_overflow_after_summing(name):
    A = sparse.coo_matrix(([1e100, 1.0, 1.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    with pytest.raises(ValueError, match="infs or NaNs after conversion to float32"):
        FACTORIZATIONS[name](A, dtype=np.float32)


@pytest.mark.parametrize("name", ["ilu0", "arms"])
def test_overflow_with_floating_point_errors_raised(name):
    with np.errstate(over="raise"), pytest.raises(ValueError, match="after conversion to float32"):
        FACTORIZATIONS[name]([[1e100]], dtype=np.float32)


@pytest.mark.parametrize("last", ["ilut", "superlu"])
def test_armsc_last_level_skips_the_check(last):
    A = _matrix(np.nan)
    with pytest.raises(ValueError, match=MESSAGE):
        si.arms(A, variant="armsc", nlev=0, last=last)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            si.arms(A, variant="armsc", nlev=0, last=last, check_finite=False)
        except ValueError as error:
            assert "infs or NaNs" not in str(error)
        except RuntimeError:
            pass


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("name", list(FACTORIZATIONS))
@pytest.mark.parametrize("value", [1e308, 1e308j])
def test_duplicates_overflow_in_double_precision(backend_name, name, value):
    data = np.array([value, value, 1.0])
    for A in (sparse.coo_matrix((data, ([0, 0, 1], [0, 0, 1])), shape=(2, 2)),
              sparse.csr_matrix((data, np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))):
        with pytest.raises(ValueError, match=MESSAGE):
            FACTORIZATIONS[name](A, backend=backend_name)
