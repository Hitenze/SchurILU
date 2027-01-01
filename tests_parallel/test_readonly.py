from typing import Any

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
import schurilu.parallel as sip
from schurilu.parallel import _descriptor_arrays, _factor_arrays, _unwrap
from schurilu.utils import fd3d

BUILDERS = {
    "ilu0": lambda A, **k: sip.ilu0(A, **k),
    "ilu0_partial": lambda A, **k: sip.ilu0(A, nB=900, **k),
    "iluk_multicolor": lambda A, **k: sip.iluk(A, lfil=1, ordering="multicolor", **k),
    "ilut_nd": lambda A, **k: sip.ilut(A, lfil=8, ordering="nd", **k),
    "fsai0": lambda A, **k: sip.fsai0(A, **k),
    "arms": lambda A, **k: sip.arms(A, **k),
    "gemslr": lambda A, **k: sip.GeMSLR(A, **k),
}


def plan_arrays(M):
    return list(_descriptor_arrays(_unwrap(M._op)))


def overlaps(array, others):
    return any(np.may_share_memory(array, other) for other in others)


@pytest.mark.parametrize("name", BUILDERS)
def test_default_reads_factors_in_place(name):
    A = fd3d(10, 10, 10)
    inputs = (A.data, A.indices, A.indptr)
    M = BUILDERS[name](A)
    assert M.readonly
    used = plan_arrays(M)
    assert used and not any(a.flags.writeable for a in used)
    shared = [a for a in _factor_arrays(M.factor, set()) if overlaps(a, used)]
    assert shared and not any(a.flags.writeable for a in shared)
    with pytest.raises(ValueError, match="read-only"):
        shared[0][...] = 0
    assert all(a.flags.writeable for a in inputs)


@pytest.mark.parametrize("name", BUILDERS)
def test_readonly_false_copies(name):
    A = fd3d(10, 10, 10)
    b = np.linspace(-1, 2, A.shape[0])
    M = BUILDERS[name](A)
    C = BUILDERS[name](A, readonly=False)
    assert not C.readonly
    expected = M(b)
    np.testing.assert_array_equal(C(b), expected)
    np.testing.assert_array_equal(C(1j * b), M(1j * b))
    factor = list(_factor_arrays(C.factor, set()))
    assert all(a.flags.writeable for a in factor)
    assert not any(overlaps(a, factor) for a in plan_arrays(C))
    for array in factor:
        if array.dtype.kind in "fc":
            array[...] = 0
    np.testing.assert_array_equal(C(b), expected)


@pytest.mark.parametrize("name", ["ilu0", "ilu0_partial", "fsai0"])
def test_default_keeps_wide_indices_without_copies(name):
    M = BUILDERS[name](fd3d(10, 10, 10))
    L = M.factor.L
    assert L.indices.dtype == L.indptr.dtype == np.int64
    used = plan_arrays(M)
    address = lambda a: (a.__array_interface__["data"][0], a.nbytes)  # noqa: E731
    for array in (L.indptr, L.indices, L.data):
        assert any(address(a) == address(array) for a in used)


def test_serial_solve_after_freezing():
    A = fd3d(10, 10, 10)
    b = np.linspace(-1, 2, A.shape[0])
    f = si.ilut(A, lfil=8)
    expected = f.solve(b)
    M = sip.prepare(f)
    np.testing.assert_array_equal(f.solve(b), expected)
    np.testing.assert_array_equal(M(b), expected)


def test_schur_solver_keeps_choice():
    A = fd3d(24, 21)
    for readonly in (True, False):
        M = sip.ilut(A, nB=256, lfil=6, ordering="multicolor", readonly=readonly)
        inner = sip.iluk(M.factor.S, leaf_size=9, readonly=readonly)
        assert M.with_schur_solver(inner).readonly is readonly


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_readonly_must_be_bool(value):
    with pytest.raises(TypeError, match="readonly"):
        sip.ilu0(fd3d(4, 4), readonly=value)


EDGE_BUILDERS: dict[str, tuple[Any, Any]] = {
    "ilu0": (sip.ilu0, si.ilu0),
    "iluk": (sip.iluk, si.iluk),
    "ilut": (sip.ilut, si.ilut),
    "fsai0": (sip.fsai0, si.fsai0),
    "arms": (sip.arms, si.arms),
    "gemslr": (sip.GeMSLR, si.GeMSLR),
}


@pytest.mark.parametrize("name", EDGE_BUILDERS)
@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("readonly", [True, False])
def test_empty_and_one_by_one(name, n, readonly):
    build, serial = EDGE_BUILDERS[name]
    A = sparse.csr_matrix(np.full((n, n), 3.0))
    b = np.full(n, 2.0)
    M = build(A, readonly=readonly)
    assert M.readonly is readonly
    x = M(b)
    assert x.shape == (n,)
    np.testing.assert_array_equal(x, serial(A, backend="cpp").solve(b))
    assert M.solve(np.ones((n, 3))).shape == (n, 3)
    if n:
        np.testing.assert_allclose(x, [2.0 / 3.0], rtol=1e-15)


def _matrix(dtype):
    A = fd3d(10, 10, 10, dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        # Keep A Hermitian positive definite so fsai0 accepts it.
        upper = A.indices > np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        A.data[upper] += 0.05j
        A = ((A + A.conj().T) / 2).tocsr()
    return A


@pytest.mark.parametrize("name", BUILDERS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("count", [1, 4])
def test_readonly_false_every_dtype(name, dtype, count):
    A = _matrix(dtype)
    b = np.linspace(-1, 2, A.shape[0]).astype(dtype)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        expected = BUILDERS[name](A)(b)
        torch.set_num_threads(count)  # one thread builds no schedules
        C = BUILDERS[name](A, readonly=False)
        np.testing.assert_array_equal(C(b), expected)
        factor = list(_factor_arrays(C.factor, set()))
        assert all(a.flags.writeable for a in factor)
        for array in factor:
            if array.dtype.kind in "fc":
                array[...] = 0
        np.testing.assert_array_equal(C(b), expected)
    finally:
        torch.set_num_threads(before)


PREPARE_FACTORS = {
    "ilu0": lambda A, backend: si.ilu0(A, backend=backend),
    "ilut": lambda A, backend: si.ilut(A, lfil=8, backend=backend),
    "iluc": lambda A, backend: si.iluc(A, backend=backend),
    "ilutp": lambda A, backend: si.ilutp(A, backend=backend),
}


@pytest.mark.parametrize("name", PREPARE_FACTORS)
@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("readonly", [True, False])
def test_prepare_readonly_choice(name, backend, readonly):
    A = fd3d(10, 10, 10)
    b = np.linspace(-1, 2, A.shape[0])
    f = PREPARE_FACTORS[name](A, backend)
    expected = f.solve(b)
    M = sip.prepare(f, readonly=readonly)
    assert M.readonly is readonly
    np.testing.assert_array_equal(M(b), expected)
    arrays = [a for a in _factor_arrays(f, set()) if a.dtype.kind in "fc"]
    if name == "ilutp":
        arrays.append(getattr(f, "perm"))
    if readonly:
        shared = [a for a in arrays if overlaps(a, plan_arrays(M))]
        assert shared and not any(a.flags.writeable for a in shared)
    else:
        assert all(a.flags.writeable for a in arrays)
        for array in arrays:
            array[...] = 0
        np.testing.assert_array_equal(M(b), expected)
