"""Edge cases for factorization, pivot replacement and Arnoldi breakdown."""

import base64
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import lapack

import schurilu as S
import schurilu.krylov._arnoldi as G


def _lap(n=6):
    return sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


def _cases():
    lap = _lap()
    c = {}
    c["0x0"] = sp.csr_matrix((0, 0))
    c["1x1"] = sp.csr_matrix([[3.0]])
    c["1x1_zero"] = sp.csr_matrix([[0.0]])
    c["1x1_empty"] = sp.csr_matrix((1, 1))
    A = lap.tolil()
    A[2, :] = 0
    c["zero_row"] = A.tocsr()
    A = lap.tolil()
    A[:, 2] = 0
    c["zero_col"] = A.tocsr()
    A = lap.tolil()
    A[2, 2] = 0
    c["zero_diag"] = A.tocsr()
    c["perm3"] = sp.csr_matrix(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]))
    A = lap.tolil()
    A[0, :] = 1.0
    c["dense_row"] = A.tocsr()
    c["complex"] = (lap + 1j * sp.identity(6)).tocsr()
    c["nonsym"] = sp.diags([-2.0, 4.0, -0.5], [-1, 0, 1], shape=(6, 6), format="csr")
    c["singular"] = sp.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1.0]]))
    c["int"] = sp.diags([-1, 4, -1], [-1, 0, 1], shape=(6, 6), format="csr", dtype=np.int64)
    c["float32"] = lap.astype(np.float32)
    c["dense_ndarray"] = lap.toarray()
    c["coo"] = lap.tocoo()
    c["csc"] = lap.tocsc()
    c["csr_array"] = sp.csr_array(lap)
    c["unsorted_dup"] = sp.csr_matrix(
        (np.array([1.0, 2, 4, 1, 4, -1, 4]), np.array([1, 0, 0, 1, 1, 1, 2]), np.array([0, 3, 5, 7])),
        shape=(3, 3),
    )
    c["explicit_zero_diag"] = sp.csr_matrix(
        (np.array([0.0, 1, 1, 2]), np.array([0, 1, 0, 1]), np.array([0, 2, 4])), shape=(2, 2)
    )
    return c


CASES = _cases()
def _ilutp(A):
    with S.use_backend("python"):
        return S.ilutp(A)


METHODS = {
    "ilu0": lambda A: S.ilu0(A),
    "iluk": lambda A: S.iluk(A, lfil=1),
    "ilut": lambda A: S.ilut(A, droptol=1e-3, lfil=10),
    "iluc": lambda A: S.iluc(A),
    "ilutp": _ilutp,
    "arms": lambda A: S.arms(A),
    "fsai0": lambda A: S.fsai0(A, repair=True),
    "gemslr": lambda A: S.GeMSLR(A),
    "superlu": lambda A: S.superlu(A),
}
# Well-posed inputs: every method must factor them and give a finite result.
WELL_POSED = ["0x0", "1x1", "dense_row", "complex", "nonsym", "int", "float32",
              "dense_ndarray", "coo", "csc", "csr_array", "unsorted_dup"]
# Expected errors for singular inputs.
REFUSALS = {
    ("arms", "1x1_zero"): ValueError, ("arms", "1x1_empty"): ValueError,
    ("arms", "zero_row"): ValueError,
    ("superlu", "1x1_zero"): RuntimeError, ("superlu", "1x1_empty"): RuntimeError,
    ("superlu", "zero_row"): RuntimeError, ("superlu", "zero_col"): RuntimeError,
    ("superlu", "singular"): RuntimeError,
}


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("case", list(CASES))
def test_corner_case(method, case):
    A = CASES[case]
    n = A.shape[0]
    expected = REFUSALS.get((method, case))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if expected is not None:
            with pytest.raises(expected):
                METHODS[method](A)
            return
        M = METHODS[method](A)
        x = np.asarray(M.solve(np.ones(n)))
    assert x.shape == (n,)
    assert np.all(np.isfinite(x)), "non-finite result"
    warned = any(issubclass(w.category, RuntimeWarning) for w in caught)
    if case in WELL_POSED and method != "fsai0":
        assert not warned, [str(w.message) for w in caught]
    if x.size and np.max(np.abs(x)) > 1e8:
        assert warned, "huge result without a warning"
    if case == "1x1" or (case in WELL_POSED and method == "superlu" and n):
        Ad = A.toarray() if sp.issparse(A) else np.asarray(A)
        tol = 1e-5 if np.asarray(x).dtype == np.float32 else 1e-12
        np.testing.assert_allclose(Ad @ x, np.ones(n), rtol=tol)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_is_refused(method, bad):
    A = _lap().copy()
    A.data[3] = bad
    with pytest.raises(ValueError):
        METHODS[method](A)


@pytest.mark.parametrize("method", list(METHODS))
def test_non_square_is_refused(method):
    with pytest.raises(ValueError):
        METHODS[method](sp.csr_matrix(np.ones((3, 4))))


@pytest.mark.parametrize("method", ["ilu0", "iluk", "ilut"])
def test_zero_pivot_warns_and_names_row(method):
    A = CASES["perm3"]
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
        METHODS[method](A)


@pytest.mark.parametrize("method", ["ilu0", "iluk", "ilut", "gemslr"])
def test_no_pivot_warning_on_regular_matrix(method):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        METHODS[method](_lap(20))


# A 15x15 Hessenberg matrix captured from GeMSLR on a 2000x2000 lower
# triangular test matrix. scipy.linalg.schur(sort=...) refuses it with
# "Leading eigenvalues do not satisfy sort condition" because several
# eigenvalues share the boundary modulus up to rounding.
_H_SORT_FAIL = (
    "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"
    "AAC3YsEv5LVUPmfRd8jWdW8+"
)


def _h_sort_fail():
    H = np.frombuffer(base64.b64decode("".join(_H_SORT_FAIL)), dtype="<f8")
    return H.reshape(15, 15).copy()


def _check_dominant_subspace(H, T, Q, target, rtol=1e-8):
    keep = T.shape[0]
    assert keep >= target
    np.testing.assert_allclose(Q.conj().T @ Q, np.eye(keep), atol=1e-10)
    np.testing.assert_allclose(H @ Q, Q @ T, atol=1e-8 * np.linalg.norm(H))
    radii = np.sort(abs(np.linalg.eigvals(H)))[::-1]
    got = np.sort(abs(np.linalg.eigvals(T)))[::-1]
    np.testing.assert_allclose(got[:target], radii[:target], rtol=rtol)


def test_dominant_schur_survives_scipy_sort_failure():
    H = _h_sort_fail()
    T, Q = G._dominant_schur(H, 5)
    # The eigenvalues here are clustered and ill-conditioned, so only check
    # them to the accuracy the matrix allows.
    _check_dominant_subspace(H, T, Q, 5, rtol=1e-2)


@pytest.mark.parametrize("complex_form", [False, True])
def test_dominant_schur_fixed_selection(monkeypatch, complex_form):
    rng = np.random.default_rng(3)
    H = np.triu(rng.standard_normal((12, 12)), -1)
    if complex_form:
        H = H + 1j * np.triu(rng.standard_normal((12, 12)), -1)
    real_schur = G.schur

    calls = []

    def counted_schur(*args, **kwargs):
        calls.append(kwargs.get("sort"))
        return real_schur(*args, **kwargs)

    monkeypatch.setattr(G, "schur", counted_schur)
    T, Q = G._dominant_schur(H, 4)
    if hasattr(lapack, "dtrsen"):
        assert calls == [None]
    _check_dominant_subspace(H, T, Q, 4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("legacy", [False, True])
def test_dominant_schur_pair_before_larger_mode(dtype, legacy, monkeypatch):
    if legacy:
        def missing(*args):
            raise ValueError("no TRSEN")

        monkeypatch.setattr(G, "get_lapack_funcs", missing)
    H = np.array([[0., -.5, 0.], [.5, 0., 0.], [0., 0., .9]], dtype=dtype)
    T, Q = G._dominant_schur(H, 2)
    assert T.shape == (3, 3)
    np.testing.assert_allclose(H @ Q, Q @ T)
    np.testing.assert_allclose(np.sort(abs(np.linalg.eigvals(T))), [.5, .5, .9])


def test_arnoldi_handles_huge_but_finite_operator():
    # Entries near 1e300 overflow a plain 2-norm; the basis must stay finite.
    n = 30
    D = np.linspace(1.0, 2.0, n) * 1e300

    def matvec(v):
        return D * v

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        V, H, m, _ = G.arnoldi(matvec, n, neig=4)
    assert m > 0
    assert np.all(np.isfinite(V)) and np.all(np.isfinite(H))
    assert V.shape == (n, m) and H.shape == (m, m)


def test_arnoldi_stops_cleanly_on_nan_operator():
    n = 30

    def matvec(v):
        out = 2.0 * v
        out[0] = np.nan
        return out

    with pytest.warns(RuntimeWarning, match="arnoldi"):
        V, H, m, _ = G.arnoldi(matvec, n, neig=4)
    assert m == 0 and V.shape == (n, 0)


def test_gemslr_with_zero_diagonal_blocks_does_not_crash():
    # Structurally zero diagonal: inner ILU pivots blow up. GeMSLR must warn,
    # not raise from inside scipy.
    n = 40
    P = sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n))
    A = (P + 0.1 * sp.diags(np.r_[np.zeros(n // 2), np.ones(n - n // 2)])).tocsr()
    with pytest.warns(RuntimeWarning):
        M = S.GeMSLR(A)
    M.solve(np.ones(n))


# A zero or tiny pivot is replaced as in ITSOL by (1e-4 + droptol) * mean|a_ij|
# of the original row, keeping the pivot's sign or phase.


def _perm3():
    return sp.csr_matrix(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]))


@pytest.mark.parametrize("method,droptol", [("ilu0", 0.0), ("iluk", 0.0), ("ilut", 1e-3)])
def test_zero_pivot_replacement_size(method, droptol):
    A = _perm3()
    with pytest.warns(RuntimeWarning, match=r"1e-4 \+ droptol"):
        M = METHODS[method](A)
    assert M.n_pivot_replaced >= 1 and M.first_pivot_replaced == 0
    # Row 0 holds one entry of size 1, so the new pivot is 1e-4 + droptol.
    assert M.D[0] == 1.0 / (1e-4 + droptol)  # METHODS["ilut"] uses droptol=1e-3


def test_zero_pivot_replacement_uses_row_mean():
    A = sp.csr_matrix(np.array([[0.0, 3.0, 6.0], [1.0, 2.0, 0.0], [0.0, 1.0, 5.0]]))
    with pytest.warns(RuntimeWarning):
        M = S.ilu0(A)
    assert M.n_pivot_replaced == 1 and M.first_pivot_replaced == 0
    mean = (3.0 + 6.0) / 2  # mean over the stored entries of row 0
    assert M.D[0] == 1.0 / (1e-4 * mean)


def test_complex_tiny_pivot_keeps_phase():
    Ad = np.diag(np.full(4, 4.0 + 1j)) + np.diag(np.full(3, -1.0 + 0.5j), 1) \
        + np.diag(np.full(3, -1.0 + 0j), -1)
    Ad[0, 0] = 1e-300 * (1 + 1j)
    A = sp.csr_matrix(Ad)
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
        M = S.ilu0(A)
    assert M.n_pivot_replaced == 1
    pivot = 1.0 / M.D[0]
    np.testing.assert_allclose(np.angle(pivot), np.pi / 4, rtol=1e-12)
    np.testing.assert_allclose(abs(pivot), 1e-4 * np.mean(np.abs(Ad[0][Ad[0] != 0])), rtol=1e-12)


def test_complex_zero_pivot_is_positive_real():
    Ad = np.diag(np.full(4, 4.0 + 1j)) + np.diag(np.full(3, -1.0 + 0.5j), 1)
    Ad[0, 0] = 0
    M = S.ilu0(sp.csr_matrix(Ad))
    pivot = 1.0 / M.D[0]
    assert pivot.imag == 0 and pivot.real > 0


@pytest.mark.parametrize("method", ["ilu0", "iluk", "ilut"])
def test_regular_matrix_replaces_no_pivot(method):
    M = METHODS[method](_lap(20))
    assert M.n_pivot_replaced == 0 and M.first_pivot_replaced == -1


@pytest.mark.parametrize("method", ["ilu0", "iluk", "ilut"])
@pytest.mark.parametrize("case", ["perm3", "explicit_zero_diag", "1x1_zero", "zero_row", "singular"])
def test_pivot_replacement_same_on_both_backends(method, case):
    from schurilu import backend
    if not backend.compiled_available():
        pytest.skip("compiled backend not built")
    A = CASES[case]
    out = []
    for name in ("cpp", "python"):
        with backend.use_backend(name), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = METHODS[method](A)
        out.append((M.D.copy(), M.n_pivot_replaced, M.first_pivot_replaced))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert out[0][1:] == out[1][1:]


# Modified ILU(0) only raises a zero or tiny pivot to max(tiny, eps * max|a_ij|):
# MILU keeps row sums, so a matrix with zero row sums gives a zero last pivot
# on purpose, and keeping it tiny (as Octave's milu does) keeps A's null space.


def _path_laplacian(n):
    d = np.full(n, 2.0)
    d[0] = d[-1] = 1.0
    return sp.diags([np.full(n - 1, -1.0), d, np.full(n - 1, -1.0)], [-1, 0, 1], format="csr")


def _grid_laplacian(m):
    T = _path_laplacian(m)
    I = sp.identity(m, format="csr")
    return sp.csr_matrix(sp.kron(I, T) + sp.kron(T, I))


def test_milu0_keeps_tiny_pivot_floor():
    A = _path_laplacian(8)
    with pytest.warns(RuntimeWarning, match="raised to max"):
        M = S.ilu0(A, modified=True)
    assert M.n_pivot_replaced == 1 and M.first_pivot_replaced == 7
    # Last row is [-1, 1]: the floor is eps * 1.
    assert abs(1.0 / M.D[-1]) == np.finfo(np.float64).eps


@pytest.mark.parametrize("method", [
    lambda A: S.ilu0(A),
    lambda A: S.iluk(A, lfil=0, modified=True),
    lambda A: S.ilut(A, droptol=0.0, lfil=10, modified=True),
])
def test_other_ilu_keep_itsol_size_on_zero_row_sum(method):
    with pytest.warns(RuntimeWarning, match=r"1e-4 \+ droptol"):
        M = method(_path_laplacian(8))
    assert M.n_pivot_replaced == 1
    assert abs(1.0 / M.D[-1]) == 1e-4  # mean of |-1|, |1|


def test_milu0_converges_on_singular_graph_laplacian():
    A = _grid_laplacian(12)
    rng = np.random.default_rng(0)
    b = A @ rng.standard_normal(A.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = S.ilu0(A, modified=True)
    its = []
    x, info = S.fgmres(A, b, M=M, tol=1e-8, maxiter=200, restart=50, callback=lambda r: its.append(r))
    assert info == 0 and len(its) < 60
    assert np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)


@pytest.mark.parametrize("case", ["path", "grid", "perm3", "explicit_zero_diag", "singular"])
def test_milu0_floor_same_on_both_backends(case):
    from schurilu import backend
    if not backend.compiled_available():
        pytest.skip("compiled backend not built")
    A = {"path": _path_laplacian(9), "grid": _grid_laplacian(6)}.get(case)
    if A is None:
        A = CASES[case]
    out = []
    for name in ("cpp", "python"):
        with backend.use_backend(name), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = S.ilu0(A, modified=True)
        out.append((M.D.copy(), M.L.toarray(), M.U.toarray(), M.n_pivot_replaced, M.first_pivot_replaced))
    for a, b in zip(out[0][:3], out[1][:3]):
        np.testing.assert_array_equal(a, b)
    assert out[0][3:] == out[1][3:]


def test_iluc_complex_overflow_warns_instead_of_raising():
    # Finite complex entries whose modulus exceeds the float range made
    # Python's complex abs raise OverflowError inside iluc (seen on the
    # SuiteSparse QCD matrices).  Now the factors overflow to Inf and one
    # RuntimeWarning says so.
    c = 1.5e308 * (1 + 1j)
    for a00 in (0, 1e-300):
        A = sp.csr_matrix(np.array([[a00, c], [c, 1]], dtype=complex))
        with pytest.warns(RuntimeWarning, match="NaN or Inf|iluc: the factors overflowed"):
            M = S.iluc(A)
        assert not (np.isfinite(M.D).all() and np.all(M.D != 0))


def test_iluc_regular_complex_matrix_does_not_warn():
    A = sp.csr_matrix(np.array([[4, 1j, 0], [-1j, 4, 1], [0, 1, 4]], dtype=complex))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = S.iluc(A)
    assert np.isfinite(M.D).all()
