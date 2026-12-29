import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from schurilu import ARMSResult, arms, backend, fgmres
from schurilu.preconditioners.arms import ddpq_ordering
from schurilu.utils import fd3d, rlap2d


def _rand(n, density, seed, diag):
    rng = np.random.default_rng(seed)
    A = sparse.random(
        n, n, density=density, random_state=seed, format="csr", data_rvs=lambda k: rng.standard_normal(k)
    )
    return (A + sparse.diags(rng.random(n) * diag + diag)).tocsr()


def _convdiff(nx, ny, bx, by):
    h = 1.0 / (nx + 1)
    cx, cy = bx * h / 2, by * h / 2
    Tx = sparse.diags([(-1 - cx) * np.ones(nx - 1), 2 * np.ones(nx), (-1 + cx) * np.ones(nx - 1)], [-1, 0, 1])
    Ty = sparse.diags([(-1 - cy) * np.ones(ny - 1), 2 * np.ones(ny), (-1 + cy) * np.ones(ny - 1)], [-1, 0, 1])
    return (sparse.kron(sparse.eye(ny), Tx) + sparse.kron(Ty, sparse.eye(nx))).tocsr()


EXACT = {"droptol": 0.0, "lfil": 10**9}

MATRICES = {
    "fd2d": lambda: fd3d(15, 15, 1),
    "fd3d": lambda: fd3d(6, 6, 6),
    "fd2d_shift": lambda: fd3d(12, 12, 1, shift=0.5),
    "convdiff": lambda: _convdiff(14, 14, 100.0, 30.0),
    "random": lambda: _rand(200, 0.03, 1, 0.5),
    "zero_diagonal": lambda: _rand(150, 0.03, 2, 5.0)[np.random.default_rng(2).permutation(150)],
}


class TestExact:
    @pytest.mark.parametrize("name", list(MATRICES))
    @pytest.mark.parametrize("scale", [True, False])
    @pytest.mark.parametrize("last_pivot", [True, False])
    @pytest.mark.parametrize("pq_scan", ["c", "matlab"])
    def test_no_dropping_is_exact(self, name, scale, last_pivot, pq_scan):
        A = MATRICES[name]()
        n = A.shape[0]
        b = np.random.default_rng(0).standard_normal(n)
        M = arms(A, scale=scale, last_pivot=last_pivot, bsize=10, pq_scan=pq_scan, **EXACT)
        x = M.solve(b)
        assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)

    @pytest.mark.parametrize("nlev", [0, 1, 3, 10])
    @pytest.mark.parametrize("tol_dd", [0.0, 0.3, 0.7, 1.0])
    def test_levels_and_tolerances(self, nlev, tol_dd):
        A = _convdiff(12, 12, 60.0, 10.0)
        M = arms(A, nlev=nlev, tol_dd=tol_dd, bsize=0, **EXACT)
        assert M.nlev <= nlev
        b = np.ones(A.shape[0])
        assert np.linalg.norm(b - A @ M.solve(b)) <= 1e-10 * np.linalg.norm(b)

    def test_complex(self):
        A = _rand(120, 0.04, 3, 1.0).astype(complex)
        A = A + 1j * sparse.random(120, 120, density=0.02, random_state=4, format="csr")
        A = A.tocsr()
        M = arms(A, bsize=10, **EXACT)
        assert M.dtype == np.complex128
        b = np.random.default_rng(1).standard_normal(120) + 1j
        assert np.linalg.norm(b - A @ M.solve(b)) <= 1e-10 * np.linalg.norm(b)

    def test_hand_example(self):
        A = sparse.csr_matrix(np.array([[4.0, -1, 0, 2], [1, 0, 3, 0], [0, 5, 1, -1], [2, 0, -1, 6]]))
        p, q, nB = ddpq_ordering(A, 0.7, "matlab")
        assert nB == 4
        np.testing.assert_array_equal(p, [3, 0, 1, 2])
        np.testing.assert_array_equal(q, [3, 1, 0, 2])
        assert arms(A, bsize=0, pq_scan="matlab", **EXACT).nlev == 0
        for scan in ("matlab", "c"):
            p2, q2, nB2 = ddpq_ordering(A, 0.7, scan)
            assert nB2 == 4
            np.testing.assert_array_equal(p2, p)
            np.testing.assert_array_equal(q2, q)
        p, q, nB = ddpq_ordering(A, 0.8, "matlab")
        assert nB == 3
        M = arms(A, tol_dd=0.8, bsize=0, **EXACT)
        assert M.nlev == 1 and (M.levels[0].n, M.levels[0].nB) == (4, 3)
        np.testing.assert_allclose(A @ M.solve(np.arange(1.0, 5.0)), np.arange(1.0, 5.0), atol=1e-13)


class TestOrdering:
    def test_permutations_valid(self):
        A = _rand(300, 0.02, 5, 0.3)
        for tol in (0.0, 0.5, 1.0):
            p, q, nB = ddpq_ordering(A, tol)
            assert sorted(p) == list(range(300)) and sorted(q) == list(range(300))
            assert 0 <= nB <= 300
            Ap = abs(A).tocsr()
            rows = np.argsort(p)[:nB]
            cols = np.argsort(q)[:nB]
            for r, c in zip(rows, cols):
                assert Ap[r, c] == Ap[r].max()

    def test_scan_modes_differ(self):
        A = MATRICES["random"]()
        _, _, nB_m = ddpq_ordering(A, 0.3, "matlab")
        _, _, nB_c = ddpq_ordering(A, 0.3, "c")
        assert (nB_m, nB_c) == (70, 68)

    @pytest.mark.parametrize("scan", ["c", "matlab"])
    def test_independent_of_storage_order(self, scan):
        A = MATRICES["zero_diagonal"]().tocsr()
        A.sort_indices()
        rng = np.random.default_rng(7)
        ind, dat = A.indices.copy(), A.data.copy()
        for i in range(A.shape[0]):
            s_ = slice(A.indptr[i], A.indptr[i + 1])
            o = rng.permutation(A.indptr[i + 1] - A.indptr[i])
            ind[s_], dat[s_] = ind[s_][o], dat[s_][o]
        As = sparse.csr_matrix((dat, ind, A.indptr.copy()), shape=A.shape)
        for tol in (0.0, 0.3, 0.7):
            r1, r2 = ddpq_ordering(A, tol, scan), ddpq_ordering(As, tol, scan)
            assert r1[2] == r2[2]
            np.testing.assert_array_equal(r1[0], r2[0])
            np.testing.assert_array_equal(r1[1], r2[1])
        x1 = arms(A, pq_scan=scan).solve(np.ones(A.shape[0]))
        x2 = arms(As, pq_scan=scan).solve(np.ones(A.shape[0]))
        np.testing.assert_array_equal(x1, x2)

    def test_diagonal_matrix_takes_all(self):
        A = sparse.diags(np.arange(1.0, 11.0)).tocsr()
        _p, _q, nB = ddpq_ordering(A, 0.5)
        assert nB == 10

    def test_bad_scan_rejected(self):
        with pytest.raises(ValueError):
            ddpq_ordering(fd3d(4, 4, 1), 0.5, "itsol")

    def test_zero_row_rejected(self):
        A = sparse.csr_matrix(np.array([[1.0, 0], [0, 0]]))
        with pytest.raises(ValueError):
            ddpq_ordering(A, 0.5)


class TestFixes:
    def test_zero_pivot_in_unpivoted_last_level_is_finite(self):
        A = sparse.csr_matrix(np.array([[0.0, 2.0], [1.0, 1.0]]))
        M = arms(A, nlev=0, last_ordering=False, last_pivot=False, **EXACT)
        x = M.solve(np.ones(2))
        assert np.all(np.isfinite(x))

    def test_ilutp_keeps_largest_entries(self):
        A = sparse.csr_matrix(
            np.array([[10.0, 1.0, 3.0, 2.0], [0, 10.0, 0, 0], [0, 0, 10.0, 0], [0, 0, 0, 10.0]])
        )
        M = arms(A, nlev=0, droptol=0.0, lfil=3, scale=False, last_ordering=False, last_pivot=True)
        U = M.last.U.toarray()
        assert set(np.flatnonzero(U[0])) == {2, 3}

    def test_abandoned_level_keeps_unscaled_matrix(self):
        A = sparse.diags([2., 8., 32.], format="csr")
        M = arms(A, tol_dd=0., bsize=0, **EXACT)
        assert M.nlev == 0
        np.testing.assert_array_equal(M.solve(A.diagonal()), np.ones(3))

    def test_exact_at_ordering_thresholds(self):
        A = _rand(60, 0.1, 9, 0.2)
        for tol in (0.0, 1.0):
            M = arms(A, tol_dd=tol, bsize=0, **EXACT)
            b = np.ones(60)
            assert np.linalg.norm(b - A @ M.solve(b)) <= 1e-10 * np.linalg.norm(b)

    def test_lfil3_limits_eu_inverse(self):
        A = fd3d(10, 10, 1)
        M1 = arms(A, droptol=0.0, lfil=(10**6, 10**6, 10**6, 10**6, 10**6, 10**6, 10**6), bsize=10)
        M2 = arms(A, droptol=0.0, lfil=(10**6, 10**6, 10**6, 1, 10**6, 10**6, 10**6), bsize=10)
        b = np.ones(100)
        r1 = np.linalg.norm(b - A @ M1.solve(b))
        r2 = np.linalg.norm(b - A @ M2.solve(b))
        assert r1 < 1e-10 and r2 > r1


class TestSolve:
    def test_multiple_rhs(self):
        A = fd3d(8, 8, 1)
        M = arms(A, bsize=5)
        B = np.random.default_rng(0).standard_normal((64, 3))
        X = M.solve(B)
        assert X.shape == (64, 3)
        for k in range(3):
            np.testing.assert_allclose(X[:, k], M.solve(B[:, k]), rtol=1e-14, atol=1e-14)

    def test_fast_matches_reference_solve(self):
        A = _convdiff(20, 20, 150.0, 50.0)
        M = arms(A)
        b = np.random.default_rng(1).standard_normal(400)
        x1, x2 = M.solve(b), M._solve_reference(b)
        assert np.abs(x1 - x2).max() <= 1e-12 * np.abs(x2).max()

    def test_linear_operator_and_call(self):
        A = fd3d(6, 6, 1)
        M = arms(A)
        op = M.to_linear_operator()
        assert isinstance(op, LinearOperator) and op.shape == (36, 36)
        b = np.ones(36)
        np.testing.assert_allclose(op @ b, M(b))
        np.testing.assert_allclose(M(b), M.solve(b))

    def test_solve_does_not_modify_b(self):
        A = fd3d(6, 6, 1)
        M = arms(A)
        b = np.ones(36)
        b0 = b.copy()
        M.solve(b)
        np.testing.assert_array_equal(b, b0)

    @pytest.mark.parametrize("name", ["fd2d", "convdiff", "fd2d_shift", "zero_diagonal"])
    @pytest.mark.parametrize("pq_scan", ["c", "matlab"])
    def test_fgmres_converges(self, name, pq_scan):
        A = MATRICES[name]()
        n = A.shape[0]
        b = A @ np.ones(n)
        M = arms(A, pq_scan=pq_scan)
        x, info = fgmres(A, b, M=M, tol=1e-8, maxiter=200, restart=30)
        assert info == 0
        assert np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)

    def test_repr_and_nnz(self):
        M = arms(fd3d(10, 10, 1))
        assert "ARMSResult" in repr(M)
        assert M.nnz > 0
        assert isinstance(M, ARMSResult)


class TestEdgeCases:
    def test_empty(self):
        M = arms(sparse.csr_matrix((0, 0)))
        assert M.solve(np.zeros(0)).shape == (0,)

    def test_one_by_one(self):
        M = arms(sparse.csr_matrix(np.array([[4.0]])))
        np.testing.assert_allclose(M.solve(np.array([2.0])), [0.5])

    def test_two_by_two(self):
        A = sparse.csr_matrix(np.array([[0.0, 2.0], [1.0, 1.0]]))
        for bsize in (0, 1, 30):
            M = arms(A, bsize=bsize, **EXACT)
            np.testing.assert_allclose(A @ M.solve(np.array([1.0, 2.0])), [1.0, 2.0], atol=1e-14)

    def test_dense_input(self):
        A = np.array([[4.0, 1.0], [1.0, 3.0]])
        M = arms(A)
        np.testing.assert_allclose(A @ M.solve(np.ones(2)), np.ones(2), atol=1e-14)


class TestValidation:
    A = fd3d(5, 5, 1)

    @pytest.mark.parametrize(
        "kw",
        [
            {"nlev": -1},
            {"nlev": 1.5},
            {"nlev": True},
            {"droptol": -1e-3},
            {"droptol": np.nan},
            {"droptol": np.inf},
            {"droptol": (0.1,) * 6},
            {"droptol": "a"},
            {"lfil": 0},
            {"lfil": -3},
            {"lfil": 2.5},
            {"lfil": (5, 0, 5, 5, 5, 5, 5)},
            {"lfil": (5, 5, 5, 5, 0, 5, 5)},
            {"lfil": (5, 5, 5, 5, 5, 5, 0)},
            {"lfil": (5,) * 8},
            {"tol_dd": -0.1},
            {"tol_dd": 1.5},
            {"tol_dd": np.nan},
            {"bsize": -1},
            {"bsize": 2.0},
            {"scale": 1},
            {"last_ordering": "yes"},
            {"last_pivot": None},
            {"permtol": 0.0},
            {"permtol": 1.5},
            {"permtol": np.nan},
            {"pq_scan": "itsol"},
            {"pq_scan": None},
            {"pq_scan": 1},
        ],
    )
    def test_bad_parameters(self, kw):
        with pytest.raises((ValueError, TypeError)):
            arms(self.A, **kw)

    def test_non_square(self):
        with pytest.raises(ValueError):
            arms(sparse.random(4, 5, density=0.5, format="csr"))

    def test_non_finite_matrix(self):
        A = self.A.copy().astype(float)
        A.data[0] = np.nan
        with pytest.raises(ValueError):
            arms(A)

    def test_zero_row(self):
        A = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
        with pytest.raises(ValueError):
            arms(A)

    def test_bad_rhs(self):
        M = arms(self.A)
        with pytest.raises(ValueError):
            M.solve(np.ones(24))
        with pytest.raises(ValueError):
            M.solve(np.ones((25, 2, 2)))
        b = np.ones(25)
        b[3] = np.nan
        with pytest.raises(ValueError):
            M.solve(b)


BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _weak(n=80, seed=0):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.06, random_state=rng) + sparse.diags(rng.uniform(0.2, 1.0, n))
    return A.tocsr()


def _cd(m=12):
    T = sparse.diags([-1.3, 2.0, -0.7], [-1, 0, 1], shape=(m, m))
    I = sparse.identity(m)
    return (sparse.kron(I, T) + sparse.kron(T, I)).tocsr()


ARMSC_MATRICES = {
    "lap2d": lambda: fd3d(8, 8),
    "fd3d_shifted": lambda: fd3d(6, 6, shift=1.0),
    "helmholtz": lambda: fd3d(6, 6, shift=-(0.8 + 0.05j), dtype=np.complex128),
    "rlap2d": lambda: rlap2d(8, 8, 1e-3, np.pi / 6),
    "cd": _cd,
    "weak0": lambda: _weak(seed=0),
    "weak1": lambda: _weak(seed=1),
    "weak2": lambda: _weak(seed=2),
}


def _exact(A, tol, nlev, last="superlu"):
    n = A.shape[0]
    return arms(
        A,
        variant="armsc",
        nlev=nlev,
        tol_ind=tol,
        droptol=0.0,
        lfil=n,
        droptol_last=0.0,
        lfil_last=n,
        last=last,
    )


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("tol", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("nlev", [1, 2, 4])
@pytest.mark.parametrize("matrix", list(ARMSC_MATRICES))
def test_exact_arms_one_step(backend_name, tol, nlev, matrix):
    A = ARMSC_MATRICES[matrix]()
    with backend.use_backend(backend_name), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = _exact(A, tol, nlev)
        b = np.ones(A.shape[0], dtype=np.result_type(A.dtype, np.float64))
        r = np.linalg.norm(b - A @ M.solve(b)) / np.linalg.norm(b)
        assert r < 1e-10
        history = []
        x, info = fgmres(A, b, M=M, tol=1e-10, maxiter=20, callback=history.append)
    assert info == 0 and len(history) == 1
    assert np.linalg.norm(A @ x - b) <= 1e-10 * np.linalg.norm(b)


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("drop_fill", [False, True])
@pytest.mark.parametrize("last", ["superlu", "ilut"])
@pytest.mark.parametrize("matrix", list(ARMSC_MATRICES))
def test_arms_backends_agree(matrix, last, drop_fill):
    A = ARMSC_MATRICES[matrix]()
    out = {}
    for b in BACKENDS:
        with backend.use_backend(b), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M = arms(
                A,
                variant="armsc",
                nlev=3,
                tol_ind=0.5,
                droptol=1e-2,
                lfil=10,
                droptol_last=1e-3,
                lfil_last=20,
                last=last,
                drop_fill=drop_fill,
            )
            out[b] = (M, M.solve(np.arange(A.shape[0], dtype=float)))
    (Mp, xp), (Mc, xc) = out["python"], out["cpp"]
    assert [lv.nB for lv in Mp.levels] == [lv.nB for lv in Mc.levels]
    for a, c in zip(Mp.levels, Mc.levels):
        assert np.array_equal(a.p, c.p) and np.array_equal(a.q, c.q)
    np.testing.assert_array_equal(xp, xc)


def test_arms_input_checks():
    with pytest.raises(ValueError):
        arms(fd3d(4, 4), variant="armsc", last="dense")
    with pytest.raises(ValueError):
        arms(sparse.csr_matrix(np.ones((2, 3))), variant="armsc")


def test_arms_superlu_failure_falls_back(monkeypatch):
    import sys

    slu = sys.modules["schurilu.preconditioners.superlu"]
    real = slu.superlu
    A = fd3d(6, 6)

    def fail_incomplete(S, droptol=1e-4, **kw):
        if droptol:
            raise RuntimeError("Factor is exactly singular")
        return real(S, droptol=droptol, **kw)

    monkeypatch.setattr(slu, "superlu", fail_incomplete)
    with pytest.warns(RuntimeWarning, match="complete LU"):
        M = arms(A, variant="armsc")
    assert M.last_solver == "splu"
    assert np.allclose(A @ M.solve(np.ones(36)), 1)

    def fail_all(S, **kw):
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(slu, "superlu", fail_all)
    with pytest.warns(RuntimeWarning, match="using ILUT"):
        M = arms(A, variant="armsc")
    assert M.last_solver == "ilut"
    assert np.isfinite(M.solve(np.ones(36))).all()


def test_variant_defaults_and_last_solver():
    A = fd3d(6, 6)
    M = arms(A)
    assert (M.variant, M.last_solver) == ("itsol", "ilutp")
    assert (M.params["nlev"], M.params["pq_scan"]) == (10, "c")
    assert arms(A, variant="itsol", last_pivot=False).last_solver == "ilut"
    C = arms(A, variant="armsc")
    assert isinstance(C, ARMSResult)
    assert (C.variant, C.last_solver) == ("armsc", "spilu")
    assert (C.params["nlev"], C.params["pq_scan"], C.params["drop_fill"]) == (4, "matlab", False)
    assert C.params["last"] == "superlu"
    assert arms(A, variant="armsc", last="ilut").last_solver == "ilut"
    with pytest.raises(ValueError, match="variant"):
        arms(A, variant="unknown")
    with pytest.raises(TypeError, match="tol_ind"):
        arms(A, variant="itsol", tol_ind=0.4)
    with pytest.raises(TypeError, match="scale"):
        arms(A, variant="armsc", scale=True)


@pytest.mark.parametrize(
    "options",
    [
        {"nlev": 1.2},
        {"tol_ind": 1.1},
        {"tol_ind": np.inf},
        {"min_block": -1},
        {"droptol": (0.0, np.nan, 0.0)},
        {"lfil": (1, 2)},
        {"lfil": -1},
        {"droptol_last": -0.1},
        {"lfil_last": False},
        {"drop_fill": 1},
        {"pq_scan": "bad"},
    ],
)
def test_armsc_bad_parameters(options):
    with pytest.raises((ValueError, TypeError)):
        arms(np.eye(2), variant="armsc", **options)


def test_armsc_complex_export_and_multiple_rhs():
    A = np.array([[1, 2j, 3], [0, 1, 1 + 1j], [5j, 2, 3]])
    X = np.array([[1, -1j], [3, 2j], [2 + 4j, 7]])
    M = arms(A, variant="armsc", nlev=0, droptol_last=0.0)
    assert M.last_solver == "splu"
    np.testing.assert_allclose(M.to_linear_operator() @ (A @ X), X, atol=1e-12)
    with pytest.raises(ValueError):
        M.solve(np.ones((1, 3)))
    with pytest.raises(ValueError):
        M.solve([0, np.inf, 0])


def test_complex_superlu_native_exit_is_catchable(monkeypatch, tmp_path):
    from schurilu.preconditioners import _arms_superlu

    worker = tmp_path / "exit_worker.py"
    worker.write_text(
        "import os\nos.write(2, b'z_div.c: division by zero')\nos._exit(255)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_arms_superlu, "__file__", str(worker))
    A = sparse.eye(2, dtype=complex, format="csr")
    with pytest.raises(RuntimeError, match="255.*z_div.c"):
        _arms_superlu.isolated_superlu(A, droptol=1e-3)
    with pytest.warns(RuntimeWarning, match="z_div.c.*using ILUT"):
        M = arms(A, variant="armsc", nlev=0)
    assert M.params["last"] == "superlu" and M.last_solver == "ilut"
    np.testing.assert_array_equal(M.solve(np.ones(2)), np.ones(2))


def test_complex_superlu_timeout(monkeypatch):
    from schurilu.preconditioners import _arms_superlu

    def timeout(cmd, **options):
        assert 0 < options["timeout"] <= 60
        raise _arms_superlu.subprocess.TimeoutExpired(cmd, options["timeout"])

    monkeypatch.setattr(_arms_superlu.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        _arms_superlu.isolated_superlu(sparse.eye(2, dtype=complex), droptol=0.0)


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("scan", ["matlab", "c"])
def test_itsol_backends_agree(scan):
    A = _rand(75, 0.08, 8, 0.5) + 1j * _rand(75, 0.04, 9, 0.3)
    factors = []
    for name in BACKENDS:
        with backend.use_backend(name):
            M = arms(A, variant="itsol", bsize=5, pq_scan=scan, lfil=6)
            parts = [M.solve(np.arange(75, dtype=float))]
            for lv in [*M.levels, M.last]:
                parts.extend((lv.p, lv.q, lv.piv))
                for block in (lv.L, lv.U):
                    parts.extend((block.indptr, block.indices, block.data))
            factors.append(parts)
    assert len(factors[0]) == len(factors[1])
    for a, b in zip(*factors):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_armsc_empty_complex():
    M = arms(sparse.csr_matrix((0, 0), dtype=complex), variant="armsc")
    assert M.solve(np.empty(0)).shape == (0,)


def test_armsc_zero_row_uses_recorded_fallback():
    A = sparse.diags([1.0, 0.0, 2.0], format="csr")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        M = arms(A, variant="armsc", nlev=0)
    assert any("using ILUT" in str(w.message) for w in caught)
    assert M.last_solver == "ilut"
    assert np.isfinite(M.solve(np.ones(3))).all()


def test_ambiguous_third_positional_option_is_rejected():
    with pytest.raises(TypeError):
        arms(np.eye(3), 4, 0.2)


def test_armsc_extended_complex_last_level():
    A = np.diag(np.array([2+3j, 1-1j], dtype=np.clongdouble))
    M = arms(A, variant="armsc", nlev=0, droptol_last=0, backend="auto")
    assert M.last_solver == "splu"
    np.testing.assert_allclose(M.solve(A @ np.ones(2)), np.ones(2))


def test_armsc_rejects_overflowed_superlu(monkeypatch):
    from types import SimpleNamespace
    import importlib
    module = importlib.import_module("schurilu.preconditioners.superlu")
    bad_lu = SimpleNamespace(L=sparse.eye(2), U=sparse.diags([1., np.inf]))
    monkeypatch.setattr(module, "superlu", lambda *a, **k: SimpleNamespace(lu=bad_lu))
    with pytest.warns(RuntimeWarning, match="non-finite"):
        M = arms(np.eye(2), variant="armsc", nlev=0)
    assert M.last_solver == "ilut"
    np.testing.assert_allclose(M.solve(np.ones(2)), np.ones(2))


def test_arms_nonfinite_factors():
    with np.errstate(over="ignore"), pytest.raises(RuntimeError, match="non-finite factors"):
        arms(np.array([[1e-307, 1.0], [100.0, 1.0]]), nlev=0, scale=False, last_ordering=False,
             last_pivot=False)


def test_arms_nonfinite_solve():
    M = arms(np.diag([1e-300, 1.0]), nlev=0, scale=False, last_ordering=False)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="NaN or Inf"):
        M.solve(np.array([1e10, 1.0]))


@pytest.mark.parametrize("options", [dict(bsize=5), dict(variant="armsc", last="ilut", tol_ind=.9)])
@pytest.mark.parametrize("width", [0, 1, 5])
def test_arms_strided_rhs(options, width):
    A = fd3d(8, 8)
    M = arms(A, **options)
    B = np.random.default_rng(123).standard_normal((64, width * 2))[:, ::2] * (1 + 2j)
    original = B.copy()
    X = M.solve(B)
    assert X.shape == B.shape
    for j in range(width):
        np.testing.assert_allclose(X[:, j], M.solve(B[:, j]))
    np.testing.assert_array_equal(B, original)


def test_large_row_scaling():
    A = np.array([[1.5, 1.2], [0., 1.5]]) * 1e308
    for options in ({}, {"scale": False, "last_ordering": False}):
        with np.errstate(over="raise", invalid="raise"):
            M = arms(A, nlev=0, droptol=0, lfil=2, **options)
        np.testing.assert_allclose(M.solve(A[:, 1]), [0., 1.], rtol=1e-15, atol=1e-15)


def test_schur_threshold_range():
    A = 2.**600 * np.array([[8., 3., 0.], [3., 6., 0.], [0., 0., 1.]])
    M = arms(A, bsize=0, scale=False, droptol=[0, 0, 0, 0, .01, 0, 0])
    np.testing.assert_allclose(M.solve(A[:, 1]), [0., 1., 0.], atol=1e-15)


def test_reject_complex_to_real():
    with pytest.raises(ValueError, match="complex"):
        arms([[1 + 1j]], dtype=float)


def _deep_tridiagonal(n):
    return sparse.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


@pytest.mark.parametrize("variant", ["itsol", "armsc"])
def test_deep_hierarchy_solves_on_a_small_stack(variant):
    # About 1100 levels: more than Python's recursion limit, and a nested
    # native solve would overflow the 256 KiB thread stack used here.
    import threading

    n = 2200
    A = _deep_tridiagonal(n)
    if variant == "itsol":
        options = dict(nlev=10**6, bsize=1, tol_dd=1.0, scale=False)
    else:
        options = dict(variant="armsc", nlev=10**6, droptol=0.0, lfil=n, tol_ind=0.9, last="ilut")
    M = arms(A, backend=BACKENDS[-1], **options)
    assert M.nlev > 1000
    b = np.arange(1.0, n + 1)
    out = {}
    old = threading.stack_size(256 * 1024)
    try:
        t = threading.Thread(target=lambda: out.update(x=M.solve(b)))
        t.start()
        t.join()
    finally:
        threading.stack_size(old)
    np.testing.assert_array_equal(out["x"], M._solve_reference(b))
    assert np.linalg.norm(A @ out["x"] - b) <= 1e-12 * np.linalg.norm(b)
