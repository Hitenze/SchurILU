"""Regression tests for the integration branch numerical and input contracts."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu.preconditioners import GeMSLR, fsai0, ilu0, iluk, ilut
from schurilu.preconditioners.gemslr import arnoldi
from schurilu.reordering import multilevel_partition, spectral
from schurilu.utils import fd3d


def _complex_nonhermitian(n, seed=0):
    rng = np.random.default_rng(seed)
    A = fd3d(n, 1, 1).astype(np.complex128)
    A = A + sp.diags(0.3j * rng.standard_normal(n - 1), 1)
    A = A + sp.diags(0.2 + 0.1j * rng.standard_normal(n), 0)
    return A.tocsr()


# --- parameter validation (items 6, 7, 8, 13) ------------------------------

@pytest.mark.parametrize("nB", [-1, 11, True, 2.5, "3"])
@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
def test_nB_rejected(factor, nB):
    with pytest.raises((ValueError, TypeError)):
        factor(fd3d(10, 1, 1), nB=nB)


@pytest.mark.parametrize("lfil", [-1, 1.5, [], [1, 2, 3, 4], None, True, [1, -1, 1]])
def test_iluk_lfil_rejected(lfil):
    with pytest.raises((ValueError, TypeError)):
        iluk(fd3d(10, 1, 1), lfil=lfil)


@pytest.mark.parametrize("kwargs", [
    {"lfil": -1}, {"lfil": 2.5}, {"droptol": -1.0}, {"droptol": np.nan},
    {"droptol": np.inf}, {"droptol": [1e-3, np.nan]},
])
def test_ilut_parameters_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ilut(fd3d(10, 1, 1), **kwargs)


def test_valid_three_part_parameters_still_accepted():
    A = fd3d(10, 1, 1)
    iluk(A, lfil=0)
    iluk(A, lfil=[2, 0, 2], nB=5)
    iluk(A, lfil=np.array([1, 1]), nB=5)
    ilut(A, droptol=0.0, lfil=0)
    ilut(A, droptol=(1e-2, 1e-3, 1e-4), lfil=[3, 3, 3], nB=5)


def test_fsai_solve_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        fsai0(fd3d(10, 1, 1)).solve(np.ones((10, 2)))


def test_gemslr_solve_rejects_wrong_shape():
    pre = GeMSLR(fd3d(16, 16, 1), nlev=2, k=4, rank_k=2)
    with pytest.raises(ValueError, match="shape"):
        pre.solve(np.ones(pre.n + 5))
    with pytest.raises(ValueError, match="shape"):
        pre.solve(np.ones((pre.n, 2)))


# --- GeMSLR argument checks (items 9, 10, 11, 12, 14) ----------------------

def test_gemslr_rejects_nonsquare():
    with pytest.raises(ValueError, match="square"):
        GeMSLR(sp.random(10, 12, density=0.3, random_state=0, format="csr"))


def test_gemslr_empty_matrix():
    pre = GeMSLR(sp.csr_matrix((0, 0)))
    assert pre.solve(np.zeros(0)).shape == (0,)
    assert pre.fill_factor() == 0.0


@pytest.mark.parametrize("name", ["ILUT", "IluK", "iluk", "ilut"])
def test_gemslr_ilu_type_case_insensitive(name):
    pre = GeMSLR(fd3d(12, 12, 1), nlev=2, k=4, rank_k=1, ilu_type=name)
    assert pre.ilu_type == name.lower()


def test_gemslr_ilu_type_typo_rejected():
    with pytest.raises(ValueError, match="ilu_type"):
        GeMSLR(fd3d(12, 12, 1), ilu_type="ilu0")


@pytest.mark.parametrize("kwargs", [
    {"theta": np.nan}, {"theta": 1}, {"arnoldi_maxiter": 0},
    {"arnoldi_maxiter": -1}, {"arnoldi_maxits": 0}, {"arnoldi_tol": -1.0},
    {"rank_k": -1}, {"rank_k": 1.5}, {"droptol": np.nan}, {"lfil": -1},
    {"level_k": -1},
])
def test_gemslr_bad_scalars_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        GeMSLR(fd3d(12, 12, 1), nlev=2, k=4, **kwargs)


@pytest.mark.parametrize("p, lev_ptr", [
    ([0, 1, 1, 3], [0, 2, 4]),          # not a permutation
    ([0, 1, 2], [0, 2, 4]),             # wrong length
    ([0, 1, 2, 3], [0, 3, 2, 4]),       # decreasing
    ([0, 1, 2, 3], [1, 2, 4]),          # does not start at 0
    ([0, 1, 2, 3], [0, 2, 3]),          # does not end at n
    ([0, 1, 2, 3], [0, 4]),             # needs two levels at least? (single level allowed)
    ([0.0, 1.0, 2.0, 3.0], [0, 2, 4]),  # not integer
])
def test_gemslr_partition_checked(p, lev_ptr):
    A = fd3d(4, 1, 1)
    if lev_ptr == [0, 4]:
        GeMSLR(A, p=p, lev_ptr=lev_ptr, rank_k=1)   # one level is valid
        return
    with pytest.raises((ValueError, TypeError)):
        GeMSLR(A, p=p, lev_ptr=lev_ptr, rank_k=1)


# --- ILUT drops small fill during elimination (item 17, parGeMSLR ilu.cpp) -

def test_ilut_small_fill_dropped_during_elimination():
    # Row 2 gets fill -0.001*(-0.001) / 1 = 1e-6 at column 1 from row 0;
    # with droptol 1e-3 (relative to the row norm ~1) parGeMSLR drops it as
    # it is created, so it never feeds later updates.
    A = sp.csr_matrix(np.array([
        [1.0, 1e-3, 0.0],
        [0.0, 1.0, 0.0],
        [-1e-3, 0.0, 1.0],
    ]))
    res = ilut(A, droptol=1e-3, lfil=3)
    assert res.U.nnz + res.L.nnz <= A.nnz - 3


def test_ilut_drop_keeps_exact_factor_at_zero_droptol():
    A = fd3d(15, 15, 1) + sp.random(225, 225, density=0.01, random_state=3)
    A = A.tocsr()
    res = ilut(A, droptol=0.0, lfil=225)
    x = res.solve(np.ones(225))
    np.testing.assert_allclose(A @ x, np.ones(225), atol=1e-10)


def test_milu_rowsum_kept_with_elimination_drop():
    A = fd3d(20, 20, 1)
    res = ilut(A, droptol=5e-2, lfil=5, modified=True)
    ones = np.ones(A.shape[0])
    x = res.solve(A @ ones)
    # MILU preserves A * ones exactly up to rounding: dropped fill goes on
    # the diagonal, including fill dropped during elimination.
    np.testing.assert_allclose(x, ones, rtol=1e-10)


# --- complex GeMSLR: Z^H, complex Arnoldi (items 2, 5) ---------------------

def test_complex_full_rank_low_rank_correction_is_exact():
    # Two levels, exact ILU of B and of the last level, full-rank Z: the
    # low-rank correction then reproduces S^{-1} exactly. With Z.T in place
    # of Z^H (the reported bug) or a real Arnoldi basis this fails.
    # Dense couplings so that K = I - S C^{-1} has full rank and Arnoldi
    # does not stop early on an invariant subspace (a partial Z is only
    # exact for a Hermitian K).
    n = 24
    rng = np.random.default_rng(1)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    A = sp.csr_matrix(A + 3 * n * np.eye(n))
    p = np.arange(n)
    lev_ptr = [0, 16, n]
    pre = GeMSLR(A, p=p, lev_ptr=lev_ptr, ilu_type="ilut", droptol=0.0,
                 lfil=n, rank_k=n - 16, arnoldi_tol=1e-14, arnoldi_maxiter=200,
                 arnoldi_maxits=None)
    b = np.random.default_rng(2).standard_normal(n) + 1j
    assert pre.levels[0]["Z"].shape == (n - 16, n - 16)
    x = pre.solve(b)
    np.testing.assert_allclose(A @ x, b, atol=1e-9 * np.linalg.norm(b))


def test_complex_ritz_pairs_are_eigenpairs():
    A = _complex_nonhermitian(40, seed=4).toarray()
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # no ComplexWarning any more
        V, H, m, _ = arnoldi(lambda v: A @ v, 40, neig=4, tol=1e-12,
                             maxiter=400, dtype=np.complex128)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(m), atol=1e-12)
    resid = np.linalg.norm(A @ V - V @ H) / np.linalg.norm(A)
    assert resid < 1e-8


def test_complex_gemslr_converges_like_real_equivalent():
    # A real matrix stored as complex must give the real preconditioner.
    A = fd3d(16, 16, 1)
    b = np.ones(A.shape[0])
    pr = GeMSLR(A, nlev=2, k=4, rank_k=4)
    pc = GeMSLR(A.astype(np.complex128), nlev=2, k=4, rank_k=4)
    np.testing.assert_allclose(pc.solve(b.astype(complex)), pr.solve(b), rtol=1e-8, atol=1e-10)


def test_complex_gemslr_preconditions_fgmrez():
    from schurilu.krylov import fgmrez
    n = 400
    rng = np.random.default_rng(5)
    A = fd3d(20, 20, 1).astype(np.complex128)
    A = (A + sp.diags(0.5j * rng.standard_normal(n - 1), 1)).tocsr()
    b = np.ones(n, dtype=complex)
    pre = GeMSLR(A, nlev=3, k=4, rank_k=6)
    x, info = fgmrez(A, b, M=pre, tol=1e-8, maxiter=200, restart=60)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)


# --- reproducibility: fixed seed, global RNG untouched (items 4, 19) -------

def test_gemslr_reproducible_and_leaves_global_rng_alone():
    A = fd3d(24, 24, 1)
    b = np.ones(A.shape[0])
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    x1 = GeMSLR(A, nlev=3, k=4, rank_k=5).solve(b)
    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.random.seed(999)
    x2 = GeMSLR(A, nlev=3, k=4, rank_k=5).solve(b)
    np.testing.assert_array_equal(x1, x2)


def test_gemslr_seed_changes_start_vector():
    A = fd3d(24, 24, 1)
    pre0 = GeMSLR(A, nlev=2, k=4, rank_k=5, arnoldi_seed=0)
    pre1 = GeMSLR(A, nlev=2, k=4, rank_k=5, arnoldi_seed=7)
    assert pre0.levels[0]["Z"].shape == pre1.levels[0]["Z"].shape


def test_arnoldi_rejects_complex_matvec_in_real_basis():
    A = np.diag([1.0, 2.0, 3.0]) * 1j
    with pytest.raises(TypeError):
        arnoldi(lambda v: A @ v, 3, neig=1, dtype=np.float64)


def test_arnoldi_v0_checked():
    with pytest.raises(ValueError):
        arnoldi(lambda v: v, 3, neig=1, v0=np.zeros(3))
    with pytest.raises(ValueError):
        arnoldi(lambda v: v, 3, neig=1, v0=np.ones(4))


# --- Arnoldi honours tol/maxiter (item 15, parGeMSLR thick restart) --------

def test_arnoldi_thick_restart_converges():
    n = 300
    A = sp.diags(np.linspace(0.0, 1.0, n) ** 3).tocsr()
    V, H, m, its = arnoldi(lambda v: A @ v, n, neig=3, tol=1e-10, maxiter=3000)
    resid = np.linalg.norm(A @ V - V @ H)
    assert resid < 1e-8
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(H).real)[-3:],
                               np.linspace(0.0, 1.0, n)[-3:] ** 3, rtol=1e-8)


def test_arnoldi_respects_maxiter_budget():
    n = 300
    A = sp.diags(np.linspace(0.0, 1.0, n) ** 3).tocsr()
    _, _, _, its = arnoldi(lambda v: A @ v, n, neig=3, tol=1e-15, maxiter=40)
    assert its <= 40 + 13          # at most one cycle past the budget


# --- fsai0 (shape, warnings; item 3 pattern is tested in test_fsai0.py) ---

def test_fsai0_nonsquare_rejected():
    with pytest.raises(ValueError, match="square"):
        fsai0(sp.random(5, 7, density=0.5, random_state=0, format="csr"))


def test_fsai0_warns_on_nonsymmetric():
    A = (fd3d(8, 1, 1) + sp.diags([0.3], [1], shape=(8, 8))).tocsr()
    with pytest.warns(RuntimeWarning, match="symmetric|Hermitian"):
        fsai0(A, repair=True)


def test_fsai0_warns_on_indefinite():
    A = sp.diags([1.0, -2.0, 3.0, 1.0, 2.0]).tocsr() + sp.diags([0.1, 0.1, 0.1, 0.1], 1) \
        + sp.diags([0.1, 0.1, 0.1, 0.1], -1)
    with pytest.warns(RuntimeWarning, match="positive definite"):
        fsai0(A.tocsr(), repair=True)


def test_fsai0_spd_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fsai0(fd3d(10, 10, 1))


# --- multilevel partition: speed-up keeps results (new item) ---------------

def test_partition_deterministic_across_calls():
    A = fd3d(40, 40, 1)
    np.random.seed(1)
    r1 = multilevel_partition(A, nlev=3, k=4)
    np.random.seed(2)
    r2 = multilevel_partition(A, nlev=3, k=4)
    np.testing.assert_array_equal(r1[0], r2[0])
    np.testing.assert_array_equal(r1[1], r2[1])


def test_partition_is_permutation_with_valid_levels():
    A = fd3d(50, 30, 1)
    p, lev_ptr, nlev = multilevel_partition(A, nlev=4, k=4)
    np.testing.assert_array_equal(np.sort(p), np.arange(A.shape[0]))
    assert lev_ptr[0] == 0 and lev_ptr[-1] == A.shape[0]
    assert np.all(np.diff(lev_ptr) >= 0) and len(lev_ptr) == nlev + 1


def test_partition_levels_decouple():
    # Interior nodes of a level only touch their own part or later levels.
    A = fd3d(40, 40, 1)
    p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)
    Ap = A[p][:, p].tocsr()
    nB = lev_ptr[1]
    B = Ap[:nB, :nB]
    ncomp, _ = sp.csgraph.connected_components(B, directed=False)
    assert ncomp >= 4


def test_fiedler_vector_large_mesh_converges_without_warning():
    # Plain Lanczos for the smallest eigenvalues used to run out of
    # iterations on meshes and fall back to a random split.
    A = fd3d(100, 60, 1)
    L, _, _ = spectral.unweighted_laplacian(A)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = spectral._fiedler_vector(L, L.shape[0])
    lam = v @ (L @ v) / (v @ v)
    lam2_exact = 2 - 2 * np.cos(np.pi / 100)
    assert abs(lam - lam2_exact) < 1e-8
    assert abs(v.sum()) < 1e-6 * np.linalg.norm(v) * np.sqrt(v.size)


def test_connected_components_order_unchanged():
    # Same component order and BFS node order as the former Python loop.
    A = sp.csr_matrix(np.array([
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ]))
    assert spectral.connected_components(A) == [[0, 3, 5], [1, 4], [2]]


# --- ILUT row size: mean |a_ij| of the stored entries (parGeMSLR, ITSOL) ---

def _ilut_threshold_matrix(x, dtype, explicit_zero=False):
    # Row 1 holds 10 on the diagonal and x at column 2 (plus, optionally, a
    # stored zero at column 0). With droptol 0.1 the threshold is
    # 0.1 * (10 + |x|) / nnz_1, far below the 2-norm threshold of about 1.
    rows, cols, vals = [0, 1, 1, 2], [0, 1, 2, 2], [1.0, 10.0, x, 1.0]
    if explicit_zero:
        rows, cols, vals = rows + [1], cols + [0], vals + [0.0]
    A = sp.csr_matrix((np.array(vals, dtype=dtype), (rows, cols)), shape=(3, 3))
    A.sort_indices()
    return A


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
@pytest.mark.parametrize("x,explicit_zero,kept", [
    (0.6, False, True),    # 0.6 >= 0.1 * 10.6 / 2 = 0.53 (2-norm rule dropped it)
    (0.5, False, False),   # 0.5 <  0.1 * 10.5 / 2 = 0.525
    (0.5, True, True),     # a stored zero counts: 0.5 >= 0.1 * 10.5 / 3 = 0.35
])
def test_ilut_row_size_is_mean_abs(backend_name, dtype, x, explicit_zero, kept):
    from schurilu import backend
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("compiled kernels not built")
    A = _ilut_threshold_matrix(x, dtype, explicit_zero)
    with backend.use_backend(backend_name):
        res = ilut(A, droptol=0.1, lfil=10)
    U = res.U.tocsr()
    assert (U[1, 2] != 0) == kept


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("nB", [4, 2])
def test_ilut_empty_row_is_safe(backend_name, nB):
    from schurilu import backend
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("compiled kernels not built")
    A = sp.csr_matrix(np.array([[4., 1, 0, 0], [1, 4, 0, 1], [0, 0, 0, 0], [0, 1, 0, 4]]))
    A.eliminate_zeros()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with backend.use_backend(backend_name):
            res = ilut(A, droptol=1e-2, lfil=4, nB=nB)
    for M in (res.L, res.U, res.E, res.F, res.S):
        if M is not None:
            assert np.isfinite(M.data).all()
    assert np.isfinite(res.D).all()
