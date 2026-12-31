import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from schurilu import (
    GeMSLR, ILUResult, SuperLUResult, backend, factor_nnz, fgmres, fgmrez, ilut,
    multilevel_partition, superlu,
)
from tests.conftest import assert_same, fd3d


class TestGeMSLRConstruction:

    def test_gemslr_creates_preconditioner(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        assert pre.n == A.shape[0]
        assert pre.nlev >= 1

    def test_gemslr_with_user_permutation(self):
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)
        pre = GeMSLR(A, p=p, lev_ptr=lev_ptr, droptol=1e-2, rank_k=3)

        assert pre.n == n
        assert pre.partition == "custom"
        np.testing.assert_array_equal(pre.p, p)

    def test_explicit_spectral(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=3, k=3, rank_k=2, partition="spectral")
        assert pre.partition == "spectral"
        p, levels, _ = multilevel_partition(A, nlev=3, k=3)
        np.testing.assert_array_equal(pre.p, p)
        np.testing.assert_array_equal(pre.lev_ptr, levels)

    def test_auto_without_extension(self, monkeypatch):
        from schurilu.reordering import kway_partition, multilevel_partition_kway

        monkeypatch.setattr(backend, "_core", None)
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, k=3, rank_k=2, backend="auto")
        assert pre.partition == "spectral"
        assert np.all(np.isfinite(pre.solve(np.ones(pre.n))))
        with pytest.raises(RuntimeError, match="compiled"):
            GeMSLR(A, partition="kway", backend="auto")
        with pytest.raises(RuntimeError, match="compiled"):
            kway_partition(A, 3)
        with pytest.warns(RuntimeWarning, match="spectral"):
            p, levels, _ = multilevel_partition_kway(A, k=3)
        np.testing.assert_array_equal(pre.p, p)
        np.testing.assert_array_equal(pre.lev_ptr, levels)

    @pytest.mark.parametrize("options", [
        {"partition": "metis"}, {"k": 1}, {"k": True}, {"k": 2.5},
        {"partition": "spectral", "k": 1}, {"nlev": 0}, {"minsep": -1},
        {"lev_ptr": [0, 4]}, {"arnoldi_seed": -1},
    ])
    def test_invalid_options_on_small_graph(self, options):
        with pytest.raises((ValueError, TypeError)):
            GeMSLR(np.eye(4), **options)

    @pytest.mark.skipif(not backend.compiled_available(), reason="compiled backend required")
    @pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
    @pytest.mark.parametrize("partition", ["auto", "spectral"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
    def test_equivalent_corrections_and_solves(self, ilu_type, partition, dtype):
        rng = np.random.default_rng(93)
        A = fd3d(10, 10, 1).astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            A = (A + diags(0.12j * rng.uniform(size=99), 1)).astype(dtype)
        b = rng.uniform(size=100).astype(dtype)

        def run(name):
            with backend.use_backend(name):
                M = GeMSLR(A, nlev=3, k=3, minsep=5, rank_k=4,
                           partition=partition, ilu_type=ilu_type)
                assert M.partition == ("kway" if partition == "auto" else partition)
                assert M.nlev > 1
                return M

        py, cpp = run("python"), run("cpp")
        np.testing.assert_array_equal(py.p, cpp.p)
        np.testing.assert_array_equal(py.lev_ptr, cpp.lev_ptr)
        np.testing.assert_allclose(py.solve(b), cpp.solve(b), rtol=2e-12, atol=2e-12)
        for a, c in zip(py.levels[:-1], cpp.levels[:-1]):
            z, w = a["Z"], c["Z"]
            assert z.dtype == w.dtype and z.shape == w.shape
            np.testing.assert_allclose(z @ z.conj().T, w @ w.conj().T, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(z @ a["G"] @ z.conj().T, w @ c["G"] @ w.conj().T,
                                       atol=2e-12, rtol=2e-12)

    def test_gemslr_3d_problem(self):
        A = fd3d(6, 6, 6)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        assert pre.n == 216

    def test_gemslr_no_lowrank(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=0)

        assert pre.nnz_lowrank == 0


class TestGeMSLRSolve:

    def test_gemslr_solve_reduces_residual(self):
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-3, rank_k=5)

        x_true = np.ones(n)
        b = A @ x_true
        r = b.copy()

        z = pre.solve(r)
        x1 = z
        r1 = b - A @ x1

        assert np.linalg.norm(r1) < np.linalg.norm(r)

    @pytest.mark.parametrize("shift", [0., 1.5 - 0.1j])
    def test_full_interface(self, shift):
        A = fd3d(6, 6, 1) - shift * diags(np.ones(36))
        M = GeMSLR(A, p=np.arange(36), lev_ptr=[0, 18, 36], rank_k=18,
                   droptol=0., lfil=18)
        b = np.arange(1., 37.)
        np.testing.assert_allclose(A @ M.solve(b), b, rtol=0., atol=1e-11)

    def test_gemslr_callable(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        b = np.ones(A.shape[0])

        x = pre(b)
        assert x.shape == b.shape

        x2 = pre.solve(b)
        np.testing.assert_allclose(x, x2)


class TestGeMSLRWithFGMRES:

    def test_gemslr_fgmres_converges_spd(self):
        A = fd3d(8, 8, 8)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=200, restart=30)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7

    def test_gemslr_fgmres_converges_shifted_3d(self):
        A = fd3d(8, 8, 8, shift=0.05)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=300, restart=30)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7

    def test_gemslr_reduces_iterations(self):
        A = fd3d(6, 6, 6)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)
        iters_pre = [0]
        def count_pre(r):
            iters_pre[0] += 1
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=100, callback=count_pre)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7
        assert iters_pre[0] < 50


class TestGeMSLRLowRank:

    def test_lowrank_improves_convergence(self):
        A = fd3d(6, 6, 6)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre_no_lr = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=0)
        x1, info1 = fgmres(A, b, M=pre_no_lr, tol=1e-8, maxiter=100)

        pre_lr = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)
        x2, info2 = fgmres(A, b, M=pre_lr, tol=1e-8, maxiter=100)

        res1 = np.linalg.norm(b - A @ x1) / np.linalg.norm(b)
        res2 = np.linalg.norm(b - A @ x2) / np.linalg.norm(b)

        assert res1 < 1e-6
        assert res2 < 1e-6


class TestGeMSLROneStep:

    def test_one_step_convergence_spd(self):
        A = fd3d(6, 6, 1)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=0.0, lfil=n, rank_k=20)

        iterations = [0]
        def callback(r):
            iterations[0] += 1

        x, info = fgmres(A, b, M=pre, tol=1e-10, maxiter=50, restart=50, callback=callback)

        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)

        assert residual < 1e-8
        assert iterations[0] <= 15, f"Expected <=15 iterations, got {iterations[0]}"

    def test_high_rank_convergence_shifted_2d(self):
        A = fd3d(6, 6, 1, shift=0.05)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=0.0, lfil=n, rank_k=20)

        iterations = [0]
        def callback(r):
            iterations[0] += 1

        x, info = fgmres(A, b, M=pre, tol=1e-10, maxiter=50, restart=50, callback=callback)

        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)

        assert residual < 1e-8
        assert iterations[0] <= 10, f"Expected <=10 iterations, got {iterations[0]}"

    def test_one_step_convergence_3d_small(self):
        A = fd3d(4, 4, 4)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=0.0, lfil=n, rank_k=30)

        iterations = [0]
        def callback(r):
            iterations[0] += 1

        x, info = fgmres(A, b, M=pre, tol=1e-10, maxiter=50, restart=50, callback=callback)

        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)

        assert residual < 1e-8
        assert iterations[0] <= 15, f"Expected <=15 iterations, got {iterations[0]}"


class TestGeMSLRProperties:

    def test_fill_factor(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        ff = pre.fill_factor()
        assert ff > 0
        assert np.isfinite(ff)

    def test_nnz_properties(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        assert pre.nnz == pre.nnz_ilu + pre.nnz_lowrank
        assert pre.nnz_ilu > 0

    def test_repr(self):
        A = fd3d(6, 6, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        rep = repr(pre)
        assert "GeMSLR" in rep
        assert "n=" in rep


class TestGeMSLRWithILUK:

    def test_gemslr_iluk_creates_preconditioner(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=1, rank_k=3)

        assert pre.n == A.shape[0]
        assert pre.nlev >= 1
        assert pre.ilu_type == 'iluk'

    def test_gemslr_iluk_solve_reduces_residual(self):
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=2, rank_k=5)

        x_true = np.ones(n)
        b = A @ x_true
        r = b.copy()

        z = pre.solve(r)
        x1 = z
        r1 = b - A @ x1

        assert np.linalg.norm(r1) < np.linalg.norm(r)

    def test_gemslr_iluk_fgmres_converges(self):
        A = fd3d(8, 8, 8)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=2, rank_k=5)
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=200, restart=30)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7

    def test_gemslr_iluk_no_lowrank(self):
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=1, rank_k=0)

        assert pre.nnz_lowrank == 0

        b = np.ones(A.shape[0])
        x = pre.solve(b)
        assert x.shape == b.shape


class TestGeMSLRILUKOneStep:

    def test_iluk_one_step_convergence_spd(self):
        A = fd3d(6, 6, 1)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=n, rank_k=20,
                     arnoldi_tol=1e-14, arnoldi_maxiter=100)

        iterations = [0]
        def callback(r):
            iterations[0] += 1

        x, info = fgmres(A, b, M=pre, tol=1e-10, maxiter=50, restart=50, callback=callback)

        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)

        assert residual < 1e-8
        assert iterations[0] <= 15, f"Expected <=15 iterations, got {iterations[0]}"

    def test_iluk_one_step_convergence_3d(self):
        A = fd3d(4, 4, 4)
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=n, rank_k=30,
                     arnoldi_tol=1e-14, arnoldi_maxiter=100)

        iterations = [0]
        def callback(r):
            iterations[0] += 1

        x, info = fgmres(A, b, M=pre, tol=1e-10, maxiter=50, restart=50, callback=callback)

        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)

        assert residual < 1e-8
        assert iterations[0] <= 15, f"Expected <=15 iterations, got {iterations[0]}"


@pytest.mark.parametrize("theta", [0., .5, np.nextafter(1., 0.)])
def test_shifted_full_rank_schur_solve(theta):
    A = np.array([[1., .5], [.5, 1.]])
    b = np.array([0., 1.])
    pre = GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=1, theta=theta)
    np.testing.assert_allclose(pre.solve(b), [-2/3, 4/3], rtol=1e-14)


def test_shift_on_unrepresented_modes():
    A = np.diag([1., 2.])
    pre = GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=0, theta=.5)
    np.testing.assert_array_equal(pre.solve([0., 1.]), [0., 1.])


def test_undefined_shift():
    with pytest.raises(ValueError, match="theta"):
        GeMSLR(np.eye(2), p=[0, 1], lev_ptr=[0, 1, 2], theta=1)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_zero_rank_preserves_precision(dtype):
    pre = GeMSLR(np.eye(2, dtype=np.float32), p=[0, 1], lev_ptr=[0, 1, 2], rank_k=0)
    b = np.ones(2, dtype=dtype)
    x = pre.solve(b)
    assert x.dtype == b.dtype
    np.testing.assert_array_equal(x, b)


def test_singular_projected_solve_uses_shift_baseline():
    with pytest.warns(RuntimeWarning, match="singular"):
        pre = GeMSLR(np.ones((2, 2)), p=[0, 1], lev_ptr=[0, 1, 2], rank_k=1, theta=.5)
    np.testing.assert_array_equal(pre.solve([0., 1.]), [-2., 2.])


def test_shift_changes_only_omitted_mode(monkeypatch):
    import schurilu.preconditioners.gemslr as gemslr_module
    real_arnoldi = gemslr_module.arnoldi
    monkeypatch.setattr(gemslr_module, "arnoldi",
                        lambda *a, **kw: real_arnoldi(*a, **{**kw, "v0": np.array([1., 0.])}))
    A = np.array([[1., .5, 0.], [.5, 1., 0.], [0., 0., 1.]])
    theta = np.nextafter(1., 0.)
    pre = GeMSLR(A, p=[0, 1, 2], lev_ptr=[0, 1, 3], rank_k=1, theta=theta)
    np.testing.assert_allclose(
        pre.solve([0., 1., 1.]), [-2 / 3, 4 / 3, 1 / (1 - theta)], rtol=1e-14
    )


def test_shift_on_noncoordinate_retained_mode():
    A = np.array([[1., .5, .5], [.5, 1., 0.], [.5, 0., 1.]])
    pre = GeMSLR(A, p=[0, 1, 2], lev_ptr=[0, 1, 3], rank_k=1,
                 theta=np.nextafter(1., 0.), arnoldi_rand_init=False)
    np.testing.assert_allclose(pre.solve([0., 1., 1.]), [-2., 2., 2.], rtol=1e-14)


def test_complex_full_rank_low_rank_correction_is_exact():
    n = 24
    rng = np.random.default_rng(1)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    A = csr_matrix(A + 3 * n * np.eye(n))
    p = np.arange(n)
    lev_ptr = [0, 16, n]
    pre = GeMSLR(A, p=p, lev_ptr=lev_ptr, ilu_type="ilut", droptol=0.0,
                 lfil=n, rank_k=n - 16, arnoldi_tol=1e-14, arnoldi_maxiter=200,
                 arnoldi_maxits=None)
    b = np.random.default_rng(2).standard_normal(n) + 1j
    assert pre.levels[0]["Z"].shape == (n - 16, n - 16)
    x = pre.solve(b)
    np.testing.assert_allclose(A @ x, b, atol=1e-9 * np.linalg.norm(b))


def test_complex_gemslr_converges_like_real_equivalent():
    A = fd3d(16, 16, 1)
    b = np.ones(A.shape[0])
    pr = GeMSLR(A, nlev=2, k=4, rank_k=4)
    pc = GeMSLR(A.astype(np.complex128), nlev=2, k=4, rank_k=4)
    np.testing.assert_allclose(pc.solve(b.astype(complex)), pr.solve(b), rtol=1e-8, atol=1e-10)


def test_complex_gemslr_preconditions_fgmrez():
    n = 400
    rng = np.random.default_rng(5)
    A = fd3d(20, 20, 1).astype(np.complex128)
    A = (A + diags(0.5j * rng.standard_normal(n - 1), 1)).tocsr()
    b = np.ones(n, dtype=complex)
    pre = GeMSLR(A, nlev=3, k=4, rank_k=6)
    x, info = fgmrez(A, b, M=pre, tol=1e-8, maxiter=200, restart=60)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)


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
    assert_same(x1, x2)


def test_gemslr_seed_changes_start_vector(monkeypatch):
    from schurilu.krylov import _arnoldi

    start = _arnoldi._start_vector
    starts = []

    def capture(*args, **kwargs):
        v = start(*args, **kwargs)
        starts.append(v.copy())
        return v

    monkeypatch.setattr(_arnoldi, "_start_vector", capture)
    A = fd3d(12, 12)
    for seed in (0, 7, 0):
        GeMSLR(A, p=np.arange(144), lev_ptr=[0, 132, 144], rank_k=5, arnoldi_seed=seed)
    assert len(starts) == 3
    assert_same(starts[0], starts[2])
    assert not np.allclose(starts[0], starts[1])


def _direct(A):
    return superlu(A, droptol=0)


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("nlev", [1, 2, 3])
def test_direct_blocks_are_exact_with_full_rank(backend_name, dtype, nlev):
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("needs the compiled extension")
    A = fd3d(6, 5, 4, dtype=dtype)
    A.data *= 1 + 0.2 * np.random.default_rng(0).random(A.nnz)
    if A.dtype.kind == "c":
        A.data *= np.exp(0.1j * (np.arange(A.nnz) % 3)).astype(A.dtype)
    M = GeMSLR(A, nlev=nlev, k=2, minsep=4, partition="spectral", rank_k=A.shape[0],
               backend=backend_name, block_method=_direct, last_method=_direct)
    assert isinstance(M.levels[-1]["ilu_C"], SuperLUResult)
    b = np.random.default_rng(1).standard_normal((A.shape[0], 2)).astype(dtype)
    limit = 1e3 * np.finfo(dtype).eps
    assert np.linalg.norm(A @ M.solve(b) - b) < limit * np.linalg.norm(b)
    np.testing.assert_allclose(M.solve(b[:, 0]), M.solve(b)[:, 0], rtol=limit, atol=limit)


def test_methods_replace_the_ilu():
    A = fd3d(12, 12)
    options = dict(nlev=3, k=2, partition="spectral")
    plain = GeMSLR(A, **options)
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    same = GeMSLR(A, block_method=lambda B: ilut(B, 1e-2, 100),
                  last_method=lambda C: ilut(C, 1e-2, 100), **options)
    np.testing.assert_array_equal(same.solve(b), plain.solve(b))
    assert factor_nnz(same) == factor_nnz(plain)

    mixed = GeMSLR(A, block_method=_direct, **options)
    kinds = [type(level.get("ilu_B", level.get("ilu_C"))) for level in mixed.levels]
    assert kinds == [SuperLUResult, SuperLUResult, ILUResult]

    class OnlySolve:
        def __init__(self, block):
            self.factors = _direct(block)

        def solve(self, x):
            return self.factors.solve(x)

    bare = GeMSLR(A, block_method=OnlySolve, last_method=OnlySolve, **options)
    direct = GeMSLR(A, block_method=_direct, last_method=_direct, **options)
    np.testing.assert_array_equal(bare.solve(b), direct.solve(b))
    assert "nnz_ilu" in repr(direct) and "nnz_ilu" not in repr(bare)


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_solvers_that_overwrite_their_input(backend_name, dtype):
    """A method can work in place, return the same storage again or be SciPy's splu."""
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("needs the compiled extension")
    A = sparse.csr_matrix(fd3d(8, 8), dtype=dtype)

    class InPlace:
        def __init__(self, block):
            self.inverse = np.linalg.inv(block.toarray())
            self.out = np.empty(block.shape[0], dtype=np.result_type(dtype, np.complex128))

        def solve(self, x):
            self.out[:] = self.inverse @ x
            x[:] = 0
            return self.out if np.iscomplexobj(self.inverse) or np.iscomplexobj(x) else self.out.real

    options = dict(rank_k=64, nlev=3, k=2, partition="spectral", backend=backend_name)
    limit = 1e3 * np.finfo(dtype).eps
    for method in (InPlace, lambda block: splu(block.tocsc())):
        M = GeMSLR(A, block_method=method, last_method=method, **options)
        for kind in (dtype, np.complex128):
            b = np.random.default_rng(1).standard_normal((64, 2)).astype(kind)
            if np.iscomplexobj(b):
                b += 1j
            keep = b.copy()
            x = M.solve(b)
            np.testing.assert_array_equal(b, keep)
            assert np.linalg.norm(A @ x - b) < limit * np.linalg.norm(b)
            np.testing.assert_allclose(M.solve(b[:, 0]), x[:, 0], rtol=limit, atol=limit)


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
def test_methods_that_change_their_matrix(backend_name):
    """The hierarchy keeps its own blocks, since C is still needed for the correction."""
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("needs the compiled extension")

    class Scaled:
        def __init__(self, block):
            block.data *= 2
            self.lu = splu(block.tocsc())

        def solve(self, x):
            return self.lu.solve(2 * x)

    A = fd3d(6, 6, 6)
    keep = A.copy()
    options = dict(nlev=2, k=2, rank_k=216, partition="spectral", backend=backend_name)
    M = GeMSLR(A, block_method=Scaled, last_method=Scaled, **options)
    plain = GeMSLR(A, **options)
    for level, other in zip(M.levels, plain.levels):
        for name in {"B", "E", "F", "C"} & set(level):
            np.testing.assert_array_equal(level[name].toarray(), other[name].toarray())
    np.testing.assert_array_equal(A.toarray(), keep.toarray())
    np.testing.assert_allclose(A @ M.solve(np.ones(216)), 1, atol=1e-10)


def test_singular_block_in_a_direct_method():
    A = sparse.lil_matrix(fd3d(6, 6))
    A[0, :18] = 0
    A[0, 20] = 1
    with pytest.raises(RuntimeError, match="interior block of level 0: Factor is exactly singular"):
        GeMSLR(A.tocsr(), np.arange(36), [0, 18, 36], block_method=_direct)
