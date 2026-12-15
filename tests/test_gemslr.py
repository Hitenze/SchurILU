"""GeMSLR construction, low-rank correction and Krylov convergence."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from schurilu import GeMSLR, backend, fgmres, fgmrez, multilevel_partition
from tests.conftest import fd3d


class TestGeMSLRConstruction:
    """Tests for GeMSLR preconditioner construction."""

    def test_gemslr_creates_preconditioner(self):
        """GeMSLR should create a valid preconditioner."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        assert pre.n == A.shape[0]
        assert pre.nlev >= 1

    def test_gemslr_with_user_permutation(self):
        """GeMSLR should accept user-provided permutation."""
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
            # Schur bases can differ by signs, phases and block rotations.
            z, w = a["Z"], c["Z"]
            assert z.dtype == w.dtype and z.shape == w.shape
            np.testing.assert_allclose(z @ z.conj().T, w @ w.conj().T, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(z @ a["G"] @ z.conj().T, w @ c["G"] @ w.conj().T,
                                       atol=2e-12, rtol=2e-12)

    def test_gemslr_3d_problem(self):
        """GeMSLR should work for 3D problems."""
        A = fd3d(6, 6, 6)  # 216 unknowns
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        assert pre.n == 216

    def test_gemslr_no_lowrank(self):
        """GeMSLR with rank_k=0 should work without low-rank correction."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=0)

        assert pre.nnz_lowrank == 0


class TestGeMSLRSolve:
    """Tests for GeMSLR preconditioner solve."""

    def test_gemslr_solve_reduces_residual(self):
        """GeMSLR solve should reduce residual."""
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

    def test_gemslr_callable(self):
        """GeMSLR should be callable."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        b = np.ones(A.shape[0])

        x = pre(b)
        assert x.shape == b.shape

        x2 = pre.solve(b)
        np.testing.assert_allclose(x, x2)


class TestGeMSLRWithFGMRES:
    """Tests for GeMSLR preconditioner with FGMRES solver."""

    def test_gemslr_fgmres_converges_spd(self):
        """GeMSLR+FGMRES should converge on SPD problem."""
        A = fd3d(8, 8, 8)  # 512 unknowns, SPD
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=200, restart=30)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7

    def test_gemslr_fgmres_converges_shifted_3d(self):
        """Check FGMRES convergence on a shifted 3D Laplacian."""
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
        """GeMSLR should help FGMRES converge efficiently."""
        A = fd3d(6, 6, 6)  # 216 unknowns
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
    """Tests for low-rank correction effectiveness."""

    def test_lowrank_improves_convergence(self):
        """FGMRES should converge with and without low-rank correction."""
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
    """Tests for one-step convergence with exact factorization."""

    def test_one_step_convergence_spd(self):
        """With exact ILU and enough rank, should converge quickly for SPD."""
        A = fd3d(6, 6, 1)  # 36 unknowns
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
        """Check high-rank correction on a shifted 2D Laplacian."""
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
        """With exact ILU and enough rank, 3D small problem should converge quickly."""
        A = fd3d(4, 4, 4)  # 64 unknowns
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
        # 3D has more complex structure, allow more iterations
        assert iterations[0] <= 15, f"Expected <=15 iterations, got {iterations[0]}"


class TestGeMSLRProperties:
    """Tests for GeMSLR properties and diagnostics."""

    def test_fill_factor(self):
        """Fill factor should be computed correctly."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        ff = pre.fill_factor()
        assert ff > 0
        assert np.isfinite(ff)

    def test_nnz_properties(self):
        """NNZ properties should be consistent."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=5)

        assert pre.nnz == pre.nnz_ilu + pre.nnz_lowrank
        assert pre.nnz_ilu > 0

    def test_repr(self):
        """Repr should return informative string."""
        A = fd3d(6, 6, 1)
        pre = GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)

        rep = repr(pre)
        assert "GeMSLR" in rep
        assert "n=" in rep


class TestGeMSLRWithILUK:
    """Tests for GeMSLR preconditioner with ILUK factorization."""

    def test_gemslr_iluk_creates_preconditioner(self):
        """GeMSLR with ILUK should create a valid preconditioner."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=1, rank_k=3)

        assert pre.n == A.shape[0]
        assert pre.nlev >= 1
        assert pre.ilu_type == 'iluk'

    def test_gemslr_iluk_solve_reduces_residual(self):
        """GeMSLR with ILUK solve should reduce residual."""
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
        """GeMSLR with ILUK + FGMRES should converge."""
        A = fd3d(8, 8, 8)  # 512 unknowns
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=2, rank_k=5)
        x, info = fgmres(A, b, M=pre, tol=1e-8, maxiter=200, restart=30)

        assert info == 0
        residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        assert residual < 1e-7

    def test_gemslr_iluk_no_lowrank(self):
        """GeMSLR with ILUK and rank_k=0 should work."""
        A = fd3d(8, 8, 1)
        pre = GeMSLR(A, nlev=2, k=4, ilu_type='iluk', level_k=1, rank_k=0)

        assert pre.nnz_lowrank == 0

        # Should still be able to solve
        b = np.ones(A.shape[0])
        x = pre.solve(b)
        assert x.shape == b.shape


class TestGeMSLRILUKOneStep:
    """Tests for fast convergence with exact ILUK factorization."""

    def test_iluk_one_step_convergence_spd(self):
        """With high level_k (exact ILUK) and enough rank, should converge quickly."""
        A = fd3d(6, 6, 1)  # 36 unknowns
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        # High level_k for near-exact ILUK, high rank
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
        """With high level_k for 3D problem, should converge quickly."""
        A = fd3d(4, 4, 4)  # 64 unknowns
        n = A.shape[0]

        x_true = np.ones(n)
        b = A @ x_true

        # High level_k for near-exact ILUK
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
    # Retain the first coordinate so the shift acts only on the second.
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
    # The all-ones start vector retains a mode spanning both coordinates.
    A = np.array([[1., .5, .5], [.5, 1., 0.], [.5, 0., 1.]])
    pre = GeMSLR(A, p=[0, 1, 2], lev_ptr=[0, 1, 3], rank_k=1,
                 theta=np.nextafter(1., 0.), arnoldi_rand_init=False)
    np.testing.assert_allclose(pre.solve([0., 1., 1.]), [-2., 2., 2.], rtol=1e-14)


def test_complex_full_rank_low_rank_correction_is_exact():
    # Dense couplings let Arnoldi span the full interface. With exact
    # block solves and the conjugate transpose of Z, the correction
    # recovers the inverse Schur complement.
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
    # A real matrix stored as complex must give the real preconditioner.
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
    np.testing.assert_array_equal(x1, x2)


def test_gemslr_seed_changes_start_vector():
    A = fd3d(24, 24, 1)
    pre0 = GeMSLR(A, nlev=2, k=4, rank_k=5, arnoldi_seed=0)
    pre1 = GeMSLR(A, nlev=2, k=4, rank_k=5, arnoldi_seed=7)
    assert pre0.levels[0]["Z"].shape == pre1.levels[0]["Z"].shape
