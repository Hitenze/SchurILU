import sys
from importlib import import_module
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix

import schurilu
from schurilu.utils import rlap2d


def check_licenses(compiled: bool) -> None:
    dist = distribution("schurilu")
    root = Path(__file__).resolve().parents[1]
    expression = "MIT AND LGPL-2.1-only"
    notices = {"LICENSE", "LICENSE.LGPL-2.1-only", "NOTICE"}
    if compiled:
        expression += " AND BSD-3-Clause"
        notices.update({"LICENSE.nanobind", "LICENSE.robin-map"})
        sources = Path(schurilu.__file__).parent / "_native_src"
        for path in [root / "CMakeLists.txt", *(root / "src/cpp").glob("*.[ch]pp")]:
            assert (sources / path.relative_to(root)).read_bytes() == path.read_bytes(), path
    assert dist.metadata["License-Expression"] == expression
    assert set(dist.metadata.get_all("License-File") or ()) == notices
    for name in notices:
        assert dist.read_text(f"licenses/{name}") == (root / name).read_text(encoding="utf-8"), name


def check_numerics():
    """Exercise packaged Python submodules and both new native dispatch points."""
    from schurilu import distributed, eigen, estimators, gp, kernels

    assert callable(distributed.RowLayout.from_local_size)
    assert callable(eigen.mpi.near)
    assert callable(kernels.ptss.h2)
    X = np.linspace(-1., 1., 18)[:, None]
    K = kernels.matrix(X, noise=.25, length_scale=.21)
    dense = np.exp(-.5*((X-X.T)/.21)**2) + .25*np.eye(len(X))
    y = np.sin(3*X[:, 0])
    S = kernels.hss(K, leaf_size=5, compression_tol=1.e-10)
    P = S.factorize()
    np.testing.assert_allclose(dense @ P.solve(y), y, atol=1.e-8)
    np.testing.assert_allclose(estimators.logdet(S, P=P, probes=2, m=4).value,
                               np.linalg.slogdet(dense)[1], atol=1.e-7)
    fit = gp.fit_regressor(K, y, rank=4)
    np.testing.assert_allclose(dense @ fit.coefficients, y, atol=1.e-7)
    top = eigen.extreme(K, 1, which="LA", m=12)
    assert top.converged
    np.testing.assert_allclose(top.eigenvalues, np.linalg.eigvalsh(dense)[-1:], atol=1.e-8)
    A = np.diag([1., 2., 4.])
    b = np.ones(3)
    ev = eigen.eigs(A, 1, allow_dense=True)
    assert ev.converged
    np.testing.assert_allclose(ev.eigenvalues, [4.], atol=1.e-10)
    T = schurilu.lanczos_tridiagonal(A, b, m=3)
    np.testing.assert_allclose(T.quadrature(np.reciprocal), 1.75, atol=1.e-10)
    z = schurilu.pcg_snapshots(A, b, base=2, maxiter=3)
    np.testing.assert_allclose(A @ z.estimate(), b, atol=1.e-10)
    assert not {"mpi4py", "torch", "ptss", "ptss_cext"} & sys.modules.keys()


def main():
    assert "torch" not in sys.modules
    metadata = distribution("schurilu").metadata
    assert "parallel" in (metadata.get_all("Provides-Extra") or ())
    assert "distributed" in (metadata.get_all("Provides-Extra") or ())
    assert "chains" in (metadata.get_all("Provides-Extra") or ())
    assert metadata["Version"] == schurilu.__version__
    location = Path(schurilu.__file__).resolve()
    assert Path(sys.prefix).resolve() in location.parents, location
    A = csr_matrix([[2., 1.], [1., 3.]])
    b = np.array([1, 0])
    expected = "cpp" if schurilu.backend.compiled_available() else "python"
    if "--require-cpp" in sys.argv:
        assert expected == "cpp"
    if "--require-python" in sys.argv:
        assert expected == "python"
    check_licenses(expected == "cpp")
    for name in ("eigen", "kernels", "gp", "estimators", "distributed"):
        assert "schurilu." + name not in sys.modules
    eig = schurilu.eigen.solve(A, (1., 2.))
    assert eig.info["backend"] == expected
    np.testing.assert_allclose(eig.eigenvalues, [(5. - np.sqrt(5.)) / 2.])
    check_numerics()
    assert "mpi4py" not in sys.modules and "torch" not in sys.modules
    if expected == "python" or find_spec("torch") is None:
        try:
            import_module("schurilu.parallel")
        except ImportError as exc:
            hint = "native SchurILU wheel" if expected == "python" else "schurilu[parallel]"
            assert hint in str(exc), exc
        else:
            raise AssertionError("parallel import succeeded without its dependencies")
        assert "torch" not in sys.modules
    M = schurilu.ilu0(A)
    assert M.backend == expected
    assert schurilu.factor_nnz(M) == A.nnz
    np.testing.assert_allclose(M.solve(b), [.6, -.2], rtol=1e-14)
    x, info = schurilu.fgmres(A, b, M=M, maxiter=2, tol=1e-13)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    partial = schurilu.ilu0(A, nB=1)
    direct = partial.with_schur_solver(schurilu.ilutp(partial.S))
    for solver in (schurilu.fgmres, schurilu.fgmrez, schurilu.pcg):
        x, info = solver(A, b, M=direct, maxiter=1, tol=1e-13, backend=expected)
        assert info == 0
        np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    repeated = csr_matrix((np.array([100, 100], np.int8), [0, 0], [0, 2]), shape=(1, 1))
    np.testing.assert_array_equal(schurilu.ilu0(repeated).solve([200]), [1.])
    np.testing.assert_array_equal(repeated.data, [100, 100])
    z = 2.75e38 + 2.75e38j
    wide = np.array([[z, 1.9543154e36], [0., z]], np.complex64)
    assert schurilu.ilutp(wide, droptol=.01, lfil=2).U[0, 1] == wide[0, 1]
    reference = schurilu.ilutp(A, backend="python")
    assert reference.backend == "python"
    np.testing.assert_allclose(reference.solve(b), M.solve(b), rtol=1e-14)
    shifted = schurilu.GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=1, theta=.5)
    np.testing.assert_allclose(A @ shifted.solve(b), b, atol=1e-13, rtol=0)
    V, H, rank, _ = schurilu.arnoldi(np.diag([.1, .5, .9]), 3, neig=1, v0=np.array([1., .2, .1]))
    assert rank == 1
    np.testing.assert_allclose(H, [[.9]], atol=1e-14)
    np.testing.assert_allclose(V.T @ V, [[1.]], atol=1e-14)
    strip = rlap2d(2, 1, epsilon=1, theta=np.float32(0.37), D=np.uint8(2), shift=0.5)
    np.testing.assert_array_equal(strip.toarray(), [[7.5, -2], [-2, 7.5]])
    print(sys.version.split()[0], np.__version__, scipy.__version__, expected, location)


if __name__ == "__main__":
    main()
