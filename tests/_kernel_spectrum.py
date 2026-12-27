"""One physical covariance exercised through serial and MPI spectral APIs."""
import numpy as np

import schurilu as si


def family(rows=None, engine="scipy"):
    # The ratio of grid spacing to length scale is one. Build an independent
    # small dense oracle only in the test, never via the production operator.
    i = np.arange(23, dtype=float)
    scaled = np.sqrt(3.)*np.abs(i[:, None]-i[None, :])
    reference = (1.+scaled)*np.exp(-scaled) + .2*np.eye(len(i))
    X = ((i+.5)/len(i))[:, None]
    K = si.kernels.matrix(X if rows is None else X[rows.rows], layout=rows, engine=engine,
                          length_scale=1./len(i), noise=.2, kind="matern32", block_size=9)
    return K, np.linalg.eigvalsh(reference)


def check_hermitian(rows=None, engine="scipy"):
    E = si.eigen if rows is None else si.eigen.mpi
    K, w = family(rows, engine)
    S = si.kernels.hss(K, leaf_size=5, compression_tol=1.e-10)
    M = K.with_params(noise=.5)
    P = S.factorize()
    # The same factor is an approximate inverse for LOBPCG and an exact
    # shift-zero solve for the represented HSS matrix.
    low = E.extreme(K, 2, M=M, preconditioner=P, which="SA", tol=1.e-7, maxiter=150)
    assert low.converged
    d, V = low
    np.testing.assert_allclose(d, w[:2]/(w[:2]+.3), atol=1.e-8, rtol=0.)
    MV = M @ V
    gram = V.T @ MV if rows is None else rows.dot(V, MV)
    norm = np.linalg.norm if rows is None else rows.norm
    np.testing.assert_allclose(gram, np.eye(2), atol=2.e-10)
    assert norm(K @ V - MV*d) < 1.5e-7

    def shifted(z, b):
        assert z == 0.
        return P.solve(b)

    near = E.near(S, 2, 0., solve_shift=shifted, tol=1.e-7, m=16)
    assert near.info["converged"]
    d, V = near
    np.testing.assert_allclose(d, w[:2], atol=1.e-8, rtol=0.)
    assert norm(K @ V - V*d) < 2.e-7


def check_general(rows=None):
    E = si.eigen if rows is None else si.eigen.mpi
    K, _ = family(rows)
    # A coordinate derivative is real skew symmetric. Both complex
    # eigenvectors in the leading conjugate pair must be returned.
    D = K.derivative("x", axis=0)
    pair = E.eigs(D, 1, m=17, left=True, tol=1.e-7)
    d, V = pair
    U = pair.left_eigenvectors if rows is None else pair.local_left_eigenvectors
    norm = np.linalg.norm if rows is None else rows.norm
    assert pair.converged and len(d) == 2
    i = np.arange(K.shape[0])
    delta = i[:, None]-i[None, :]
    oracle = -3.*len(i)*delta*np.exp(-np.sqrt(3.)*np.abs(delta))
    radius = np.linalg.norm(oracle, ord=2)
    np.testing.assert_allclose(d.real, 0., atol=1.e-8)
    np.testing.assert_allclose(np.sort(d.imag), [-radius, radius], atol=1.e-7, rtol=0.)
    assert norm(D @ V - V*d) < 1.5e-7
    assert norm(D.T @ U - U*d.conj()) < 1.5e-7


def check_intervals(method, rows=None):
    E = si.eigen if rows is None else si.eigen.mpi
    K, w = family(rows)
    interval = ((w[-7]+w[-6])/2, (w[-3]+w[-2])/2)
    options = dict(nslices=2, bounds=(0., w[-1]+.1), dos="kpm", dos_deg=6, dos_nvec=2,
                   nev=5, filter_deg=14, mlan=16, refinement="ritz", tol=1.e-7)
    if rows is not None:
        options["ngroups"] = min(2, rows.size)
    A = K if method == "PLanR" else si.kernels.h2(K, leaf_size=5, compression_tol=1.e-10)
    result = E.solve(A, interval, method=method, **options)
    d, V = result
    if rows is not None:
        assert result.info["ngroups"] == options["ngroups"]
        assert V.shape == (rows.nloc, 4)
    np.testing.assert_allclose(d, w[-6:-2], atol=1.e-7, rtol=0.)
    gram = V.T @ V if rows is None else rows.dot(V, V)
    norm = np.linalg.norm if rows is None else rows.norm
    np.testing.assert_allclose(gram, np.eye(4), atol=2.e-9)
    assert norm(K @ V - V*d) < 3.e-7
