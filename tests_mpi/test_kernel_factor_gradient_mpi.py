import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("n", [2, 11])
@pytest.mark.parametrize("kind", ["afn", "fsai"])
def test_sparse_logdet_gradient(n, kind):
    r = dist.RowLayout.from_global_size(n)
    X = np.random.default_rng(556).random((n, 2))
    A = kernels.matrix(X, noise=.17, length_scale=.43)
    K = kernels.matrix(X[r.rows], layout=r, noise=.17, length_scale=.43)
    fn = getattr(kernels, kind)
    args = dict(neighbors=2, batch_size=3)
    if kind == "afn":
        args["landmarks"] = [n-1, 0]
    P = fn(A, **args)
    Q = fn(K, **args)
    for key in ["noise", "length_scale", "amplitude"]:
        a = P.derivative(key)
        b = Q.derivative(key)
        for v in [X, X[:, 0]]:
            np.testing.assert_allclose(b @ v[r.rows], (a @ v)[r.rows], atol=1.e-11)
        np.testing.assert_allclose(a.logdet_derivative(), b.logdet_derivative(), atol=2.e-11)
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            Q.derivative("amplitude" if r.rank else "noise")


@pytest.mark.parametrize("landmarks", [None, [6, 0, 3]])
def test_duplicate_points_on_uneven_owners(landmarks):
    from mpi4py import MPI

    X = np.array([[0., 0.], [1., 0.], [0., 1.], [2., 0.], [1., 1.],
                  [.5, -.25], [0., 0.]], dtype=np.float32)
    counts = [0] * MPI.COMM_WORLD.size
    counts[0] = len(X) - 1
    counts[-1] += 1
    rows = dist.RowLayout(counts)
    opts = dict(kind="matern32", length_scale=[.7, .5], amplitude=1.25, noise=1.e-8)
    K = kernels.matrix(X[rows.rows], layout=rows, **opts)
    A = kernels.matrix(X, **opts)
    P = (kernels.fsai(K, batch_size=2) if landmarks is None
         else kernels.AFN(K, landmarks=landmarks, batch_size=2))

    # Full predecessor support recovers the promoted signal plus noise.
    I = np.eye(len(X))
    H = A.block(slice(None), slice(None), include_noise=False).astype(float) + A.noise * I
    B = np.column_stack((I[0] - I[-1], X[:, 0] + 1.j * X[:, 1]))
    b = B[rows.rows]
    np.testing.assert_allclose(P @ b, (H @ B)[rows.rows], atol=1.e-11)
    np.testing.assert_allclose(A.noise * P.solve(b[:, 0]), b[:, 0], atol=1.e-7)
    D = P.derivative("length_scale", axis=1)
    dH = A.derivative("length_scale", axis=1) @ I
    np.testing.assert_allclose(D @ b, (dH @ B)[rows.rows], atol=1.e-11)
    np.testing.assert_allclose(D.logdet_derivative(), np.trace(np.linalg.solve(H, dH)),
                               atol=1.e-10)
