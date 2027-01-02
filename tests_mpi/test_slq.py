import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import estimators as est, kernels
from schurilu.distributed import RowLayout, RowOperator, pcg

comm = MPI.COMM_WORLD


@pytest.mark.parametrize("n", [2, 9])
def test_row_and_probe_sampling(n):
    r = RowLayout.from_global_size(n)
    X = np.random.default_rng(36).normal(size=(n, 2))
    A = kernels.matrix(X, noise=.25)
    K = kernels.matrix(X[r.rows], layout=r, noise=.25)
    options = dict(probes=5, seed=12, probe_start=15)
    for fn in [est.trace, est.logdet]:
        args = dict(batch_size=2) if fn is est.trace else dict(m=5)
        out = fn(K, **options, **args)
        ref = fn(A, **options, **args)
        split = fn(A, **options, **args, probe_comm=comm)
        for other in [out, split]:
            np.testing.assert_allclose(other.samples, ref.samples, atol=2.e-11)
            np.testing.assert_array_equal(other.probe_ids, ref.probe_ids)
            assert other.stderr == pytest.approx(ref.stderr, abs=1.e-10)
    P = kernels.nystrom(K, rank=2)
    for width in (1, 3, 8):
        out = est.logdet(K, P=P, probes=5, seed=3, batch_size=width)
        ref = est.logdet(A, P=kernels.nystrom(A, rank=2), probes=5, seed=3)
        np.testing.assert_allclose(out.samples, ref.samples, atol=2.e-11)
    got = est.logdet(K, P=P, probes="basis")
    np.testing.assert_allclose(got.value, np.linalg.slogdet(A @ np.eye(n))[1], atol=2e-11)


def test_trace_checks_hermitian_forms_globally():
    rows = RowLayout.from_global_size(2)
    H = np.array([[1., 1j], [-1j, 2.]])
    probes = np.ones((rows.nloc, 1), dtype=complex)
    A = RowOperator.from_local_matrix(rows, rows.local(H))
    # Each of the two local contributions has a nonzero imaginary part.
    assert est.trace(A, probes=probes).value == pytest.approx(3.)
    H[0, 0] += 1j
    bad = RowOperator.from_local_matrix(rows, rows.local(H))
    with pytest.raises(ValueError, match="Hermitian"):
        est.trace(bad, probes=probes)


def test_one_worker_fails():
    def fail(x):
        if comm.rank == 0:
            raise ValueError("failed probe")
        return np.log(x)
    with pytest.raises(ValueError, match="failed probe"):
        est.slq(np.eye(4), fail, probes=1, probe_comm=comm)
    r = RowLayout.from_global_size(7)
    A = kernels.matrix(r.random(22, 2), layout=r, noise=.2)
    with pytest.raises(ValueError, match="replicated"):
        est.trace(A, probe_comm=comm)
    if comm.size > 1:
        with pytest.raises(ValueError, match="same"):
            est.logdet(A, m=1+comm.rank)
        with pytest.raises(ValueError, match="same"):
            est.trace(np.eye(4), probes=1+comm.rank, probe_comm=comm)
    with pytest.raises(ValueError, match="probes"):
        est.trace(A, probes=np.zeros((r.nloc + (r.rank == 0), 2)))
    with pytest.raises(ValueError, match="failed probe"):
        est.slq(A, fail, probes=1)
    P = kernels.nystrom(A, rank=2)

    class Failing:
        factor, logdet, layout = P.factor, P.logdet, r

        def solve(self, x):
            y = P.solve(x)
            return fail(y*0. + 1.) if comm.rank == 0 else y
    with pytest.raises(ValueError, match="failed probe"):
        est.logdet(A, P=Failing(), probes=3)


def test_every_process_gets_probes():
    comm = MPI.COMM_WORLD
    products = []

    class Operator:
        shape, dtype, accepts_blocks = (20, 20), np.dtype(float), True

        def matvec(self, x):
            products.append(x.shape)
            return 2.*x

    est.logdet(Operator(), probes=4*comm.size, probe_comm=comm)
    assert products


def test_nonsymmetric_rows():
    rows = RowLayout.from_global_size(30)
    A = 2.*np.eye(30) - np.eye(30, k=-1)
    with pytest.raises(ValueError, match="A must be symmetric"):
        est.logdet(RowOperator.from_local_matrix(rows, rows.local(A)))


def test_replaced_products_and_local_preconditioner():
    r = RowLayout.from_global_size(8)
    d = np.arange(1., 9.)

    class Doubled(RowOperator):
        def matvec(self, x):
            return 2. * super().matvec(x)

    A = Doubled(r, lambda x: d[r.rows] * x, matmat=lambda X: d[r.rows, None] * X)
    assert est.trace(A, probes="basis").value == pytest.approx(72.)
    assert est.logdet(A, probes="basis").value == pytest.approx(np.log(2. * d).sum())

    class Local:
        """An inverse for the rows of this process."""
        shape = (r.nloc, r.nloc)

        def solve(self, x):
            return x / d[r.rows]

        def factor(self, x, inverse_transpose=False):
            return x

    D = RowOperator(r, lambda x: d[r.rows] * x)
    g = est.logdet_gradient(D, derivatives={"a": D}, P=Local(), probes=4)
    assert g.value == pytest.approx([8.])
    with pytest.raises(TypeError, match="P must act on all rows"):
        est.slq(D, np.log, P=Local())


def test_row_operator_returns_its_work_array():
    r = RowLayout.from_global_size(8)
    d, work = np.arange(1., 9.)[r.rows], np.empty(r.nloc)

    class Reused(RowOperator):
        def matvec(self, x):
            work[:] = super().matvec(x)
            return work

    A = Reused(r, lambda x: d * x)
    assert est.trace(A, probes="basis").value == pytest.approx(36.)
    assert est.logdet(A, probes="basis").value == pytest.approx(np.log(np.arange(1., 9.)).sum())
    g = est.logdet_gradient(A, derivatives={"a": A}, probes="basis")
    assert g.value == pytest.approx([8.])


def test_replaced_matmul_of_a_row_operator():
    class Doubled(RowOperator):
        def __matmul__(self, x):
            return 2. * super().__matmul__(x)

    A = Doubled(RowLayout.from_global_size(8), lambda x: x)
    assert est.trace(A, probes="basis").value == pytest.approx(16.)
    assert est.logdet(A, probes="basis").value == pytest.approx(8. * np.log(2.))


def test_nystrom_of_each_process_as_preconditioner():
    """Its layout is None, as the points of the other processes play no part in it."""
    X = np.random.default_rng(3).random((40, 2))
    r = RowLayout.from_global_size(40)
    options = dict(length_scale=.3, noise=.1)
    K = kernels.matrix(X[r.rows], layout=r, **options)
    P = kernels.nystrom(kernels.matrix(X[r.rows], **options), rank=5)
    full = kernels.matrix(X, **options) @ np.eye(40)
    x, info = pcg(K, np.ones(r.nloc), M=P, tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(full @ r.allgather(x), 1., rtol=1e-8)
    g = est.logdet_gradient(K, P=P, parameters="noise", probes="basis", tol=1e-11)
    assert g.value == pytest.approx([np.trace(np.linalg.inv(full))], rel=1e-7)
