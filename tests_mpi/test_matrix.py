"""Sparse matrices with neighbour exchange, on any number of ranks."""

import gc
import weakref

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import distributed as dist
from schurilu.distributed import RowLayout
from schurilu.distributed._halo import private_comm
from schurilu.utils import fd3d


COMM = MPI.COMM_WORLD
RANK = COMM.rank
SIZE = COMM.size
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


class TensorCSR:
    """A matrix with the interface of a GPU matrix, on the CPU."""

    tensors = True

    def __init__(self, A, device="cpu"):
        torch = pytest.importorskip("torch")
        self._matrix = A = sp.csr_matrix(A)
        self.device = torch.device(device)
        self.shape, self.dtype = A.shape, A.dtype
        self._dense = torch.from_numpy(A.toarray())

    def __matmul__(self, x):
        torch = pytest.importorskip("torch")
        dtype = torch.promote_types(self._dense.dtype, x.dtype)
        return self._dense.to(dtype) @ x.to(dtype)


def layouts(n):
    """Even, all on one rank, holes, and random cuts."""
    yield RowLayout.from_global_size(n)
    yield RowLayout([n if r == SIZE - 1 else 0 for r in range(SIZE)])
    busy = [r for r in range(SIZE) if r % 2 == 0]
    yield RowLayout([(n + i) // len(busy) if r % 2 == 0 else 0
                     for r, i in zip(range(SIZE), np.repeat(range(SIZE), 2))])
    cuts = np.sort(np.random.default_rng(n).integers(0, n + 1, SIZE - 1))
    yield RowLayout(np.diff(np.concatenate([[0], cuts, [n]])))


def random_csr(m, n, density, dtype, seed):
    rng = np.random.default_rng(seed)
    A = np.where(rng.random((m, n)) < density, rng.standard_normal((m, n)), 0)
    if np.dtype(dtype).kind == "c":
        A = A + 1j * np.where(A != 0, rng.standard_normal((m, n)), 0)
    return sp.csr_matrix(A.astype(dtype))


def random_block(n, k, dtype, seed):
    X = np.random.default_rng(seed).standard_normal((n, k, 2))
    X = X[..., 0] + 1j * X[..., 1] if np.dtype(dtype).kind == "c" else X[..., 0]
    return X.astype(dtype)


def close(a, b, dtype):
    np.testing.assert_allclose(a, b, rtol=0, atol=2000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [0, 1, 2, 7, 40])
def test_products(n, dtype):
    for case, rows in enumerate(layouts(n)):
        for density in (0., .1, 1.):
            A = random_csr(n, n, density, dtype, 10 * n + case)
            D = dist.matrix(A[rows.rows], layout=rows)
            assert isinstance(D, dist.RowOperator) and D.device is None
            assert D.shape == (n, n) and D.dtype == dtype
            for k in (0, 1, 3, 9):
                X = random_block(n, k, dtype, k)
                close(D @ rows.local(X), (A @ X)[rows.rows], dtype)
                close(D.H @ rows.local(X), (A.conj().T @ X)[rows.rows], dtype)
                close(D.T @ rows.local(X), (A.T @ X)[rows.rows], dtype)
            x = random_block(n, 1, dtype, 5)[:, 0]
            close(D.matvec(rows.local(x)), (A @ x)[rows.rows], dtype)
            close(D.rmatvec(rows.local(x)), (A.conj().T @ x)[rows.rows], dtype)


def test_storage():
    n = 30
    A = random_csr(n, n, .2, float, 3)
    for rows in layouts(n):
        D = dist.matrix(A[rows.rows], layout=rows)
        own = np.arange(rows.start, rows.stop)
        assert (D.diag != A[rows.rows][:, own]).nnz == 0
        assert (D.offdiag != A[rows.rows][:, D.ghosts]).nnz == 0
        used = np.unique(A[rows.rows].indices)
        np.testing.assert_array_equal(D.ghosts, np.setdiff1d(used, own))
        assert D.diag.nnz + D.offdiag.nnz == A[rows.rows].nnz == D._local_rows.nnz
        assert D.diag.has_sorted_indices and D.offdiag.has_sorted_indices
        x = random_block(n, 2, float, 1)
        np.testing.assert_array_equal(D.exchange(rows.local(x)), x[D.ghosts])
        np.testing.assert_array_equal(D.exchange(rows.local(x[:, 0])), x[D.ghosts, 0])
        assert D.exchange(rows.local(x[:, :0])).shape == (len(D.ghosts), 0)


def test_mixed_precision_and_dtypes():
    n = 25
    rows = RowLayout.from_global_size(n)
    A = random_csr(n, n, .2, np.float32, 1)
    D = dist.matrix(A[rows.rows])
    x = random_block(n, 1, np.complex128, 2)[:, 0]
    y = D @ rows.local(x)
    assert y.dtype == np.complex128
    close(y, (A.astype(float) @ x)[rows.rows], float)
    # Widths and dtypes can change from call to call.
    for k in (1, 7, 2):
        for dtype in (np.float32, np.complex128, np.float64):
            X = random_block(n, k, dtype, k)
            close(D @ rows.local(X), (A @ X)[rows.rows], np.float32)
    B = dist.matrix(sp.csr_matrix(np.arange(n * n).reshape(n, n) % 5)[rows.rows])
    assert B.dtype == np.float64
    # Integer rows on one rank and floating-point rows on another are fine.
    C = sp.eye(n, format="csr")[rows.rows]
    C = dist.matrix(C.astype(int) if RANK == 0 else C)
    np.testing.assert_array_equal(C @ rows.local(x), rows.local(x))


def test_rectangular():
    rows, cols = RowLayout.from_global_size(5), RowLayout.from_global_size(17)
    A = random_csr(5, 17, .4, complex, 8)
    D = dist.matrix(A[rows.rows], layout=rows, column_layout=cols)
    x, y = random_block(17, 2, complex, 1), random_block(5, 2, complex, 2)
    close(D @ cols.local(x), (A @ x)[rows.rows], float)
    close(D.H @ rows.local(y), (A.conj().T @ y)[cols.rows], float)
    with pytest.raises(ValueError, match="identical"):
        dist.as_row_operator(D)


def test_input_is_copied_and_canonical():
    n = 12
    rows = RowLayout.from_global_size(n)
    A = random_csr(n, n, .5, float, 4)
    part = A[rows.rows].tocsr()
    twice = sp.coo_matrix((np.concatenate([part.data, part.data]),
                           (np.tile(part.tocoo().row, 2), np.tile(part.indices, 2))),
                          shape=part.shape)
    x = random_block(n, 1, float, 0)[:, 0]
    close(dist.matrix(twice) @ rows.local(x), 2 * (A @ x)[rows.rows], float)
    D = dist.matrix(part)
    before = D @ rows.local(x)
    part.data[:] = np.nan
    v = rows.local(x)
    np.testing.assert_array_equal(D @ v, before)
    np.testing.assert_array_equal(v, x[rows.rows])
    close(dist.matrix(A[rows.rows].toarray()) @ v, before, float)
    np.testing.assert_array_equal(D.product(np.asfortranarray(v[:, None]))[:, 0], before)


def test_pcg_and_statistics():
    A = fd3d(6, 5, 4)
    rows = RowLayout.from_global_size(A.shape[0])
    D = dist.matrix(A[rows.rows])
    R = dist.RowOperator.from_local_matrix(rows, A[rows.rows])
    B = rows.random(2, 3)
    for b in (B[:, 0], B):
        for method in ("auto", "pseudo"):
            counts = [], []
            for op, count in zip((D, R), counts):
                X, info = dist.pcg(op, b, tol=1e-10, method=method, callback=count.append)
                assert np.all(info == 0)
                assert rows.norm(b - R @ X) <= 2e-10 * rows.norm(b)
            assert len(counts[0]) == len(counts[1])
    T = dist.lanczos_tridiagonal(D, B[:, 0], m=20)
    S = dist.lanczos_tridiagonal(R, B[:, 0], m=20)
    np.testing.assert_allclose(T.quadrature(np.log, 10), S.quadrature(np.log, 10))
    s = [dist.pcg_snapshots(op, B[:, 0], base=2, maxiter=20, nsamples=4, seed=1).estimate()
         for op in (D, R)]
    np.testing.assert_allclose(*s, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_pcg_scales_extreme_matrices(scale):
    A = fd3d(5, 5) * scale
    rows = RowLayout.from_global_size(25)
    D = dist.matrix(A[rows.rows])
    assert type(D._with_rows(D._local_rows)) is dist.DistributedMatrix
    b = rows.random(1) * scale
    x, info = dist.pcg(D, b, tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(D @ x / scale, b / scale, atol=1e-9)


@pytest.mark.parametrize("dtype", DTYPES)
def test_threads(dtype):
    pytest.importorskip("torch")
    try:
        import schurilu.parallel as sip
    except ImportError as exc:    # a pure Python build
        pytest.skip(str(exc))
    for n in (0, 3, 60):
        A = random_csr(n, n, .2, dtype, n)
        for rows in layouts(n):
            D = dist.matrix(sip.SpMV(A[rows.rows]), layout=rows)
            assert isinstance(D.local, sip.SpMV) and D.device is None
            assert sp.issparse(D.diag)
            for k in (1, 4):
                X = random_block(n, k, dtype, k)
                Y = D @ rows.local(X)
                assert isinstance(Y, np.ndarray)
                close(Y, (A @ X)[rows.rows], dtype)
                close(D.H @ rows.local(X), (A.conj().T @ X)[rows.rows], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gpu_aware", [False, True])
def test_tensors(dtype, gpu_aware):
    torch = pytest.importorskip("torch")
    for n in (0, 1, 30):
        A = random_csr(n, n, .2, dtype, n)
        for rows in layouts(n):
            D = dist.matrix(TensorCSR(A[rows.rows]), layout=rows, gpu_aware=gpu_aware)
            assert D.device == torch.device("cpu") and isinstance(D.local, TensorCSR)
            for k in (0, 1, 4):
                X = random_block(n, k, dtype, k)
                local = torch.from_numpy(rows.local(X))
                for op, full in ((D, A), (D.H, A.conj().T), (D.T, A.T)):
                    Y = op @ local
                    assert isinstance(Y, torch.Tensor)
                    close(Y.numpy(), (full @ X)[rows.rows], dtype)
                np.testing.assert_array_equal(D.exchange(local).numpy(), X[D.ghosts])
            y = D @ torch.from_numpy(rows.local(X))[:, 1]
            close(y.numpy(), (A @ X[:, 1])[rows.rows], dtype)
    with pytest.raises(TypeError, match="torch tensor"):
        D @ rows.local(X)


def test_tensor_callbacks():
    torch = pytest.importorskip("torch")
    rows = RowLayout.from_global_size(9)
    d = torch.from_numpy(rows.local(np.arange(9.)))
    A = dist.RowOperator(rows, lambda x: d * x, device="cpu", dtype=np.float32)
    x = torch.ones(rows.nloc, dtype=torch.float64)
    np.testing.assert_array_equal((A @ x).numpy(), d.numpy())
    np.testing.assert_array_equal((A @ x[:, None].repeat(1, 2)).numpy()[:, 1], d.numpy())
    for bad, error in ((lambda x: d.numpy(), TypeError), (lambda x: d[:0].reshape(0, 1), ValueError),
                       (lambda x: d * np.nan, ValueError), (lambda x: d * 1j, TypeError)):
        with pytest.raises(error):
            dist.RowOperator(rows, bad, device="cpu") @ x
    with pytest.raises(ValueError, match="detached"):
        A @ x.clone().requires_grad_()


def test_solvers_refuse_operators_on_tensors():
    torch = pytest.importorskip("torch")
    rows = RowLayout.from_global_size(9)
    A = dist.RowOperator(rows, lambda x: 2 * x, device="cpu")
    for b in (np.ones(rows.nloc), torch.ones(rows.nloc, dtype=torch.float64)):
        for solve in (dist.pcg, dist.lanczos_tridiagonal,
                      lambda A, b: dist.pcg_snapshots(A, b, base=2, maxiter=4)):
            with pytest.raises(NotImplementedError, match="NumPy arrays, got one on cpu"):
                solve(A, b)


def failing(rank, value, good):
    return value if RANK == min(rank, SIZE - 1) else good


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_one_rank_with_bad_input(rank):
    n = 8
    rows = RowLayout.from_global_size(n)
    A = fd3d(n)[rows.rows]
    nan = A.copy()
    nan.data = np.full(A.nnz, np.nan) if A.nnz else nan.data
    bad = [(A[:, :5], ValueError), (3., ValueError), (object(), ValueError), (None, ValueError),
           (A.toarray()[:, 0], ValueError), (A.toarray().astype(object), TypeError)]
    if COMM.allreduce(failing(rank, int(A.nnz > 0), 1), MPI.MIN):
        bad.append((nan, ValueError))
    for value, error in bad:
        with pytest.raises((error, TypeError, ValueError)):
            dist.matrix(failing(rank, value, A))
    if SIZE > 1:
        with pytest.raises(ValueError, match="same on all ranks"):
            dist.matrix(A, gpu_aware=failing(rank, True, False))
        with pytest.raises(ValueError, match="dtype must be the same"):
            dist.matrix(failing(rank, A.astype(complex), A))
    D = dist.matrix(A)
    x = np.ones(rows.nloc)
    for value in (np.ones(rows.nloc + 1), np.ones((rows.nloc, 1, 1)), "x",
                  np.full(rows.nloc + 1, np.nan)):
        for call in (D.__matmul__, D.exchange, D.rmatvec):
            with pytest.raises((ValueError, TypeError)):
                call(failing(rank, value, x))
    if SIZE > 1:
        with pytest.raises(ValueError):
            D @ failing(rank, x.astype(np.complex128), x)
    np.testing.assert_allclose(D @ x, (fd3d(n) @ np.ones(n))[rows.rows])


@pytest.mark.parametrize("rank", [0, 1])
def test_failed_local_product_completes_the_exchange(rank):
    n = 12
    rows = RowLayout.from_global_size(n)

    class Broken:
        def __init__(self, inner):
            self.inner, self.fail = inner, False

        def __matmul__(self, x):
            if self.fail:
                raise MemoryError("no room")
            return self.inner @ x

    D = dist.matrix(fd3d(n)[rows.rows])
    D.local = broken = Broken(D.local)
    x = rows.random(1)
    good = D @ x
    broken.fail = failing(rank, True, False)
    with pytest.raises(MemoryError, match="no room"):
        D @ x
    try:
        D.product(x)
        failed = False
    except MemoryError:
        failed = True
    assert failed == broken.fail
    broken.fail = False
    np.testing.assert_array_equal(D @ x, good)


def kinds(A):
    """The rows A and the function that makes their vectors, for CSR and tensor matrices."""
    yield A, np.asarray
    try:
        import torch
    except ImportError:
        return
    yield TensorCSR(A), lambda x: torch.from_numpy(np.array(x))


def host(y):
    return y if isinstance(y, np.ndarray) else y.numpy()


def raises_no_room(call):
    try:
        call()
    except MemoryError as exc:
        assert "no room" in str(exc)
        return True
    return False


def no_room(*args, **kwargs):
    raise MemoryError("no room")


@pytest.mark.parametrize("rank", [0, 1])
def test_failed_packing_completes_the_exchange(monkeypatch, rank):
    n = 12
    rows = RowLayout.from_global_size(n)
    fails = failing(rank, True, False)
    for A, vector in kinds(fd3d(n)[rows.rows]):
        D = dist.matrix(A, layout=rows)
        x = vector(rows.random(1))
        calls = D.matvec, D.rmatvec, D.exchange
        good = [host(f(x)) for f in calls]
        with monkeypatch.context() as patch:
            if fails:
                patch.setattr(D._halo, "pack", no_room)
            assert raises_no_room(lambda: D.product(x)) == fails
            assert raises_no_room(lambda: D @ x)
            assert raises_no_room(lambda: D.exchange(x))
        view = D._halo.view
        with monkeypatch.context() as patch:
            if fails:    # the copy that exchange returns
                patch.setattr(D._halo, "view", lambda x, ghost: (no_room if ghost else view)(x, ghost))
            assert raises_no_room(lambda: D.exchange(x))
        for f, y in zip(calls, good):
            np.testing.assert_array_equal(host(f(x)), y)


def test_exchange_without_rows_to_send():
    """A rank without a vector still completes the messages of the others."""
    n = 3 * SIZE
    rows = RowLayout.from_global_size(n)
    for A, vector in kinds(fd3d(n)[rows.rows]):
        halo = dist.matrix(A, layout=rows)._halo
        halo.reserve(8)
        pending, failure = halo.send(None if RANK == 0 else vector(rows.random(1)), 8)
        MPI.Request.Waitall(pending)
        assert failure is None


def test_failed_scaled_copy_is_raised_everywhere():
    n = 12
    rows = RowLayout.from_global_size(n)

    class Kind:
        fail = False

        def __init__(self, A):
            if Kind.fail:
                no_room()
            self._matrix, self.shape, self.dtype = sp.csr_matrix(A), A.shape, A.dtype

        def __matmul__(self, x):
            return self._matrix @ x

    D = dist.matrix(Kind(fd3d(n)[rows.rows] * 1e306), layout=rows)
    Kind.fail = failing(1, True, False)
    with pytest.raises(MemoryError, match="failed on rank .*no room"):
        dist.pcg(D, rows.random(1))


def test_failing_attribute_on_one_rank():
    rows = RowLayout.from_global_size(6)

    class Lost(sp.csr_matrix):
        @property
        def device(self):
            raise RuntimeError("lost device")

    A = fd3d(6)[rows.rows]
    with pytest.raises(RuntimeError, match="failed on rank .*lost device"):
        dist.matrix(failing(1, Lost(A), A))


def test_gpu_aware_changes_nothing_on_the_cpu():
    rows = RowLayout.from_global_size(12)
    x = rows.random(1, 3)
    for A, vector in kinds(fd3d(12)[rows.rows]):
        D, E = (dist.matrix(A, layout=rows, gpu_aware=aware) for aware in (False, True))
        for f, g in ((D.matmat, E.matmat), (D.rmatmat, E.rmatmat), (D.exchange, E.exchange)):
            np.testing.assert_array_equal(host(f(vector(x))), host(g(vector(x))))


def test_released_with_the_last_reference():
    rows = RowLayout.from_global_size(12)
    for A, vector in kinds(fd3d(12)[rows.rows]):
        D = dist.matrix(A, layout=rows)
        D @ vector(rows.random(1)), D.H @ vector(rows.random(1))
        gone = weakref.ref(D)
        gc.disable()
        try:
            del D
            assert gone() is None
        finally:
            gc.enable()


@pytest.mark.parametrize("dtype", DTYPES)
def test_memory_order_of_blocks(dtype):
    rows = RowLayout.from_global_size(40)
    D = dist.matrix(random_csr(40, 40, .2, dtype, 1)[rows.rows], layout=rows)
    X = rows.local(random_block(40, 5, dtype, 2))
    for Y in (np.asfortranarray(X), np.repeat(X, 2, axis=0)[::2], X[::-1].copy()[::-1]):
        np.testing.assert_array_equal(D.exchange(Y), D.exchange(X))
        close(D @ Y, D @ X, dtype)
        close(D.product(Y), D @ X, dtype)


def test_transpose_of_callbacks():
    rows = RowLayout.from_global_size(6)
    d = 1j * np.arange(rows.start, rows.stop)
    x = np.ones(rows.nloc)
    A = dist.RowOperator(rows, lambda x: list(d * x), rmatvec=lambda x: list(d.conj() * x),
                         dtype=complex)
    np.testing.assert_array_equal(A.T @ x, d)
    torch = pytest.importorskip("torch")
    t = torch.from_numpy(d)

    def adjoint(x):
        assert not x.is_conj()
        return t.conj() * x

    A = dist.RowOperator(rows, lambda x: t * x, rmatvec=adjoint, dtype=complex, device="cpu")
    np.testing.assert_array_equal((A.T @ torch.from_numpy(x * 1j)).numpy(), d * 1j)


@pytest.mark.parametrize("rank", [0, 1])
def test_failed_conjugate_is_raised_everywhere(monkeypatch, rank):
    rows = RowLayout.from_global_size(12)
    A = random_csr(12, 12, .5, complex, 1)
    for part, vector in kinds(A[rows.rows]):
        D = dist.matrix(part, layout=rows)
        x = vector(rows.local(random_block(12, 1, complex, 2))[:, 0])
        for op in (D.T, D.H.T):
            good = host(op @ x)
            with monkeypatch.context() as patch:
                if failing(rank, True, False):
                    owner = np if isinstance(x, np.ndarray) else type(x)
                    patch.setattr(owner, "conj", no_room)
                assert raises_no_room(lambda: op @ x)
            np.testing.assert_array_equal(host(op @ x), good)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exchange_keeps_the_dtype(dtype):
    n = 3 * SIZE
    rows = RowLayout.from_global_size(n)
    integers = np.arange(n) + 2**53 + 1
    for A, vector in kinds(fd3d(n).astype(dtype)[rows.rows]):
        D = dist.matrix(A, layout=rows)
        swapped = () if D.device else ((np.arange(n) / 3).astype(">f8"), integers.astype(">i8"))
        for x in (integers, integers[:, None] % 251, integers % 2 == 0,
                  (np.arange(n) + 2**24 + 1).astype(np.int32), np.arange(n, dtype=np.float32) / 3,
                  np.arange(n) / 3, np.arange(n) * 1j / 3, *swapped):
            ghosts = host(D.exchange(vector(x[rows.rows])))
            assert ghosts.dtype == x.dtype
            np.testing.assert_array_equal(ghosts, x[D.ghosts])


def test_default_device_of_torch():
    torch = pytest.importorskip("torch")
    rows = RowLayout.from_global_size(12)
    x = rows.random(1)
    torch.set_default_device("meta")
    try:
        D = dist.matrix(TensorCSR(fd3d(12)[rows.rows]), layout=rows)
        results = [f(torch.from_numpy(x)).numpy() for f in (D.matvec, D.rmatvec, D.exchange)]
    finally:
        torch.set_default_device(None)
    E = dist.matrix(fd3d(12)[rows.rows], layout=rows)
    for y, f in zip(results, (E.matvec, E.rmatvec, E.exchange)):
        close(y, f(x), float)


def test_communicator_of_the_column_layout():
    half = COMM.Split(RANK % 2, RANK)
    everyone = RowLayout.from_global_size(7)
    try:
        if RANK % 2 == 0:    # the others build nothing
            cols = RowLayout.from_global_size(7, half)
            rows = RowLayout.from_global_size(5, half)
            A = random_csr(5, 7, .6, float, 1)
            D = dist.matrix(A[rows.rows], column_layout=cols)
            assert D.layout.comm == half
            x = random_block(7, 2, float, 3)
            close(D @ cols.local(x), (A @ x)[rows.rows], float)
            for comm, columns in ((MPI.COMM_SELF, cols), (half, everyone)):
                with pytest.raises(ValueError, match="comm"):
                    dist.matrix(A[rows.rows], comm, column_layout=columns)
    finally:
        half.Free()


@pytest.mark.parametrize("rank", [0, 1])
def test_layout_on_another_communicator(rank):
    rows = RowLayout.from_global_size(6)
    alone = RowLayout.from_global_size(6, MPI.COMM_SELF)
    layout = failing(rank, alone, rows)
    for name in ("layout", "column_layout"):
        if SIZE > 1:
            with pytest.raises(ValueError, match=f"{name} must use the communicator"):
                dist.matrix(fd3d(6)[rows.rows], COMM, **{name: layout})


def test_product_of_a_subclass():
    class Shifted(dist.DistributedMatrix):
        def product(self, x):
            return super().product(x) + 5 * x

        def _adjoint_product(self, x):
            return super()._adjoint_product(x) + 5 * x

    A = fd3d(5, 5)
    rows = RowLayout.from_global_size(25)
    D = Shifted(A[rows.rows], rows)
    X = rows.random(1, 2)
    full = (A + 5 * sp.eye(25)).tocsr()
    for op in (D, D.H, D.T):
        close(op @ X, (full @ rows.allgather(X))[rows.rows], float)
        close(op @ X[:, 0], (full @ rows.allgather(X[:, 0]))[rows.rows], float)
    x, info = dist.pcg(D, X[:, 0], tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(D.product(x), X[:, 0], atol=1e-9)


def test_wrapped_rows_are_copied():
    class Wrapped:
        def __init__(self, A):
            self._matrix, self.shape, self.dtype = A, A.shape, A.dtype

        def __matmul__(self, x):
            return self._matrix @ x

    rows = RowLayout.from_global_size(9)
    part = fd3d(9)[rows.rows].tocsr()
    D = dist.matrix(Wrapped(part), layout=rows)
    before = D._local_rows.copy()
    part.data *= -1e-250
    assert (D._local_rows != before).nnz == 0
    x, info = dist.pcg(D, rows.random(1), tol=1e-10)
    assert info == 0


@pytest.mark.parametrize("scale", [1., 1e-200, 1e303])
def test_pcg_keeps_the_products_of_a_subclass(scale):
    class Shifted(dist.DistributedMatrix):
        def matvec(self, x):
            return super().matvec(x) + 5 * scale * x

        def matmat(self, x):
            return super().matmat(x) + 5 * scale * x

    A = fd3d(8, 8)
    rows = RowLayout.from_global_size(64)
    D = Shifted.from_local_matrix(rows, A[rows.rows] * scale)
    b = rows.random(1) * scale
    x, info = dist.pcg(D, b, tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(D.matvec(x) / scale, b / scale, atol=1e-9)


def test_neighbours_get_zeros_after_failed_packing(monkeypatch):
    rows = RowLayout.from_global_size(3 * SIZE)
    for A, vector in kinds(fd3d(3 * SIZE)[rows.rows]):
        D = dist.matrix(A, layout=rows)
        x = vector(rows.random(1))
        D @ x
        D._halo._send[:] = 255    # NaN
        with monkeypatch.context() as patch:
            if RANK == SIZE - 1:
                patch.setattr(D._halo, "pack", no_room)
            assert raises_no_room(lambda: D @ x)


def test_kernels_finish_after_failed_packing(monkeypatch):
    rows = RowLayout.from_global_size(3 * SIZE)
    D = dist.matrix(fd3d(3 * SIZE)[rows.rows], layout=rows)
    calls = []
    monkeypatch.setattr(D._halo, "finish_kernels", lambda: calls.append(1))
    monkeypatch.setattr(D._halo, "view", no_room)
    assert raises_no_room(lambda: D._halo.pack(rows.random(1))) == (SIZE > 1)
    assert calls == [1]


def test_messages_do_not_meet_those_of_the_caller():
    n = 4 * SIZE
    rows = RowLayout.from_global_size(n)
    D = dist.matrix(fd3d(n)[rows.rows])
    buf = np.zeros(3)
    posted = COMM.Irecv(buf, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG)
    x = rows.random(1)
    y = D @ x
    COMM.Send(np.full(3, RANK + 1.), dest=(RANK + 1) % SIZE, tag=0)
    posted.Wait()
    assert np.all(buf == (RANK - 1) % SIZE + 1)
    np.testing.assert_array_equal(D @ x, y)


def test_private_communicators():
    assert private_comm(COMM) is private_comm(COMM)
    for _ in range(300):    # more than some MPI libraries allow without freeing
        half = COMM.Split(RANK % 2, -RANK)
        rows = RowLayout.from_global_size(6, comm=half)
        first = private_comm(half)
        D = dist.matrix(fd3d(6)[rows.rows], half)
        assert D._halo.comm == first
        np.testing.assert_allclose(D @ np.ones(rows.nloc), (fd3d(6) @ np.ones(6))[rows.rows])
        half.Free()
    rows = RowLayout.from_global_size(6)
    with pytest.raises(ValueError, match="comm"):
        dist.matrix(fd3d(6)[rows.rows], MPI.COMM_SELF, layout=rows)


def test_device():
    torch = pytest.importorskip("torch")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if COMM.allreduce(count, MPI.MIN):
        name = dist.device()
        assert name.startswith("cuda:") and int(name[5:]) < count
    else:
        with pytest.raises(RuntimeError, match="CUDA"):
            dist.device()


@pytest.mark.parametrize("cards", [1, 2, 3])
def test_device_takes_turns(monkeypatch, cards):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cards)
    machine = COMM.Split_type(MPI.COMM_TYPE_SHARED)
    names = machine.allgather(dist.device(COMM))
    machine.Free()
    assert names == [f"cuda:{r % cards}" for r in range(len(names))]
