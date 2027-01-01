"""FGMRES and PCG on tensors. CPU tensors under the rules of a card stand in for a GPU."""
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import schurilu as si
import schurilu.parallel as sip
from card import Card, check
from schurilu.utils import fd3d

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def as_on_a_card(monkeypatch):
    """Every solve on tensors keeps to one device and reads numbers through `.cpu()` only."""
    for name in ("fgmres", "fgmrez", "pcg", "solve"):
        def solve(*args, plain=getattr(si, name), **options):
            if not isinstance(args[1], torch.Tensor):
                return plain(*args, **options)
            with Card():
                return plain(*args, **options)
        monkeypatch.setattr(si, name, solve)


def test_rules_of_a_card():
    check()


class Matrix:
    """A matrix that says that it takes tensors."""

    tensors = True

    def __init__(self, A, device="cpu", matrix=True):
        A = sp.csr_matrix(A)
        self.device = torch.device(device)
        self.shape, self.dtype = A.shape, A.dtype
        self.widths = []
        self.product = torch.sparse_csr_tensor(
            torch.from_numpy(A.indptr), torch.from_numpy(A.indices), torch.from_numpy(A.data),
            size=A.shape, device=device, check_invariants=False)
        self._matrix = A if matrix else None

    def __matmul__(self, x):
        self.widths.append(1 if x.ndim == 1 else x.shape[1])
        return self.product.to(x.dtype) @ x


def system(dtype, hermitian=False):
    A = fd3d(7, 6, 5)
    n = A.shape[0]
    if not hermitian:
        A = A + sp.diags([np.full(n - 1, .8)], [1])
    if np.dtype(dtype).kind == "c":
        A = A + sp.diags([np.full(n - 1, .4j), np.full(n - 1, -.4j)], [1, -1])
    rng = np.random.default_rng(2)
    B = rng.standard_normal((n, 3))
    if np.dtype(dtype).kind == "c":
        B = B + 1j * rng.standard_normal((n, 3))
    return sp.csr_matrix(A).astype(dtype), B.astype(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("solver", ["fgmres", "fgmrez", "pcg"])
def test_same_steps_as_serial(solver, dtype, device):
    A, B = system(dtype, solver == "pcg")
    solve = getattr(si, solver)
    tol = 1e-4 if np.finfo(dtype).eps > 1e-8 else 1e-10
    G = Matrix(A, device)
    for start in (None, np.ones_like(B)):
        for M in (None, lambda v: v / 7):
            one: list = []
            two: list = []
            options = {"tol": tol, "method": "pseudo"}
            if solver != "pcg":
                options["restart"] = 8
            X, info = solve(G, torch.from_numpy(B).to(device),
                            None if start is None else torch.from_numpy(start).to(device), M,
                            callback=one.append, **options)
            Y, same = solve(A, B, start, M, callback=two.append, **options)
            assert isinstance(X, torch.Tensor) and X.device.type == device
            X = X.cpu().numpy()
            assert X.dtype == Y.dtype and X.shape == Y.shape
            np.testing.assert_array_equal(info, same)
            np.testing.assert_array_equal(info, 0)
            assert len(one) == len(two)
            np.testing.assert_allclose(one, two, rtol=2e-2)
            wide = np.result_type(dtype, np.float64)
            residual = np.linalg.norm(B - A.astype(wide) @ X.astype(wide), axis=0)
            assert (residual <= 1.01 * tol * np.linalg.norm(B, axis=0)).all()


def test_tensors_and_functions_as_matrix_and_preconditioner():
    A, B = system(np.float64, True)
    b = torch.from_numpy(B[:, 0])
    dense = torch.from_numpy(A.toarray())
    inverse = torch.linalg.inv(dense)
    for matrix in (dense, dense.to_sparse_csr(), Matrix(A), Matrix(A, matrix=False)):
        for solver in ("fgmres", "pcg"):
            history: list = []
            x, info = si.solve(matrix, b, M=inverse, solver=solver, tol=1e-10,
                               callback=history.append)
            assert info == 0 and len(history) == 1 and isinstance(x, torch.Tensor)
            np.testing.assert_allclose(A @ np.asarray(x), B[:, 0], atol=1e-9)

    buffer = torch.empty_like(b)

    def scaled(v):    # overwrites its argument and returns the same buffer each time
        v /= 6
        return buffer.copy_(v)

    x, info = si.fgmres(Matrix(A), b, M=scaled, tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(A @ np.asarray(x), B[:, 0], atol=1e-8)


def test_blocks_share_products():
    A, B = system(np.float64)
    G = Matrix(A)
    G.__class__ = type("Blocks", (Matrix,), {"accepts_blocks": True})
    X, info = si.fgmres(G, torch.from_numpy(B), maxiter=4)
    np.testing.assert_array_equal(info, 4)
    assert X.shape == B.shape and G.widths == [3] * 5
    X, info = si.fgmres(G, torch.from_numpy(B[:, :0]))
    assert X.shape == (len(B), 0) and info.shape == (0,)
    x, info = si.fgmres(G, torch.from_numpy(B[:, :1]), tol=1e-9)
    assert x.shape == (len(B),) and info == 0
    for solver in (si.fgmres, si.pcg):
        with pytest.raises(NotImplementedError, match='use method="pseudo"'):
            solver(G, torch.from_numpy(B), method="block")


def test_products_of_unfinished_columns_only():
    """The check of a finished column does not multiply the others."""
    A, B = system(np.float64, True)
    G = Matrix(A)
    G.__class__ = type("Blocks", (Matrix,), {"accepts_blocks": True})
    X, info = si.pcg(G, torch.from_numpy(B), tol=[1e-1, 1e-5, 1e-10])
    np.testing.assert_array_equal(info, 0)
    widths = G.widths
    assert widths.count(3) < widths.count(1)
    norms = np.linalg.norm(A @ np.asarray(X) - B, axis=0) / np.linalg.norm(B, axis=0)
    assert (norms <= [1e-1, 1e-5, 1e-10]).all()


def test_host_matrices_keep_the_serial_solvers(monkeypatch):
    """An imported PyTorch, CPU tensors for b and the `device` of NumPy arrays change nothing."""
    monkeypatch.undo()    # also tensors in host memory
    A, B = system(np.float64, True)
    for matrix in (A, A.toarray(), sip.SpMV(A), lambda v: A @ v):
        for solver in (si.fgmres, si.pcg):
            x, info = solver(matrix, B[:, 0], tol=1e-8)
            y, same = solver(matrix, torch.from_numpy(B[:, 0]), tol=1e-8)
            assert info == same == 0 and isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
            np.testing.assert_array_equal(x, y)


def test_input_errors(monkeypatch):
    monkeypatch.undo()    # also tensors in host memory
    A, B = system(np.float64)
    G = Matrix(A)
    b = torch.from_numpy(B[:, 0])
    elsewhere = torch.empty(len(b), device="meta", dtype=b.dtype)
    for solver in (si.fgmres, si.pcg):
        with pytest.raises(TypeError, match="b must be a torch tensor on cpu, got ndarray"):
            solver(G, B[:, 0])
        with pytest.raises(ValueError, match="b must be on cpu, got meta"):
            solver(G, elsewhere)
        for host in (A, A.toarray(), sip.SpMV(A)):
            with pytest.raises(TypeError, match="b is on meta, but A takes NumPy arrays"):
                solver(host, elsewhere)
        with pytest.raises(TypeError, match="x0 must be a torch tensor"):
            solver(G, b, B[:, 0])
        with pytest.raises(ValueError, match="detached"):
            solver(G, b.clone().requires_grad_())
        with pytest.raises(ValueError, match="NaN or Inf"):
            solver(G, b * np.nan)
        with pytest.raises(ValueError, match="shape"):
            solver(G, b[:-1])
        with pytest.raises(ValueError, match="x0 must have shape"):
            solver(G, b, b[:-1])
        with pytest.raises(TypeError, match="preconditioner must return a torch tensor"):
            solver(G, b, M=lambda v: v.numpy())
        with pytest.raises(ValueError, match="preconditioner output must have shape"):
            solver(G, b, M=lambda v: v[:-1])
        with pytest.raises(ValueError, match="preconditioner returned NaN"):
            solver(G, b, M=lambda v: v / 0.)
        with pytest.raises(TypeError, match="complex values in a real solve"):
            solver(G, b, M=lambda v: v * 1j)
        with pytest.raises(ValueError, match="backend"):
            solver(G, b, backend="gpu")
        nowhere = SimpleNamespace(tensors=True, shape=A.shape, dtype=A.dtype)
        with pytest.raises(TypeError, match="needs an attribute device"):
            solver(nowhere, b)
        own = Matrix(A)
        own._matrix = "a name that this class uses for something else"
        assert solver(own, b, maxiter=2)[1] == 2
    with pytest.raises(ValueError, match="deflation"):
        si.fgmres(G, b, deflation="all")


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_vectors_near_the_limits(scale):
    A, B = system(np.float64, True)
    b = torch.from_numpy(B * scale)
    for solver in (si.fgmres, si.pcg):
        X, info = solver(Matrix(A), b, tol=1e-9, method="pseudo")
        np.testing.assert_array_equal(info, 0)
        np.testing.assert_allclose(A @ (np.asarray(X) / scale), B, atol=1e-7)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
@pytest.mark.parametrize("dtype,factor", [("f", 5e37), ("f", 1e-40), ("d", 2e307), ("d", 1e-305)])
def test_entries_near_the_limits_of_the_dtype(dtype, factor, solver, dense):
    plain = fd3d(4, 4, 3)
    A = sp.csr_matrix(plain * factor, dtype=dtype)
    x = np.random.default_rng(0).random(A.shape[0]) / 2
    b = (plain @ x * factor).astype(dtype)
    T = torch.from_numpy(A.toarray()) if dense else Matrix(A).product
    tol = 1e-4 if dtype == "f" else 1e-9
    y, info = getattr(si, solver)(T, torch.from_numpy(b), tol=tol)
    _, same = getattr(si, solver)(A, b, tol=tol)
    assert info == same == 0
    np.testing.assert_allclose(np.asarray(y), x, atol=1e-2)


@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_precision_is_that_of_the_serial_solver(solver):
    A, _ = system(np.float64, True)
    b = np.ones(A.shape[0])
    for kind, right in (("f", "F"), ("F", "f"), ("F", "F"), ("f", "d"), ("d", "f"), ("d", "F")):
        matrix, rhs = A.astype(kind), b.astype(right)
        expected = getattr(si, solver)(matrix, rhs, tol=1e-4)[0]
        for G in (Matrix(matrix), torch.from_numpy(matrix.toarray())):
            seen = []

            def M(x):
                seen.append(x.dtype)
                return x / 6

            x, info = getattr(si, solver)(G, torch.from_numpy(rhs), M=M, tol=1e-4)
            assert info == 0 and x.numpy().dtype == expected.dtype
            assert set(seen) == {x.dtype}


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
@pytest.mark.parametrize("layout", ["to_dense", "to_sparse_csr", "to_sparse_coo"])
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_matrices_without_a_floating_point_dtype(solver, layout, dtype):
    A = getattr(torch.eye(5, dtype=dtype), layout)()
    b = torch.arange(10.).reshape(5, 2)
    x, info = getattr(si, solver)(A, b)
    assert not np.any(info)
    np.testing.assert_allclose(x.numpy(), b.numpy(), rtol=1e-6)


def test_progress_from_a_huge_initial_guess():
    # The rounding errors of the first component exceed the residual of the others.
    t = 2.**-52
    d, b = np.array([5, 1, t, 3*t]), np.array([5/t, 1, 1, 1])
    x0 = np.array([1/t, 0, 0, 0])
    x, info = si.fgmres(torch.diag(torch.from_numpy(d)), torch.from_numpy(b),
                        x0=torch.from_numpy(x0), tol=0, maxiter=2)
    residual = [float(b[i]) - float(d[i]) * float(x[i]) for i in range(4)]
    assert info == 2
    assert np.linalg.norm(residual) < .8 < np.linalg.norm(b - d*x0)


@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_operators_without_block_products(solver):
    A, B = system(np.float64, True)
    one, info = getattr(si, solver)(Matrix(A), torch.from_numpy(B), method="pseudo")

    def refuse(X):
        raise AssertionError("not for blocks")

    G = Matrix(A)
    for matmat, signs, blocks in ((None, {}, False), (refuse, {"accepts_blocks": False}, False),
                                  (lambda X: G @ X, {}, True)):
        G.widths.clear()
        op = SimpleNamespace(tensors=True, device=G.device, shape=G.shape, dtype=G.dtype,
                             matvec=lambda x: G @ x, matmat=matmat, **signs)
        X, same = getattr(si, solver)(op, torch.from_numpy(B))
        np.testing.assert_array_equal(info, same)
        np.testing.assert_allclose(np.asarray(X), np.asarray(one), rtol=1e-9)
        assert (max(G.widths) > 1) == blocks


def test_another_default_device(monkeypatch):
    """Tensors made by the solvers name their device."""
    monkeypatch.undo()    # Card takes tensors made without a device for host memory
    A, B = system(np.float64, True)
    for factor in (1., 1e-280, 1e300):
        for T in (Matrix(A * factor).product, torch.from_numpy((A * factor).toarray())):
            b = torch.from_numpy(B * factor)
            torch.set_default_device("meta")
            try:
                results = [solve(T, b, tol=1e-8, method="pseudo") for solve in (si.fgmres, si.pcg)]
            finally:
                torch.set_default_device(None)
            for X, info in results:
                np.testing.assert_array_equal(info, 0)
                np.testing.assert_allclose(A @ np.asarray(X), B, atol=1e-6)


def test_modules_with_parameters():
    """The outputs of a module record gradients, which the solvers drop."""
    A, B = system(np.float64, True)
    module = torch.nn.Linear(len(B), len(B), bias=False, dtype=torch.float64)
    module.weight.data = torch.eye(len(B), dtype=torch.float64) / 6
    for solver in (si.fgmres, si.pcg):
        x, info = solver(Matrix(A), torch.from_numpy(B[:, 0]), M=module, tol=1e-9)
        assert info == 0
        np.testing.assert_allclose(A @ np.asarray(x), B[:, 0], atol=1e-7)


def test_block_preconditioner_in_another_precision():
    A, B = system(np.float32, True)

    class M:
        accepts_blocks = True

        def solve(self, R):
            return R.double() / 6

    for solver in (si.fgmres, si.pcg):
        X, info = solver(Matrix(A), torch.from_numpy(B), M=M(), tol=1e-4)
        assert not info.any() and X.dtype == torch.float32


def test_conjugate_views():
    A, B = system(np.complex128, True)
    b = torch.from_numpy(B[:, 0])
    for solver in (si.fgmres, si.pcg):
        x, info = solver(Matrix(A), b.conj().conj_physical().conj(), tol=1e-10,
                         M=lambda v: (v.conj_physical() / 6).conj())
        assert info == 0
        np.testing.assert_allclose(A @ np.asarray(x), B[:, 0].conj(), atol=1e-8)


@pytest.mark.parametrize("layout", ["to_dense", "to_sparse_csr"])
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_autocast_changes_nothing(solver, layout):
    # Autocast would run the products of matrices in half precision.
    A = fd3d(6, 6, 6).astype(np.float32).toarray()
    A, P = (getattr(torch.from_numpy(X), layout)() for X in (A, np.diag(1 / A.diagonal())))
    b = torch.from_numpy(np.random.default_rng(1).standard_normal((216, 2)).astype(np.float32))
    seen = []

    def inverse(x):
        seen.append(torch.is_autocast_enabled("cpu"))
        return x / 6
    for M in (None, P, inverse):
        def solve():
            history: list = []
            x, info = getattr(si, solver)(A, b, M=M, tol=1e-5, callback=history.append)
            assert not info.any()
            return x, history
        x, history = solve()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y, same = solve()
        assert torch.equal(x, y)
        np.testing.assert_array_equal(history, same)
    assert seen[-1] and not seen[0]    # a function of the user keeps the setting of the user


@pytest.mark.parametrize("name", ["float16", "bfloat16", "complex32", "float32"])
@pytest.mark.filterwarnings("ignore:ComplexHalf")
def test_coordinates_of_any_dtype(name):
    """The solver applies a COO matrix without reading its entries."""
    if not hasattr(torch, name):
        pytest.skip(f"no {name}")
    A = torch.eye(3).to(getattr(torch, name)).to_sparse_coo()
    x, info = si.fgmrez(A, torch.ones(3))
    assert info == 0 and x.tolist() == [1, 1, 1]


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("factor", [np.float32, np.float64, np.complex64])
@pytest.mark.parametrize("dtype", ["bool", "int8", "int16", "int32", "int64", "float16", "bfloat16", "float32",
                                   "float64", "complex32", "complex64", "complex128"])
@pytest.mark.filterwarnings("ignore:ComplexHalf")
def test_mixed_dtypes(dtype, factor, on_device):
    """si.mixed takes every numeric tensor, and both ways through it give the same dtypes."""
    class Half:
        tensors, device = on_device, "cpu"
        shape, dtype = (3, 3), np.dtype(factor)

        def solve(self, b):
            assert str(b.dtype).endswith(self.dtype.name)
            return b * .5

    b = torch.tensor([1, 0, 1]).to(getattr(torch, dtype))
    x = si.mixed(Half()).solve(b)
    if b.is_floating_point() or b.is_complex():
        expected = b.dtype
        if factor == np.complex64 and not b.is_complex():
            expected = torch.complex128 if dtype == "float64" else torch.complex64
    else:
        name = np.result_type(np.dtype(dtype), np.dtype(factor)).name
        expected = getattr(torch, name)
    assert x.dtype == expected
    assert x.to(torch.complex128).tolist() == [.5, 0, .5]


@pytest.mark.parametrize("factor", [1e-25, 1e-9, 1., 1e9, 1e25])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex128])
def test_mixed_range(factor, dtype):
    """A preconditioner on the device of b solves once more if the first result is out of range."""
    calls: list = []

    class Scaled:
        tensors, device, accepts_blocks = True, "cpu", True
        shape, dtype = (3, 3), np.dtype(np.float32)

        def solve(self, b):
            calls.append(b.shape)
            return factor * (factor * b)

    b = torch.tensor([[1., 0.], [2., 0.], [3., 0.]], dtype=dtype) / factor
    x = si.mixed(Scaled()).solve(b)
    assert len(calls) == (2 if factor in (1e-25, 1e25) else 1) and x.dtype == dtype
    torch.testing.assert_close(x, factor * (factor * b), rtol=1e-5, atol=0)
