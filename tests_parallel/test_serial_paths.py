import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
import warnings

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel
from schurilu.utils import fd3d


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.parametrize("method", ["ilu0", "iluk", "ilut"])
def test_one_thread_skips_schedules(threads, method):
    A = fd3d(40, 40, 12)
    b = np.random.default_rng(3).normal(size=A.shape[0])
    threads(1)
    M = getattr(parallel, method)(A)
    ref = getattr(si, method)(A, backend="cpp")
    assert M.setup_widths[0].size == 0
    x = M(b)
    np.testing.assert_array_equal(x, ref(b))
    for count in (2, 4, 1):
        threads(count)
        np.testing.assert_array_equal(M(b), x)
    threads(4)
    wide = getattr(parallel, method)(A)
    assert wide.setup_widths[0].sum() == A.shape[0]
    np.testing.assert_array_equal(wide(b), x)


def test_fsai_adjoint_built_on_demand(threads):
    A = fd3d(70, 70, 16)
    b = np.random.default_rng(4).normal(size=A.shape[0])
    threads(1)
    M = parallel.fsai0(A)
    x = M(b)
    np.testing.assert_array_equal(x, si.fsai0(A, backend="cpp")(b))
    for count in (4, 2, 1):
        threads(count)
        np.testing.assert_array_equal(M(b), x)


def _pcg(A, b, M):
    history: list[float] = []
    x, info = si.pcg(A, b, M=M, tol=1e-9, maxiter=300, callback=history.append)
    assert info == 0
    return x, history


def test_pcg_is_thread_count_invariant(threads):
    A = fd3d(41, 41, 41)  # n >= 65536 uses fixed tiles
    b = np.random.default_rng(5).normal(size=A.shape[0])
    M, op = parallel.fsai0(A), parallel.SpMV(A)
    runs = []
    for count in (1, 2, 4):
        threads(count)
        runs.append(_pcg(op, b, M))
        runs.append(_pcg(A, b, M))
        runs.append(_pcg(op, b, None))
    for i in range(3):
        for j in range(i + 3, len(runs), 3):
            np.testing.assert_array_equal(runs[j][0], runs[i][0])
            np.testing.assert_array_equal(runs[j][1], runs[i][1])
    assert np.linalg.norm(b - A @ runs[0][0]) <= 1e-9 * np.linalg.norm(b)


def test_small_pcg_matches_serial_cpp(threads):
    A = fd3d(30, 25, 26)  # n < 65536: same sums as the serial backend
    b = np.random.default_rng(6).normal(size=A.shape[0])
    threads(4)
    x, history = _pcg(parallel.SpMV(A), b, parallel.fsai0(A))
    y, reference = _pcg(A, b, si.fsai0(A, backend="cpp"))
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(history, reference)


FORK_BUILDERS = {
    "ilut_nd": lambda A: parallel.ilut(A, lfil=8, ordering="nd"),
    "fsai0": parallel.fsai0,
    "arms": parallel.arms,
    "gemslr": parallel.GeMSLR,
}


def _fgmres(A, b):
    x, info = si.fgmres(parallel.SpMV(A), b, M=parallel.ilu0(A), tol=1e-9, maxiter=200)
    assert info == 0
    return x


def _blocks(A, B):
    M, op = parallel.iluk(A, lfil=1), parallel.SpMV(A)
    return (si.pcg(op, B, M=M, tol=1e-8, maxiter=60, method="block")[0],
            si.fgmres(A, B, M=M, tol=1e-8, maxiter=60, method="pseudo")[0])


def _built(A, b):
    return {name: build(A)(b) for name, build in FORK_BUILDERS.items()}


def _child(A, M, op, b, small, c, conn):
    try:
        conn.send((parallel._runtime.forked(), parallel._runtime.team_size(),
                   M(b), _pcg(op, b, M)[0], _built(small, c), _fgmres(A, b),
                   _blocks(small, np.column_stack([c, -2 * c + 1, c * c]))))
    except BaseException as exc:  # pragma: no cover - reported to the parent
        conn.send(exc)
    finally:
        conn.close()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(),
                    reason="fork is unavailable")
def test_forked_child_runs_serially(threads):
    A = fd3d(41, 41, 41)
    b = np.random.default_rng(7).normal(size=A.shape[0])
    threads(4)
    M, op = parallel.iluk(A, ordering="nd"), parallel.SpMV(A)
    small = fd3d(20, 20, 20)
    c = np.random.default_rng(8).normal(size=small.shape[0])
    expected = (M(b), _pcg(op, b, M)[0], _built(small, c), _fgmres(A, b),
                _blocks(small, np.column_stack([c, -2 * c + 1, c * c])))
    torch.ones(1 << 20).sum()  # make sure torch's own pool has started
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe(duplex=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        process = context.Process(target=_child, args=(A, M, op, b, small, c, child))
        process.start()
    child.close()
    try:
        assert parent.poll(120), "forked child did not finish"
        result = parent.recv()
    finally:
        process.join(5)
        if process.is_alive():
            process.kill()
    if isinstance(result, BaseException):
        raise result
    forked, team, x, y, built, z, blocks = result
    assert forked and team == 1
    np.testing.assert_array_equal(x, expected[0])
    np.testing.assert_array_equal(y, expected[1])
    # Factorizations built inside the child also run serially and match.
    assert built.keys() == expected[2].keys()
    for name, value in built.items():
        np.testing.assert_array_equal(value, expected[2][name])
    np.testing.assert_array_equal(z, expected[3])
    # Block solves in the child run serially and match too.
    for got, want in zip(blocks, expected[4]):
        np.testing.assert_array_equal(got, want)
    assert not parallel._runtime.forked()


def test_executor_finds_library_outside_torch_lib():
    from schurilu import backend
    import schurilu.parallel as sip

    moved = str(Path("missing-prefix") / "lib" / sip._library)
    runtime = backend._core._torch_executor(moved)
    assert runtime.team_size() >= 1
    missing = str(Path("missing") / "schurilu-not-a-library")
    if sys.platform == "darwin":
        # macOS loads torch's libraries as global images, so the last fallback finds them.
        assert backend._core._torch_executor(missing).team_size() >= 1
    else:
        with pytest.raises(ImportError, match="not loaded"):
            backend._core._torch_executor(missing)


_GLOBAL_SYMBOLS = """
import os, sys
sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_NOW)
import torch
sys.setdlopenflags(os.RTLD_LOCAL | os.RTLD_NOW)
from schurilu import backend
runtime = backend._core._torch_executor(os.path.join("missing", "schurilu-not-a-library"))
torch.set_num_threads(3)
print(runtime.team_size())
"""


@pytest.mark.skipif(not hasattr(os, "RTLD_GLOBAL") or sys.platform == "darwin",
                    reason="needs dlopen with RTLD_GLOBAL")
def test_executor_falls_back_to_global_symbols():
    # The last fallback finds torch's C API among the process's global symbols.
    out = subprocess.run([sys.executable, "-c", _GLOBAL_SYMBOLS], capture_output=True,
                         text=True, timeout=120, cwd=Path(__file__).parent)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["3"]


def _close_to_serial(y, history, x, reference, tol):
    """Same convergence as the serial solve; the sums differ only in their order."""
    assert abs(len(history) - len(reference)) <= 2
    assert np.linalg.norm(y - x) <= 1e3 * tol * np.linalg.norm(x)


@pytest.mark.parametrize("solver, dtype, factor", [
    (si.fgmres, np.float64, "ilu0"),
    (si.fgmres, np.float32, "ilu0"),
    (si.fgmrez, np.complex128, "ilu0"),
    (si.pcg, np.float64, "fsai0"),
])
def test_large_krylov_matches_serial_cpp(threads, solver, dtype, factor):
    # n >= 65536: the parallel solvers add 8192-entry tiles in tile order, so their results
    # do not depend on the thread count; the serial solvers sum in one piece.
    A = fd3d(41, 41, 41, dtype=dtype)
    b = np.random.default_rng(9).normal(size=A.shape[0]).astype(dtype)
    if np.iscomplexobj(b):
        b += 1j * b[::-1]
    tol = 1e-5 if dtype == np.float32 else 1e-9
    kw = dict(tol=tol, maxiter=300, restart=5) if solver is not si.pcg else dict(tol=tol, maxiter=300)

    def run(system, M, **extra):
        history: list[float] = []
        x, info = solver(system, b, M=M, callback=history.append, **kw, **extra)
        assert info == 0
        return x, history

    x, reference = run(A, getattr(si, factor)(A, backend="cpp"), backend="cpp")
    M, op = getattr(parallel, factor)(A), parallel.SpMV(A)
    first = None
    for count in (1, 2, 4):
        threads(count)
        for system in (A, op):
            y, history = run(system, M)
            _close_to_serial(y, history, x, reference, tol)
            if first is None:
                first = y, history
            np.testing.assert_array_equal(y, first[0])
            np.testing.assert_array_equal(history, first[1])


def _banded(n, dtype):
    # Cheap SPD (Hermitian for complex) matrix with a far band, so the tiles matter.
    off = -1.0 if np.dtype(dtype).kind == "f" else -1.0 + 0.25j
    A = sparse.diags([np.conj(off), off, -0.5, -0.5], [-1, 1, -256, 256], shape=(n, n))
    A = (A + sparse.identity(n) * 4.0).astype(dtype).tocsr()
    return A


@pytest.mark.parametrize("n", [65535, 65536, 65537])
@pytest.mark.parametrize("solver, dtype, factor, extra", [
    (si.fgmres, np.float64, "ilu0", {}),
    (si.fgmres, np.float64, None, {}),
    (si.fgmres, np.float64, "ilu0", {"x0": True}),
    (si.fgmrez, np.complex64, "ilu0", {}),
    (si.pcg, np.float32, "fsai0", {}),
    (si.pcg, np.complex128, "fsai0", {}),
    (si.pcg, np.float64, "fsai0", {"x0": True}),
])
def test_tile_threshold_matches_serial_cpp(threads, n, solver, dtype, factor, extra):
    # Below 65536 the parallel solvers give the serial bits; from 65536 on they add tiles,
    # with the same result at every thread count.
    A = _banded(n, dtype)
    rng = np.random.default_rng(n)
    b = rng.normal(size=n).astype(dtype)
    if np.iscomplexobj(b):
        b += 1j * rng.normal(size=n)
    x0 = rng.normal(size=n).astype(dtype) if extra.get("x0") else None
    tol = 1e-5 if dtype in (np.float32, np.complex64) else 1e-9
    kw = dict(tol=tol, maxiter=200)
    if solver is not si.pcg:
        kw["restart"] = 7

    def run(system, M, **more):
        history: list[float] = []
        x, info = solver(system, b, x0=x0, M=M, callback=history.append, **kw, **more)
        assert info == 0
        return x, history

    serial = getattr(si, factor)(A, backend="cpp") if factor else None
    x, reference = run(A, serial, backend="cpp")
    M = getattr(parallel, factor)(A) if factor else None
    op = parallel.SpMV(A)
    first = None
    for count in (1, 2, 4):
        threads(count)
        for system in (A, op):
            y, history = run(system, M)
            if n < 65536 or (M is None and system is A):  # no parallel plan: the serial solve
                np.testing.assert_array_equal(y, x)
                np.testing.assert_array_equal(history, reference)
                continue
            _close_to_serial(y, history, x, reference, tol)
            if first is None:
                first = y, history
            np.testing.assert_array_equal(y, first[0])
            np.testing.assert_array_equal(history, first[1])


def test_large_planczos_matches_serial_cpp(threads):
    A = _banded(70000, np.float64)
    v = np.random.default_rng(11).normal(size=A.shape[0])
    ref = si.planczos(A, v, M=si.fsai0(A, backend="cpp"), m=20, backend="cpp")
    M, op = parallel.fsai0(A), parallel.SpMV(A)
    for count in (1, 2, 4):
        threads(count)
        np.testing.assert_array_equal(si.planczos(op, v, M=M, m=20), ref)
        np.testing.assert_array_equal(si.planczos(A, v, M=M, m=20), ref)
