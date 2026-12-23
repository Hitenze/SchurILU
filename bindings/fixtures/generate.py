"""Write reference factorizations from SchurILU's Python package (C++ backend).

Run from the repository root with the package installed:

    python bindings/fixtures/generate.py

Each case directory holds raw little-endian arrays (.i64, .f64, .f32) and a
meta.txt with the parameters. Only real types are stored. Factorizations and
orderings use only IEEE arithmetic and integer logic; the Krylov fixtures
also depend on the platform's hypot (Givens rotations), so they may need
regenerating on another C library.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import schurilu as si
from schurilu.utils import fd3d

HERE = Path(__file__).resolve().parent


def random_matrix(n=80, seed=11):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.08, random_state=rng, format="csr") + 3 * sp.eye(n)
    A = A.tocsr()
    A.sort_indices()
    return A


def write(folder: Path, name: str, array):
    array = np.ascontiguousarray(array)
    suffix = {np.dtype(np.int64): "i64", np.dtype(np.float64): "f64",
              np.dtype(np.float32): "f32"}[array.dtype]
    array.astype(array.dtype.newbyteorder("<")).tofile(folder / f"{name}.{suffix}")


def write_csr(folder, name, M, dtype):
    M = M.tocsr()
    write(folder, f"{name}_indptr", M.indptr.astype(np.int64))
    write(folder, f"{name}_indices", M.indices.astype(np.int64))
    write(folder, f"{name}_data", M.data.astype(dtype))


def case(name, A, dtype, method, params, factor):
    folder = HERE / name
    folder.mkdir()
    A = A.astype(dtype).tocsr()
    write_csr(folder, "A", A, dtype)
    M = factor(A)
    write_csr(folder, "L", M.L, dtype)
    write_csr(folder, "U", M.U, dtype)
    write(folder, "D", np.asarray(M.D, dtype=dtype))
    if M.S is not None:
        write_csr(folder, "S", M.S, dtype)
        write_csr(folder, "E", M.E, dtype)
        write_csr(folder, "F", M.F, dtype)
    b = np.linspace(-1, 1, A.shape[0]).astype(dtype)
    write(folder, "b", b)
    write(folder, "x", M.solve(b))
    if getattr(M, "perm", None) is not None:
        write(folder, "perm", np.asarray(M.perm, dtype=np.int64))
    lines = [f"method={method}", f"n={A.shape[0]}", f"nb={M.nB}", f"nnz={M.nnz}",
             f"pivots_replaced={M.n_pivot_replaced}"]
    lines += [f"{k}={v}" for k, v in params.items()]
    (folder / "meta.txt").write_text("\n".join(lines) + "\n")


def two_level_case(name, A, dtype, nb):
    folder = HERE / name
    folder.mkdir()
    A = A.astype(dtype).tocsr()
    write_csr(folder, "A", A, dtype)
    M = si.ilut(A, nB=nb, droptol=(1e-3, 1e-3, 1e-4), backend="cpp")
    inner = si.ilut(M.S, backend="cpp")
    p = np.random.default_rng(1).permutation(A.shape[0]).astype(np.int64)
    b = np.linspace(-1, 1, A.shape[0]).astype(dtype)
    write(folder, "b", b)
    write(folder, "x", M.with_schur_solver(inner).solve(b))
    write(folder, "p", p)
    write(folder, "xp", M.with_schur_solver(inner, p=p).solve(b))
    weights = np.linspace(0.5, 2.0, A.shape[0] - nb).astype(dtype)
    write(folder, "w", weights)
    write(folder, "xf", M.with_schur_solver(lambda x: weights * x).solve(b))
    (folder / "meta.txt").write_text(f"method=two_level\nn={A.shape[0]}\nnb={nb}\n")


def main():
    for child in HERE.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
    grid = fd3d(8, 7, 3)
    rand = random_matrix()
    for dtype, tag in ((np.float64, "f64"), (np.float32, "f32")):
        case(f"ilut_grid_{tag}", grid, dtype, "ilut", {"droptol": "1e-3", "lfil": "20"},
             lambda A: si.ilut(A, droptol=1e-3, lfil=20, backend="cpp"))
        case(f"ilut_random_{tag}", rand, dtype, "ilut", {"droptol": "1e-2", "lfil": "8"},
             lambda A: si.ilut(A, droptol=1e-2, lfil=8, backend="cpp"))
        nb = grid.shape[0] - 30
        case(f"ilut_partial_{tag}", grid, dtype, "ilut_partial",
             {"droptol": "1e-3,1e-3,1e-4", "lfil": "30,30,60"},
             lambda A: si.ilut(A, nB=nb, droptol=(1e-3, 1e-3, 1e-4), lfil=(30, 30, 60),
                               backend="cpp"))
        case(f"ilu0_grid_{tag}", grid, dtype, "ilu0", {},
             lambda A: si.ilu0(A, backend="cpp"))
        case(f"iluc_grid_{tag}", grid, dtype, "iluc", {"droptol": "1e-2", "lfil": "15", "drop": "0"},
             lambda A: si.iluc(A, droptol=1e-2, lfil=15, backend="cpp"))
        case(f"iluc_random_{tag}", rand, dtype, "iluc", {"droptol": "1e-3", "lfil": "-1", "drop": "-1"},
             lambda A: si.iluc(A, droptol=1e-3, lfil=None, drop="matlab", backend="cpp"))
        shifted = (rand - 2.5 * sp.eye(rand.shape[0])).tocsr()
        shifted.sort_indices()
        case(f"ilutp_random_{tag}", shifted, dtype, "ilutp",
             {"droptol": "1e-3", "lfil": "20", "permtol": "1.0", "swaps": "1"},
             lambda A: si.ilutp(A, droptol=1e-3, lfil=20, permtol=1.0, backend="cpp"))
        case(f"iluk_random_{tag}", rand, dtype, "iluk", {"level": "2", "modified": "1"},
             lambda A: si.iluk(A, lfil=2, modified=True, backend="cpp"))


def fsai_case(name, A, dtype, assume):
    folder = HERE / name
    folder.mkdir()
    A = A.astype(dtype).tocsr()
    write_csr(folder, "A", A, dtype)
    M = si.fsai0(A, backend="cpp")
    write_csr(folder, "L", M.L, dtype)
    b = np.linspace(-1, 1, A.shape[0]).astype(dtype)
    write(folder, "b", b)
    write(folder, "x", M.solve(b))
    (folder / "meta.txt").write_text(f"method=fsai0\nn={A.shape[0]}\nassume={int(assume)}\n")


def arms_case(name, A, dtype, params):
    folder = HERE / name
    folder.mkdir()
    A = A.astype(dtype).tocsr()
    write_csr(folder, "A", A, dtype)
    M = si.arms(A, backend="cpp", **params)
    # ARMS applies in double precision: store the right-hand side as solved.
    b = np.linspace(-1, 1, A.shape[0]).astype(dtype).astype(np.result_type(dtype, np.float64))
    write(folder, "b", b)
    write(folder, "x", M.solve(b))
    lines = [f"method=arms", f"n={A.shape[0]}", f"nnz={M.nnz}", f"levels={M.nlev}"]
    lines += [f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in params.items()]
    (folder / "meta.txt").write_text("\n".join(lines) + "\n")


def krylov_case(name, A, dtype, solver, b, **params):
    """A Krylov solve with an ILUT(1e-2) preconditioner, or none."""
    folder = HERE / name
    folder.mkdir()
    A = A.astype(dtype).tocsr()
    write_csr(folder, "A", A, dtype)
    b = np.asarray(b, dtype=dtype)
    write(folder, "b", b)
    M = si.ilut(A, droptol=1e-2, backend="cpp") if params.pop("precondition", True) else None
    x0 = params.pop("x0", None)
    if x0 is not None:
        x0 = np.asarray(x0, dtype=dtype)
        write(folder, "x0", x0)
    history = []
    fn = si.fgmres if solver == "fgmres" else si.pcg
    x, info = fn(A, b, x0=x0, M=M, callback=history.append, backend="cpp", **params)
    assert x.dtype == dtype
    write(folder, "x", x)
    write(folder, "history", np.asarray(history, dtype=np.float64))
    lines = [f"method={solver}", f"n={A.shape[0]}", f"info={info}", f"precondition={int(M is not None)}"]
    lines += [f"{k}={v}" for k, v in params.items()]
    (folder / "meta.txt").write_text("\n".join(lines) + "\n")


def ordering_case(name, A):
    """Every ordering and partition of one matrix, with default settings and a few others."""
    from schurilu.reordering import amd, ddpq, kway_partition, multilevel_partition_kway, nested_dissection, rcm

    folder = HERE / name
    folder.mkdir()
    A = A.astype(np.float64).tocsr()
    write_csr(folder, "A", A, np.float64)
    write(folder, "rcm", rcm(A, backend="cpp"))
    write(folder, "amd", amd(A, backend="cpp"))
    write(folder, "amd_dense1", amd(A, 1.0, backend="cpp"))
    write(folder, "nd", nested_dissection(A, backend="cpp"))
    write(folder, "nd_leaf8", nested_dissection(A, 8, backend="cpp"))
    p, q, nb = ddpq(A, backend="cpp")
    write(folder, "ddpq_p", p)
    write(folder, "ddpq_q", q)
    p, q, nb_c = ddpq(A, 0.5, scan="c", backend="cpp")
    write(folder, "ddpq_c_p", p)
    write(folder, "ddpq_c_q", q)
    write(folder, "kway4", kway_partition(A, 4))
    write(folder, "kway12_seed", kway_partition(A, 12, method="kway", seed=9, contig=True))
    perm, lev, nlev, dom = multilevel_partition_kway(A, 3, 4, 8, return_domains=True)
    write(folder, "ml_perm", perm)
    write(folder, "ml_lev", lev)
    write(folder, "ml_dom", dom)
    lines = [f"n={A.shape[0]}", f"ddpq_nb={nb}", f"ddpq_c_nb={nb_c}"]
    (folder / "meta.txt").write_text("\n".join(lines) + "\n")


def extra():
    grid = fd3d(8, 7, 3)
    sym = ((grid + grid.T) * 0.5).tocsr()
    sym.sort_indices()
    rng = np.random.default_rng(8)
    G = sp.random(90, 90, density=0.04, random_state=rng, format="csr")
    gram = (G.T @ G + 0.5 * sp.eye(90)).tocsr()
    gram.sort_indices()
    for dtype, tag in ((np.float64, "f64"), (np.float32, "f32")):
        fsai_case(f"fsai0_grid_{tag}", sym, dtype, False)
        fsai_case(f"fsai0_gram_{tag}", gram, dtype, True)
        arms_case(f"arms_grid_{tag}", grid, dtype, {})
        arms_case(f"arms_noscale_{tag}", grid, dtype, {"scale": False, "last_pivot": False})
    for dtype, tag in ((np.float64, "f64"), (np.float32, "f32")):
        two_level_case(f"two_level_{tag}", grid, dtype, grid.shape[0] - 30)
    ordering_case("ordering_grid", fd3d(10, 9, 4))
    ordering_case("ordering_random", random_matrix(200, seed=4))
    n = grid.shape[0]
    exact = np.zeros(n)
    exact[0], exact[n // 2] = 3, 4  # a norm every summation order computes exactly
    generic = np.random.default_rng(5).standard_normal(n)
    for dtype, tag, tol in ((np.float64, "f64", 1e-10), (np.float32, "f32", 1e-4)):
        krylov_case(f"fgmres_{tag}", grid, dtype, "fgmres", exact, tol=tol, restart=10)
        krylov_case(f"fgmres_plain_{tag}", grid, dtype, "fgmres", generic, tol=tol, restart=15,
                    precondition=False)
        krylov_case(f"pcg_{tag}", sym, dtype, "pcg", exact, tol=tol)
        krylov_case(f"pcg_limit_{tag}", sym, dtype, "pcg", generic, tol=tol, maxiter=5,
                    precondition=False)
        guess = np.random.default_rng(6).standard_normal(n)
        krylov_case(f"fgmres_x0_{tag}", grid, dtype, "fgmres", generic, tol=tol, restart=8, x0=guess)
        krylov_case(f"pcg_zero_rhs_{tag}", sym, dtype, "pcg", np.zeros(n), tol=tol, atol=1e-6, maxiter=40,
                    x0=guess, precondition=False)


if __name__ == "__main__":
    main()
    extra()
