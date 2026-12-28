# SPDX-License-Identifier: LGPL-2.1-only
"""Complex generalized intervals with root and distributed Hermitian inputs."""

import numpy as np
import pytest

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator
from tests.eigen.test_hermitian_intervals import matrices

pytest.importorskip("mpi4py")
from mpi4py import MPI


def _options():
    return dict(hermitian=True, dos="kpm", bounds=(-.5, 9.5), dos_deg=7, dos_nvec=2,
                tol=1e-8, refinement="ritz", filter_deg=8, nev=5)


def _check(A, M, w, result, V):
    np.testing.assert_allclose(result.eigenvalues, w[3:9], atol=1e-10)
    assert result.info["dtype"] == "complex128" and result.info["hermitian"]
    assert V.dtype == np.complex128 and np.linalg.norm(V.imag) > .1
    np.testing.assert_allclose(V.conj().T @ M @ V, np.eye(6), atol=2e-12)
    R = A @ V - (M @ V) * result.eigenvalues
    np.testing.assert_allclose(result.residuals, np.linalg.norm(R, axis=0), atol=2e-12)
    assert max(result.residuals) <= 1e-8


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"])
def test_hermitian_root_interval(method):
    A, M, w, Q = matrices(10)
    root = not MPI.COMM_WORLD.rank
    r = eigen.mpi.solve(A if root else None, (3., 8.), M=M if root else None,
                        method=method, v0=Q[:, 3] if root else None,
                        rational="ls" if method == "RLanR" else "power", **_options())
    _check(A, M, w, r, r.eigenvectors)
    if method.startswith("R"):
        info = r.info["shift_solver"]
        assert info["application"] == "root"
        assert len(info["shifts"]) == 2
        assert sum(s["factorizations"] for s in info["shifts"]) == 1


@pytest.mark.parametrize("method", ["PLanR", "RLanN"])
def test_complex_rows_across_groups(method):
    comm = MPI.COMM_WORLD
    A, M, w, Q = matrices(10)
    if comm.size == 1:
        parent = RowLayout.from_global_size(len(w))
    else:
        # An empty parent rank still owns data in its slice group.
        total = len(w)
        pos = max(0, comm.rank - 1)
        nloc = (total * comm.rank // (comm.size - 1)
                - total * pos // (comm.size - 1))
        parent = RowLayout.from_local_size(nloc)

    def make(layout):
        a, m = (RowOperator.from_local_matrix(layout, H[layout.rows]) for H in (A, M))
        inv = np.linalg.inv(M)[layout.rows]

        def solve(z, x):
            rhs = layout.allgather(x)
            return np.linalg.solve(A - z * M, rhs)[layout.rows]

        ops = dict(A=a, M=m, bsolve=lambda x: inv @ layout.allgather(x))
        if method.startswith("R"):
            ops["solve_shift"] = solve
        return ops

    ops = make(parent)
    result = eigen.mpi.solve(ops["A"], (3., 8.), M=ops["M"], method=method,
                             bsolve=ops["bsolve"], v0=Q[parent.rows, 3],
                             nslices=2, ngroups=min(comm.size, 2), group_operator=make,
                             **_options())
    assert result.local_eigenvectors.shape == (parent.nloc, 6)
    V = parent.allgather(result.local_eigenvectors)
    _check(A, M, w, result, V)
    # Principal angles at the double root are insensitive to phase and
    # rotations within the returned eigenspace.
    import scipy.linalg as la
    assert max(la.subspace_angles(V[:, 3:5], Q[:, 6:8])) < 1e-10
    assert result.info["group_sizes"].sum() == comm.size
    if method.startswith("R"):
        info = result.info["shift_solver"]
        assert info["application"] == "group_collective"
        assert len(info["shifts"]) == 4
        assert all(s["max_relative_residual"] < 1e-10 for s in info["shifts"])


def test_bad_conjugate_half_and_hermitian_mode_fail_collectively():
    layout = RowLayout.from_global_size(10)
    d = np.arange(layout.start, layout.stop, dtype=float)
    A = RowOperator(layout, lambda x: d * x, dtype=np.complex128)
    kwargs = _options()
    kwargs["method"] = "RLanR"
    with pytest.raises(ValueError, match="residual check"):
        eigen.mpi.solve(A, (3., 8.), **kwargs,
                        solve_shift=lambda z, b: b / (d - z) if z.imag > 0 else b)
    if layout.size > 1:
        with pytest.raises(ValueError, match="hermitian"):
            eigen.mpi.solve(A, (3., 8.), hermitian=not layout.rank)
    empty = eigen.mpi.solve(A, (14., 19.), **_options())
    assert empty.local_eigenvectors.dtype == np.complex128
    assert empty.local_eigenvectors.shape == (layout.nloc, 0)


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"])
def test_large_null_space(method):
    n = 40
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    w = np.r_[rng.uniform(.1, 2., n // 2) * rng.choice([-1, 1], n // 2), np.zeros(n - n // 2)]
    A = (Q * w) @ Q.conj().T
    A = .5 * (A + A.conj().T)
    rows = RowLayout.from_global_size(n)
    local = RowOperator.from_local_matrix(rows, A[rows.rows])
    # Rational filters need solve_shift for local rows.
    for op in (A,) if method.startswith("RLan") else (A, local):
        r = eigen.mpi.solve(op, (.05, 10.), method=method, hermitian=True)
        np.testing.assert_allclose(r.eigenvalues, np.sort(w[w > .05]), atol=1e-10)
