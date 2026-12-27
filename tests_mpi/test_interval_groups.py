# SPDX-License-Identifier: LGPL-2.1-only
"""Redistribution across disjoint groups with a different parent row layout."""

import numpy as np
import pytest

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")
from mpi4py import MPI


def _operator(layout, data):
    d = layout.local(data)
    return RowOperator(layout, lambda x: d * x)


def _parent():
    comm = MPI.COMM_WORLD
    sizes = [12] if comm.size == 1 else [0, 12 - (comm.size - 2)] + [1] * (comm.size - 2)
    return RowLayout.from_local_size(sizes[comm.rank])


@pytest.mark.parametrize("method", ["PLanN", "RLanR"])
def test_groups_local_ownership_and_mass(method, monkeypatch):
    owner = _parent()
    groups = min(2, owner.size)
    w = np.arange(owner.n, dtype=float)
    w[5] = 4.
    d = np.linspace(.6, 1.1, owner.n)
    A, M = _operator(owner, d * w), _operator(owner, d)
    m = owner.local(d)
    seen = []

    def factory(group):
        seen.append(group.size)
        mg, ag = group.local(d), group.local(d * w)
        ops = dict(A=_operator(group, d * w), M=_operator(group, d))
        if method == "RLanR":
            ops["solve_shift"] = lambda z, b: b / (ag - z * mg)
        else:
            ops["bsolve"] = lambda x: x / mg
        return ops

    def forbidden(*args):
        raise AssertionError("group vectors must be exchanged directly")

    with monkeypatch.context() as mp:
        mp.setattr(RowLayout, "gather", forbidden)
        mp.setattr(RowLayout, "allgather", forbidden)
        result = eigen.mpi.solve(A, (2., 8.), M=M, nslices=3, ngroups=groups,
                                 group_operator=factory, method=method, dos="kpm",
                                 bounds=(-.5, 11.5), dos_deg=10, dos_nvec=2, filter_deg=10,
                                 bsolve=lambda x: x / m, v0=np.ones(owner.nloc),
                                 refinement="ritz")
    assert len(seen) == 1
    assert result.info["ngroups"] == groups
    assert result.info["group_sizes"].sum() == owner.size
    assert len(result.info["slice_results"]) == 3
    assert result.local_eigenvectors.shape == (owner.nloc, 7)
    if method == "RLanR":
        stats = result.info["shift_solver"]
        assert stats["application"] == "group_collective"
        assert {s["group"] for s in stats["shifts"]} == set(range(groups))
    np.testing.assert_allclose(result.eigenvalues, w[2:9], atol=1e-9)
    V = result.gather_vectors()
    if not owner.rank:
        np.testing.assert_allclose(V.T @ (d[:, None] * V), np.eye(7), atol=1e-10)
        R = (w * d)[:, None] * V - result.eigenvalues * (d[:, None] * V)
        np.testing.assert_allclose(result.residuals, np.linalg.norm(R, axis=0), atol=1e-12)


def test_automatic_redistribution_is_collective():
    owner = _parent()
    if owner.size < 2:
        pytest.skip("multiple groups need two ranks")
    w = np.arange(owner.n, dtype=float)
    A = _operator(owner, w)
    opts = dict(nslices=2, ngroups=2, filter_deg=8, bounds=(-1., 12.), dos_nvec=2,
                dos_deg=10, eigvecs=False)
    with pytest.raises(ValueError, match="redistribute"):
        eigen.mpi.solve(A, (2., 6.), **opts)

    def redistribute(group):
        assert owner.comm.allreduce(group.n) == owner.n * owner.size
        return _operator(group, w)

    A.redistribute = redistribute
    result = eigen.mpi.solve(A, (2., 6.), **opts)
    np.testing.assert_allclose(result.eigenvalues, w[2:7], atol=1e-9)
    assert result.local_eigenvectors is None


def test_failures_reach_other_groups():
    owner = _parent()
    w = np.arange(owner.n, dtype=float)
    A = _operator(owner, w)
    opts = dict(nslices=2, ngroups=min(2, owner.size), bounds=(-1., 12.), dos_nvec=2,
                dos_deg=10, filter_deg=8)

    def bad(group):
        d = group.local(w)
        return RowOperator(group, lambda x: d * x if owner.rank else d[:-1] * x[:-1])

    with pytest.raises(ValueError, match="shape"):
        eigen.mpi.solve(A, (2., 6.), group_operator=bad, **opts)
    with pytest.raises(ValueError, match="group_operator"):
        eigen.mpi.solve(A, (2., 6.), group_operator=lambda layout: {"unknown": A}, **opts)
