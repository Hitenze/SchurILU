# SPDX-License-Identifier: LGPL-2.1-only
"""Seed, statistics and work counts under block Chebyshev recurrences."""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen
from schurilu.eigen._evsl._dos import ProbeCounts, _kpm_width, kpm_dos
from schurilu.eigen._evsl._ops import Pencil


@pytest.mark.parametrize("deg", [0, 1, 27])
def test_generalized_probes_against_dense_eigendecomposition(deg):
    n, nvec = 11, 33
    M = sp.diags(np.linspace(1., 2., n), format="csr")
    A = sp.diags([-.25, 1., -.25], [-1, 0, 1], shape=(n, n), format="csr")
    P = Pencil(A, M)
    samples = ProbeCounts(n, 0., 2., .4, 1.2, "kpm", deg, 0, nvec)
    result = kpm_dos(P, 0., 2., deg=deg, nvec=nvec, damping=0,
                     rng=np.random.default_rng(454), _counts=samples)

    # T_j(M^-1 A - I) = Q T_j(Lambda - I) Q.T M, Q.T M Q = I.
    w, Q = la.eigh(A.toarray(), M.toarray())
    V = np.random.default_rng(454).standard_normal((nvec, n))
    j = np.arange(1, deg + 1)
    lo, hi = np.arccos([-.6, .2])
    primitive = np.r_[lo - hi, 2 * (np.sin(j * lo) - np.sin(j * hi)) / j] / np.pi
    weights = np.cos(np.outer(np.arccos(w - 1.), np.arange(deg + 1))) @ primitive
    counts = n * (((V @ Q) * (V @ (M @ Q))) @ weights) / np.sum(V**2, axis=1)
    np.testing.assert_allclose(samples.values, counts, atol=2e-12, rtol=1e-12)
    assert result.count(.4, 1.2) == pytest.approx(np.mean(counts), abs=2e-12)
    assert samples.stderr() == pytest.approx(np.std(counts, ddof=1) / np.sqrt(nvec))
    assert P.matvecs == P.solves == nvec * deg


def test_explicit_matmat_and_vector_only_callbacks():
    n, deg = 21, 9
    diagonal = np.linspace(-.8, .8, n)
    calls = []
    block = np.empty((n, 16))

    def mv(x):
        assert x.shape == (n,)
        calls.append(1)
        return diagonal * x

    def mm(x):
        calls.append(x.shape[1])
        np.multiply(x, diagonal[:, None], out=block[:, :x.shape[1]])
        x.fill(np.nan)
        return block[:, :x.shape[1]]

    op = LinearOperator((n, n), matvec=mv, matmat=mm, dtype=float)
    options = dict(method="kpm", seed=12, nvec=17, deg=deg, bounds=(-1., 1.))
    fast = eigen.spectral_density(op, **options)
    assert calls[-2 * deg:] == [16] * deg + [1] * deg
    calls.clear()
    ref = eigen.spectral_density(mv, n=n, **options)
    assert set(calls[-17 * deg:]) == {1}
    calls.clear()
    mass = eigen.spectral_density(op, sp.eye(n), bsolve=lambda x: x, **options)
    assert set(calls[-17 * deg:]) == {1}
    for result in (fast, mass):
        assert result.info["matvecs"] == 17 * deg
        np.testing.assert_allclose(result.y, ref.y, atol=1e-13)
        assert result.count_stderr(-.3, .2) == pytest.approx(ref.count_stderr(-.3, .2))


def test_kpm_respects_workspace_limit_and_rejects_invalid_blocks():
    assert _kpm_width(1, 7) == 16
    assert _kpm_width(2**17, 7) == _kpm_width(31, 2**17 - 1) == 4
    assert _kpm_width(2**20, 2) == 1
    op = LinearOperator((7, 7), matvec=lambda v: v, matmat=lambda V: V * np.nan, dtype=float)
    with pytest.raises(ValueError, match="finite"):
        eigen.spectral_density(op, method="kpm", deg=2, bounds=(-1., 1.), nvec=2)
