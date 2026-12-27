# SPDX-License-Identifier: LGPL-2.1-only
"""Command-line drivers (Schurcheb test_schur.ex, EVSL MM*/GEN/Lap*/LanDos) and utils."""

import io
import os

import numpy as np
import pytest
import scipy.io
import scipy.linalg as sla

import schurilu.eigen as ae
from schurilu.eigen.cli import main, read_matfile

from ._problems import fem_2d, laplacian


def _run(argv):
    buf = io.StringIO()
    from schurilu.eigen import cli
    cmd = {"schurcheb": cli.schurcheb_main, "evsl": cli.evsl_main, "landos": cli.landos_main}
    rc = cmd[argv[0]](argv[1:], out=buf)
    return rc, buf.getvalue()


@pytest.mark.parametrize("conv", ["fd3d", "evsl", "schurcheb"])
@pytest.mark.parametrize("dims", [(5, 1, 1), (1, 4, 1), (4, 3, 1), (3, 4, 5), (3, 1, 4)])
def test_laplacian_conventions_and_exact_eigenvalues(conv, dims):
    if conv == "fd3d" and dims == (3, 1, 4):
        pytest.skip("fd3d needs ny > 1 in 3D")
    A = ae.utils.laplacian(*dims, convention=conv)
    np.testing.assert_allclose(ae.utils.laplacian_eigenvalues(*dims, convention=conv),
                               np.linalg.eigvalsh(A.toarray()), atol=1e-12)
    ev = ae.utils.laplacian_eigenvalues(*dims, convention=conv, interval=(1.0, 3.0))
    assert np.all((ev >= 1.0 - 1e-12) & (ev <= 3.0 + 1e-12))
    if dims == (3, 4, 5):
        assert (abs(A - laplacian(3, 4, 5))).max() == 0       # 3D: all conventions agree
    with pytest.raises(ValueError):
        ae.utils.laplacian(3, 3, 3, convention="matlab")


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_mmread_zero_based(tmp_path):
    A = laplacian(6, 5)
    c = A.tocoo()
    p = tmp_path / "a0.mtx"
    with open(p, "w") as fh:
        fh.write("%%%%MatrixMarket matrix coordinate real general\n%% comment\n%d %d %d\n"
                 % (A.shape[0], A.shape[1], c.nnz))
        for i, j, v in zip(c.row, c.col, c.data):
            fh.write("%d %d %.17g\n" % (i, j, v))
    assert abs(ae.utils.mmread(p, index_base=0) - A).max() == 0
    q = tmp_path / "a1.mtx"
    scipy.io.mmwrite(str(q), A, symmetry="symmetric")
    result = ae.utils.mmread(q)
    assert scipy.sparse.isspmatrix_csr(result)
    assert abs(result - A).max() == 0


def test_schurcheb_cli_output_and_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ev = ae.utils.laplacian_eigenvalues(12, 11, 1, convention="schurcheb")
    a, b = 0.0, 0.5 * (ev[14] + ev[15])                  # 15 eigenvalues in [a, b]
    rc, out = _run(["schurcheb", "-n", "12", "11", "1", "-ab", str(a), str(b), "-neig", "15",
                    "-ndom", "4", "-nnode", "6", "-write_eig", "eigs", "-write_vec", "vecs",
                    "-print_level", "0"])
    assert rc == 0
    lines = out.splitlines()
    i = lines.index("     approx             |   residual 2-norm")
    rows = lines[i + 1:i + 16]
    lam = np.array([float(r.split("|")[0]) for r in rows])
    np.testing.assert_allclose(lam, ev[:15], rtol=1e-8)
    assert all(len(r.split("|")[0]) == 24 for r in rows)
    assert lines[i + 16] == "Found 15 eigenvalues in[%8.6g,%8.6g]" % (a, b)
    w = np.loadtxt("eigs.out")
    np.testing.assert_allclose(w, ev[:15], rtol=1e-8)
    assert open("eigs.out").readline().endswith(" \n")
    V = np.loadtxt("vecs.out")
    A = ae.utils.laplacian(12, 11, 1, convention="schurcheb")
    assert V.shape == (132, 15)
    assert np.linalg.norm(A @ V - V * w, axis=0).max() < 1e-5
    rc, out = _run(["schurcheb", "-ab", "1", "0"])
    assert rc == 1 and "Error: Invalid intival." in out
    rc, out = _run(["schurcheb", "-help"])
    assert rc == 0 and "-write_vec" in out


def test_schurcheb_cli_generalized(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    K, M = fem_2d(12, 10)
    scipy.io.mmwrite("K.mtx", K, symmetry="symmetric")
    scipy.io.mmwrite("M.mtx", M, symmetry="symmetric")
    w = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    b = 0.5 * (w[9] + w[10])
    rc, out = _run(["schurcheb", "-gen", "-A", "K.mtx", "-M", "M.mtx", "-ab", "0", str(b),
                    "-neig", "10", "-ndom", "4", "-write_eig", "e"])
    assert rc == 0 and "M mat:                 M.mtx" in out
    np.testing.assert_allclose(np.loadtxt("e.out"), w[:10], rtol=1e-8)


def test_evsl_cli_matfiles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    A = laplacian(15, 14)
    K, M = fem_2d(16, 14)
    os.makedirs("MAT")
    scipy.io.mmwrite("MAT/L.mtx", A)
    scipy.io.mmwrite("MAT/K.mtx", K, symmetry="symmetric")
    scipy.io.mmwrite("MAT/M.mtx", M, symmetry="symmetric")
    with open("matfile", "w") as fh:
        fh.write("1\nMAT/L.mtx lap MM1 1.0, 2.5 2\n")
    with open("matfileG", "w") as fh:
        fh.write("1\nMAT/K.mtx MAT/M.mtx stiff mass MM1  200, 900 2\n")
    assert read_matfile("matfile", False)[0]["a"] == 1.0
    rc, _ = _run(["evsl", "PLanN"])
    assert rc == 0
    w = np.linalg.eigvalsh(A.toarray())
    w = w[(w >= 1.0) & (w <= 2.5)]
    got = np.loadtxt("OUT/EigsOut_PLanN_lap")
    np.testing.assert_allclose(got, w, rtol=1e-10)
    assert open("OUT/EigsOut_PLanN_lap").readline() == "%.15e\n" % got[0]
    assert "Total eigenvalues found = %d" % w.size in open("OUT/MMPLanN_lap").read()
    for meth, name in [("PLanN", "EigsOut_Lan_MMPLanN_(stiff_mass)"),
                       ("RLanR", "EigsOut_KPM_MMRLanR_(stiff_mass)")]:
        rc, _ = _run(["evsl", meth, "-gen", "-matfile", "matfileG", "-bsolve", "poly"])
        assert rc == 0
        wg = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
        wg = wg[(wg >= 200) & (wg <= 900)]
        np.testing.assert_allclose(np.loadtxt(os.path.join("OUT", name)), wg, rtol=1e-10)


@pytest.mark.parametrize("method", ["PLanN", "RLanN"])
def test_evsl_cli_laplacian_driver(tmp_path, monkeypatch, method):
    monkeypatch.chdir(tmp_path)
    rc, out = _run(["evsl", method, "-lap", "-nx", "10", "-ny", "12", "-nz", "8",
                    "-nslices", "2"])
    assert rc == 0 and "found 6, exact 6" in out
    assert os.path.exists(f"OUT/Lap{method}.out")


def test_landos_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc, out = _run(["landos", "-nx", "8", "-ny", "8", "-nz", "8", "-out", "OUT/dos.txt",
                    "-exact_out", "OUT/ex.txt"])
    assert rc == 0
    d, e = np.loadtxt("OUT/dos.txt"), np.loadtxt("OUT/ex.txt")
    assert d.shape == (200, 2) and e.shape == (200, 2)
    est = float(out.split("estimated eig count in interval:")[1].split()[0])
    assert abs(est - 512) < 15
    assert main([]) == 1
