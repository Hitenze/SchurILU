# SPDX-License-Identifier: LGPL-2.1-only
"""Command-line drivers with the options and output files of the original test programs.

``python -m schurilu.eigen schurcheb ...`` takes the options of Schurcheb's
``test_schur.ex`` (single process), prints the eigenvalues in its format and
writes ``-write_eig`` / ``-write_vec`` files in its format.

``python -m schurilu.eigen evsl METHOD ...`` runs one of EVSL's test drivers:
the ``MM*`` drivers (matrices listed in a ``matfile``, ``-gen`` for the
generalized ``GEN/MM*`` drivers) or the ``Lap*`` drivers (``-lap``, a
Laplacian on an ``nx x ny x nz`` grid, checked against its exact
eigenvalues).  Output goes to ``OUT/`` under the same file names.

``python -m schurilu.eigen landos ...`` is EVSL's ``LanDos`` / ``LanDosG``
driver: a Lanczos density of states written as two columns.

Numbers are formatted with the same printf formats as the C/C++ programs, so
outputs can be compared line by line (values agree to the solvers' tolerance,
not bit for bit).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["main", "schurcheb_main", "evsl_main", "landos_main", "read_matfile"]

_DASH = "-" * 54


# -- Schurcheb test_schur.ex ---------------------------------------------------
_SCHUR_USAGE = """\
Read mtx from file:    -gen
Mat A:                 -A          [str]
Mat M:                 -M          [str]
                          If M not set, solve eigenvalue problem A*v = lambda*v.
Laplacian Size:        -n          [int] [int] [int]
                          If -gen not used, solve standard eigenvalue problem using 5-pt/7-pt Laplacian.
Num Doms:              -ndom       [int]
2D MPI cols:           -ncol       [int].
                          Note: ncol should <= nnode.
Orth blocl size:       -nB         [int]
Use chol for orth:        -chol
Num Eigs wanted        -neig       [int]
Num Cheb nodes         -nnode      [int]
                          Note: nnode should >= ncol.
Eig inteval boundary:  -ab         [double] [double]
Kryrov Dimension:      -m          [int]
Max num restarts:      -niter      [int]
Eig tolerance:         -tol_eig    [double]
Local eig tolerance:   -tol_eig2   [double]
Lanczos no full-orth   -lan
print level:           -print_level  [int]
                          0. minimal output.
                          1. show timing results.
                          2. show more timing results (might influence performance).
                          3. also print parallel direct solver info and memory usage.
Solver for B(local):   -local_solver  [int]
                          0. LU.
                          1. MKL pardiso LDL^T. Building with MKL required.
                          (SchurILU: 0 and 1 both exact sparse LU;
                           2 ILU-preconditioned GMRES, see -ilu_droptol, -interior_tol)
Write to file:         -write_eig     [str]
                          write eigenvalues to file [str.out].
Eigenvalues only:      -no_vec
Write to file:         -write_vec     [str]
                          write eigenvectors to file [str.out].
SchurILU only:      -node_vectors  [int]  Ritz vectors per node (default 2*neig, C++: neig)
                       -ilu_droptol   [double]  ILU drop tolerance for -local_solver 2 (1e-2)
                       -interior_tol  [double]  GMRES tolerance for -local_solver 2 (1e-12)
                       -interior_maxiter [int]  FGMRES steps per interior right-hand side (500)
                       -interior_restart [int]  FGMRES steps per restart cycle (50)
                       -seed          [int]
"""


def _parser(prog: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog=prog, add_help=False, allow_abbrev=False,
                                   prefix_chars="-")


def write_vector(path: str, x: np.ndarray) -> None:
    """One value per line, ``"%24.20f \\n"`` (Schurcheb ``vector::WriteToDisk``)."""
    with open(path, "w") as fh:
        for v in np.asarray(x, dtype=np.float64):
            fh.write("%24.20f \n" % v)


def write_matrix_rows(path: str, X: np.ndarray) -> None:
    """One row per line, each value as ``"%24.20f "`` (Schurcheb ``WriteToDisk(V, perm)``)."""
    with open(path, "w") as fh:
        for row in np.asarray(X, dtype=np.float64):
            fh.write("".join("%24.20f " % v for v in row) + "\n")


def schurcheb_main(argv: Optional[Sequence[str]] = None, out=None) -> int:
    """``test_schur.ex`` with one process.  Returns the exit status."""
    import schurilu.eigen as ae

    out = sys.stdout if out is None else out
    p = _parser("schurilu.eigen schurcheb")
    p.add_argument("-help", action="store_true")
    p.add_argument("-gen", action="store_true")
    p.add_argument("-A")
    p.add_argument("-M")
    p.add_argument("-n", type=int, nargs=3)
    p.add_argument("-ndom", type=int)
    p.add_argument("-ncol", type=int, default=1)
    p.add_argument("-nB", type=int)
    p.add_argument("-chol", action="store_true")
    p.add_argument("-neig", type=int, default=10)
    p.add_argument("-nnode", type=int)
    p.add_argument("-ab", type=float, nargs=2, default=[0.0, 1.0])
    p.add_argument("-m", type=int)
    p.add_argument("-niter", type=int, default=100)
    p.add_argument("-tol_eig", type=float, default=1e-8)
    p.add_argument("-tol_eig2", type=float)
    p.add_argument("-lan", action="store_true")
    p.add_argument("-print_level", type=int, default=1)
    p.add_argument("-local_solver", type=int, default=0)
    p.add_argument("-solve_opt", type=int, default=0)
    p.add_argument("-write_eig")
    p.add_argument("-write_vec")
    p.add_argument("-no_vec", action="store_true")
    p.add_argument("-node_vectors", type=int)
    p.add_argument("-ilu_droptol", type=float, default=1e-2)
    p.add_argument("-interior_tol", type=float, default=1e-12)
    p.add_argument("-interior_maxiter", type=int, default=500)
    p.add_argument("-interior_restart", type=int, default=50)
    p.add_argument("-seed", type=int, default=0)
    args, unknown = p.parse_known_args(argv)

    def say(s: str = "") -> None:
        print(s, file=out)

    if args.help:
        out.write(_SCHUR_USAGE)
        return 0
    if unknown:
        say(f"Warning: ignoring unknown arguments {' '.join(unknown)}")
    if args.gen and not args.A:
        say("Error: Please give A matrix.")
        out.write(_SCHUR_USAGE)
        return 1
    a, b = args.ab
    if b <= a:
        say("Error: Invalid intival.")
        return 1
    nprocs = 1
    if args.ncol < 1 or nprocs % args.ncol != 0:
        say("Error: Invalid 2D MPI assignment (np %% ncol != 0).")
        return 1
    n2 = nprocs // args.ncol
    ndom = max(n2, 2) if args.ndom is None else args.ndom
    if ndom < n2 or ndom < 2:
        say("Error: Too few number of subdomains.")
        return 1
    nnode = max(args.ncol, 8) if args.nnode is None else args.nnode
    m = max(2 * args.neig, 300) if args.m is None else args.m
    if nnode < args.ncol:
        say("Error: No enough cheb nodes.")
        return 1

    say(_DASH)
    t0 = time.perf_counter()
    if args.gen:
        say(f"A mat:                 {args.A}")
        if args.M:
            say(f"M mat:                 {args.M}")
    else:
        nx, ny, nz = args.n if args.n else (8, 8, 1)
        say(f"Laplacian size:        {nx} * {ny} * {nz}")
    say(_DASH)
    if args.gen:
        A = ae.utils.mmread(args.A)
        M = ae.utils.mmread(args.M) if args.M else None
    else:
        A = ae.utils.laplacian(nx, ny, nz, convention="schurcheb")
        M = None
    if args.print_level:
        say("Create test problem time: %8.6fs" % (time.perf_counter() - t0))
        say(_DASH)

    want_vec = bool(args.write_vec) or not args.no_vec
    t0 = time.perf_counter()
    res = ae.schurcheb(A, M, a, b, neig=args.neig, ndom=ndom, nnode=nnode, m=m,
                       krylov="arpack" if args.lan else "trlan", maxiter=args.niter,
                       tol=args.tol_eig, orth="cholqr" if args.chol else "mgs",
                       node_vectors=args.node_vectors, eigvecs=want_vec, residuals=True,
                       seed=args.seed,
                       interior_solver="ilu" if args.local_solver == 2 else "lu",
                       interior_tol=args.interior_tol, ilu_droptol=args.ilu_droptol,
                       interior_maxiter=args.interior_maxiter, interior_restart=args.interior_restart,
                       **({} if args.nB is None else dict(orth_block=args.nB)))
    tall = time.perf_counter() - t0
    info = res.info
    if args.print_level:
        say("Schur size: %d" % info["n_interface"])
        times = info.get("times", {})
        say("Total Krylov time: %8.6fs" % times.get("nodes", 0.0))
        say("Orth time: %8.6fs" % times.get("orth", 0.0))
        say("R size: %d" % info["basis_rank"])
        say("Total time: %8.6fs" % tall)
    say("     approx             |   residual 2-norm")
    assert res.residuals is not None
    for lam, r in zip(res.eigenvalues, res.residuals):
        say("%24.20f|%24.20e" % (lam, r))
    k = res.eigenvalues.size
    if k > 1:
        say("Found %d eigenvalues in[%8.6g,%8.6g]" % (k, a, b))
    elif k == 1:
        say("Found %d eigenvalue in[%8.6g,%8.6g]" % (k, a, b))
    else:
        say("Found no eigenvalue in[%8.6g,%8.6g]" % (a, b))
    if args.write_eig:
        write_vector(f"./{args.write_eig}.out", info["ritz_values"])
    if args.write_vec:
        write_matrix_rows(f"./{args.write_vec}.out", info["ritz_vectors"])
    return 0


# -- EVSL test drivers ---------------------------------------------------------
_LAP_DEFAULTS = {        # nx, ny, nz, tol of EVSL's TESTS/*/Lap*.c
    "PLanN": (16, 16, 20, 1e-6), "PLanR": (41, 53, 8, 1e-8), "PSI": (41, 53, 1, 1e-8),
    "RLanN": (41, 53, 1, 1e-6), "RLanR": (41, 53, 8, 1e-8),
}
# Output file names of the generalized drivers (prefix depends on the DOS method).
_GEN_NAMES = {
    "PLanN": ("Lan_MMPLanN_", "EigsOut_Lan_MMPLanN_"),
    "PLanR": ("KPM_MMPLanR_", "EigsOut_KPM_MMPLanR_"),
    "RLanN": ("LAN_MMRLanN_", "EigsOut_Lan_MMRLanN_"),
    "RLanR": ("KPM_MMRLanR_", "EigsOut_KPM_MMRLanR_"),
    "PSI": ("KPM_MMPSI_", "EigsOut_KPM_MMPSI_"),
}


def read_matfile(path: str, generalized: bool) -> List[dict]:
    """Parse an EVSL ``matfile``: a count, then one line per problem.

    Standard: ``path name fmt a b nslices``; generalized:
    ``pathA pathB nameA nameB fmt a b nslices``.  ``fmt`` is ``MM0`` or
    ``MM1`` (index base); a trailing comma after a number is ignored, as
    ``atof`` does.
    """
    with open(path) as fh:
        lines = [ln for ln in fh.read().splitlines()]
    if not lines:
        raise ValueError("error in reading matfile...")
    try:
        count = int(lines[0].split()[0])
    except (ValueError, IndexError):
        raise ValueError("error in reading matfile...") from None
    if count < 1:
        raise ValueError("Invalid count of matrices...")
    probs = []
    base = os.path.dirname(os.path.abspath(path))
    for ln in lines[1:1 + count]:
        t = ln.split()
        need = 8 if generalized else 6
        if len(t) < need:
            raise ValueError("Invalid format in matfile ...")

        def num(s: str) -> float:
            return float(s.rstrip(","))

        def where(f: str) -> str:
            return f if os.path.exists(f) or os.path.isabs(f) else os.path.join(base, f)

        if generalized:
            pa, pb, na, nb, fmt, ca, cb, cn = t[:8]
            prob: Dict[str, Any] = dict(A=where(pa), B=where(pb), nameA=na, nameB=nb, fmt=fmt)
        else:
            pa, na, fmt, ca, cb, cn = t[:6]
            prob = dict(A=where(pa), B=None, nameA=na, nameB=None, fmt=fmt)
        if fmt not in ("MM0", "MM1"):
            raise ValueError(f"{fmt} format not supported (MM0 or MM1)")
        prob.update(a=num(ca), b=num(cb), nslices=int(num(cn)))
        probs.append(prob)
    return probs


def _write_eigs(path: str, lam: np.ndarray) -> None:
    with open(path, "w") as fh:
        for v in lam:
            fh.write("%.15e\n" % v)


def _report(fh, res, a: float, b: float) -> None:
    info = res.info
    fh.write("Step 0: Eigenvalue bounds: [%.15e, %.15e]\n" % (info["lmin"], info["lmax"]))
    fh.write(" --> interval: a  %9.3e  b %9.3e \n" % (a, b))
    fh.write(" estimated eig count in interval: %.15e \n" % info["ecount"])
    fh.write("Step 1b: Slices found: \n")
    s = info["slices"]
    for j in range(len(s) - 1):
        fh.write(" %2d: [%.15e , %.15e]\n" % (j + 1, s[j], s[j + 1]))
    for sr in info["slice_results"]:
        fh.write("======================================================\n")
        fh.write(" subinterval: [% 12.4e , % 12.4e]\n" % tuple(sr.interval))
        fh.write(" filter deg %d, steps %d%s\n" % (sr.filter_degree, sr.matvecs,
                                                    "" if sr.converged else " (not converged)"))
        fh.write("    Computed [%d out of %d estimated]           ||Res||     \n"
                 % (len(sr.eigenvalues), sr.nev_estimate))
        for lam, r in zip(sr.eigenvalues, sr.residuals):
            fh.write("        % .15e                 %.1e\n" % (lam, r))
    fh.write(" --> Total eigenvalues found = %d\n" % res.eigenvalues.size)


def evsl_main(argv: Optional[Sequence[str]] = None, out=None) -> int:
    """EVSL ``MM*``, ``GEN/MM*`` and ``Lap*`` test drivers.  Returns the exit status."""
    import schurilu.eigen as ae
    from schurilu.eigen._evsl.solver import _method_name

    out = sys.stdout if out is None else out
    p = argparse.ArgumentParser(prog="schurilu.eigen evsl", allow_abbrev=False,
                                description="EVSL test drivers (MM*, GEN/MM*, Lap*)")
    p.add_argument("method", help="PLanN, PLanR, PSI, RLanN or RLanR")
    p.add_argument("-matfile", default="matfile", help="EVSL matfile (default ./matfile)")
    p.add_argument("-gen", action="store_true", help="generalized drivers (GEN/MM*)")
    p.add_argument("-lap", action="store_true", help="Laplacian drivers (Lap*)")
    p.add_argument("-nx", type=int)
    p.add_argument("-ny", type=int)
    p.add_argument("-nz", type=int)
    p.add_argument("-a", type=float, default=0.4)
    p.add_argument("-b", type=float, default=0.8)
    p.add_argument("-nslices", type=int, default=4)
    p.add_argument("-outdir", default="OUT")
    p.add_argument("-tol", type=float)
    p.add_argument("-bsolve", choices=("lu", "poly"), default="lu",
                   help="solves with B: sparse LU or polynomial (EVSL GEN default)")
    p.add_argument("-rational", choices=("ls", "power"), default="ls",
                   help="rational filter of RLanN/RLanR: EVSL least-squares (default) or power")
    p.add_argument("-seed", type=int, default=0)
    args = p.parse_args(argv)
    method = _method_name(args.method)
    os.makedirs(args.outdir, exist_ok=True)

    if args.lap:
        dx, dy, dz, tol = _LAP_DEFAULTS[method]
        nx = dx if args.nx is None else args.nx
        ny = dy if args.ny is None else args.ny
        nz = dz if args.nz is None else args.nz
        tol = tol if args.tol is None else args.tol
        a, b = args.a, args.b
        A = ae.utils.laplacian(nx, ny, nz, convention="evsl")
        lmax = 8.0 if nz == 1 else 12.0
        t0 = time.perf_counter()
        res = ae.evsl(A, None, a, b, method, args.nslices, tol=tol, bounds=(0.0, lmax),
                      dos="kpm", dos_deg=300, dos_nvec=60, seed=args.seed,
                      rational=args.rational)
        t = time.perf_counter() - t0
        ex = ae.utils.laplacian_eigenvalues(nx, ny, nz, convention="evsl", interval=(a, b))
        path = os.path.join(args.outdir, f"Lap{method}.out")
        with open(path, "w") as fh:
            fh.write("used nx = %3d ny = %3d nz = %3d" % (nx, ny, nz))
            fh.write(" [a = %f  b = %f],  nslices=%2d \n" % (a, b, args.nslices))
            fh.write("Laplacian: %d x %d x %d, n = %d\n" % (nx, ny, nz, nx * ny * nz))
            _report(fh, res, a, b)
            fh.write("     Computed               Exact           ||Res||\n")
            lam = res.eigenvalues
            for i in range(max(lam.size, ex.size)):
                c = "% .15e" % lam[i] if i < lam.size else " " * 22
                e = "% .15e" % ex[i] if i < ex.size else " " * 22
                r = "%.1e" % res.residuals[i] if i < lam.size and res.residuals is not None else ""
                fh.write(f"  {c}  {e}  {r}\n")
        err = (float(np.max(np.abs(res.eigenvalues - ex)))
               if res.eigenvalues.size == ex.size and ex.size else float("nan"))
        print("Lap%s: %d x %d x %d, [%g, %g]: found %d, exact %d, max error %.2e, %.2f s"
              % (method, nx, ny, nz, a, b, res.eigenvalues.size, ex.size, err, t), file=out)
        return 0 if res.eigenvalues.size == ex.size else 2

    try:
        probs = read_matfile(args.matfile, args.gen)
    except (OSError, ValueError) as exc:
        print(f"Can't use matfile: {exc}", file=out)
        return 1
    status = 0
    for prob in probs:
        base = 0 if prob["fmt"] == "MM0" else 1
        A = ae.utils.mmread(prob["A"], index_base=base)
        B = ae.utils.mmread(prob["B"], index_base=base) if args.gen else None
        a, b, ns = prob["a"], prob["b"], prob["nslices"]
        if args.gen:
            sname, ename = _GEN_NAMES[method]
            stats = os.path.join(args.outdir, sname + prob["nameA"])
            eigs = os.path.join(args.outdir, f"{ename}({prob['nameA']}_{prob['nameB']})")
            print(f"MATRIX A: {prob['nameA']}...", file=out)
            print(f"MATRIX B: {prob['nameB']}...", file=out)
        else:
            stats = os.path.join(args.outdir, f"MM{method}_{prob['nameA']}")
            eigs = os.path.join(args.outdir, f"EigsOut_{method}_{prob['nameA']}")
            print(f"MATRIX: {prob['nameA']}...", file=out)
        t0 = time.perf_counter()
        res = ae.evsl(A, B, a, b, method, ns, tol=args.tol, seed=args.seed,
                      bsolve=args.bsolve, rational=args.rational)
        t = time.perf_counter() - t0
        with open(stats, "w") as fh:
            fh.write("MATRIX: %s...\n" % prob["nameA"] if not args.gen else
                     "MATRIX A: %s...\nMATRIX B: %s...\n" % (prob["nameA"], prob["nameB"]))
            fh.write("Partition the interval of interest [%f,%f] into %d slice (s)\n"
                     % (a, b, ns))
            _report(fh, res, a, b)
            fh.write(" Total time: %.2f s\n" % t)
        _write_eigs(eigs, res.eigenvalues)
        print(" --> Total eigenvalues found = %d (%.2f s)" % (res.eigenvalues.size, t), file=out)
    return status


# -- EVSL LanDos / LanDosG -------------------------------------------------------
def landos_main(argv: Optional[Sequence[str]] = None, out=None) -> int:
    """Lanczos density of states, written as ``" %10.4f  %10.4f"`` lines (EVSL LanDos drivers)."""
    import schurilu.eigen as ae

    out = sys.stdout if out is None else out
    p = argparse.ArgumentParser(prog="schurilu.eigen landos", allow_abbrev=False,
                                description="EVSL LanDos / LanDosG")
    p.add_argument("-A", help="Matrix Market file (default: EVSL Laplacian -nx -ny -nz)")
    p.add_argument("-B", help="Matrix Market file for B (LanDosG)")
    p.add_argument("-nx", type=int, default=20)
    p.add_argument("-ny", type=int, default=20)
    p.add_argument("-nz", type=int, default=20)
    p.add_argument("-a", type=float)
    p.add_argument("-b", type=float)
    p.add_argument("-msteps", type=int, default=40)
    p.add_argument("-nvec", type=int, default=100)
    p.add_argument("-npts", type=int, default=200)
    p.add_argument("-method", choices=("lanczos", "kpm"), default="lanczos")
    p.add_argument("-out", default="OUT/LanDos_Approx_DOS.txt")
    p.add_argument("-exact_out", help="also write the exact DOS (Laplacian or dense eigh)")
    p.add_argument("-seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.A:
        A = ae.utils.mmread(args.A)
        B = ae.utils.mmread(args.B) if args.B else None
    else:
        A = ae.utils.laplacian(args.nx, args.ny, args.nz, convention="evsl")
        B = None
    lo, hi = ae.spectrum_bounds(A, B, seed=args.seed)
    a = lo if args.a is None else args.a
    b = hi if args.b is None else args.b
    d = ae.spectral_density(A, B, method=args.method, interval=(a, b), npts=args.npts,
                            msteps=args.msteps, nvec=args.nvec, bounds=(lo, hi),
                            seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        for x, y in zip(d.x, d.y):
            fh.write(" %10.4f  %10.4f\n" % (x, y))
    print(" estimated eig count in interval: %.15e" % d.count(a, b), file=out)
    if args.exact_out:
        if args.A:
            from scipy.linalg import eigh

            ev = eigh(A.toarray(), None if B is None else B.toarray(), eigvals_only=True)
        else:
            ev = ae.utils.laplacian_eigenvalues(args.nx, args.ny, args.nz, convention="evsl")
        ex = ae.exact_density(ev, (lo, hi), interval=(a, b), npts=args.npts,
                              sigma=d.info.get("sigma"))
        with open(args.exact_out, "w") as fh:
            for x, y in zip(ex.x, ex.y):
                fh.write(" %10.4f  %10.4f\n" % (x, y))
        print(" exact eig count in interval: %d" % np.count_nonzero((ev >= a) & (ev <= b)),
              file=out)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"schurcheb": schurcheb_main, "evsl": evsl_main, "landos": landos_main}
    if not argv or argv[0] not in cmds:
        print("usage: python -m schurilu.eigen {schurcheb|evsl|landos} [options]\n"
              "  schurcheb  Schurcheb test_schur.ex options (-help for the list)\n"
              "  evsl       EVSL test drivers: METHOD [-matfile F] [-gen] | -lap [-nx -ny -nz -a -b -nslices]\n"
              "  landos     EVSL LanDos/LanDosG density of states")
        return 0 if argv[:1] in (["-h"], ["--help"]) else 1
    return cmds[argv[0]](argv[1:])
