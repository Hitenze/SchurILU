"""Opt-in stress run: every kernel at many sizes, both backends.

Each case runs in its own process with a time limit, so a crash, hang or
memory blowup shows up as a failed case instead of stopping the run.

    python benchmarks/stress.py                 # default size ladder
    python benchmarks/stress.py --max-n 1e5     # smaller run
    python benchmarks/stress.py --mtx DIR       # also every .mtx in DIR
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

KERNELS = [
    "ilu0", "iluk1", "ilut", "ilut_df", "iluc", "iluc_itsol", "ilutp",
    "schur", "superlu", "fsai0", "ddpq", "arms", "armsc", "gemslr",
]


def build(spec):
    import numpy as np
    from scipy import sparse
    from schurilu.utils import fd3d, rlap2d
    kind, n = spec["kind"], spec.get("n")
    if kind == "tiny":
        return sparse.csr_matrix(np.diag(np.arange(1.0, n + 1)) + (np.eye(n, k=1) if n > 1 else 0))
    if kind == "lap2d":
        return fd3d(n, n)
    if kind == "lap3d":
        return fd3d(n, n, n)
    if kind == "helmholtz2d":
        return fd3d(n, n, shift=-(1.0 + 0.05j) * 8 / n, dtype=np.complex128)
    if kind == "rlap2d":
        return rlap2d(n, n, 1e-3, np.pi / 6)
    if kind == "mtx":
        from scipy.io import mmread
        A = sparse.csr_matrix(mmread(spec["path"]))
        return A if A.dtype.kind in "fc" else A.astype(np.float64)
    raise ValueError(kind)


def run_case(spec, kernel, backend_name):
    import warnings
    import numpy as np
    import schurilu as s
    warnings.simplefilter("ignore")
    A = build(spec)
    n = A.shape[0]
    t0 = time.perf_counter()
    with s.use_backend(backend_name):
        if kernel == "ilu0":
            M = s.ilu0(A)
        elif kernel == "iluk1":
            M = s.iluk(A, lfil=1)
        elif kernel == "ilut":
            M = s.ilut(A, droptol=1e-2, lfil=20, drop_fill=False)
        elif kernel == "ilut_df":
            M = s.ilut(A, droptol=1e-2, lfil=20, drop_fill=True)
        elif kernel == "iluc":
            M = s.iluc(A, droptol=1e-2, lfil=20, drop="matlab")
        elif kernel == "iluc_itsol":
            M = s.iluc(A, droptol=1e-2, lfil=20, drop="itsol")
        elif kernel == "superlu":
            M = s.superlu(A, droptol=1e-4)
        elif kernel == "fsai0":
            M = s.fsai0(A, repair=True)
        elif kernel == "ddpq":
            M = None
            s.ddpq(A, tol=0.1)
        elif kernel == "arms":
            M = s.arms(A)
        elif kernel == "armsc":
            M = s.arms(A, variant="armsc", nlev=4, tol_ind=0.2, droptol=1e-2, lfil=20)
        elif kernel == "schur":
            M = s.ilut(A, nB=n // 2, lfil=20)
            if n:
                M = M.with_schur_solver(s.ilut(M.S, lfil=20))
        elif kernel == "ilutp":
            M = s.ilutp(A)
        elif kernel == "gemslr":
            M = s.GeMSLR(A, nlev=2, k=4, rank_k=5) if n >= 64 else None
    setup = time.perf_counter() - t0
    its, solve = None, 0.0
    info, residual = None, None
    if M is not None and n > 0:
        b = np.ones(n, dtype=np.result_type(A.dtype, np.float64))
        count = [0]
        t0 = time.perf_counter()
        try:
            solver = s.fgmrez if np.iscomplexobj(b) else s.fgmres
            with s.use_backend(backend_name):
                x, info = solver(A, b, M=M, tol=1e-8, maxiter=200, restart=50,
                                 callback=lambda r: count.__setitem__(0, count[0] + 1))
            residual = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
            if info == 0 and not residual <= 1e-8:
                raise AssertionError(f"false convergence: relative residual {residual}")
            its = count[0]
        except ValueError as e:
            its = f"error: {e}"
        solve = time.perf_counter() - t0
    peak = 0.
    if os.name == "posix":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return dict(n=n, nnz=int(A.nnz), setup=setup, solve=solve, its=its, peak_mib=peak,
                info=info, relative_residual=residual, last_solver=getattr(M, "last_solver", None))


def _size(spec):
    if spec["kind"] == "mtx":
        from scipy.io import mminfo
        return mminfo(spec["path"])[0]
    return spec["n"] ** _dim(spec)


def _dim(spec):
    return {"lap3d": 3, "tiny": 1, "mtx": 0}.get(spec["kind"], 2)


def ladder(max_n):
    specs = [dict(kind="tiny", n=k) for k in (0, 1, 2)]
    for kind, sizes, dim in (("lap2d", (10, 100, 316, 1000), 2), ("lap3d", (10, 22, 46, 100), 3),
                             ("helmholtz2d", (10, 100, 316, 707), 2), ("rlap2d", (10, 100, 316, 1000), 2)):
        specs += [dict(kind=kind, n=m) for m in sizes if m ** dim <= max_n]
    return specs


def _limit(gib):
    if not gib or not hasattr(os, "fork"):
        return None
    import resource

    def f():
        lim = int(gib * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-n", type=float, default=1.1e6)
    p.add_argument("--python-max-n", type=float, default=1.1e5, help="largest n for the Python backend")
    p.add_argument("--slow-max-n", type=float, default=1.1e5,
                   help="largest n for gemslr, fsai0, ilutp and ITSOL ARMS")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--mem-gib", type=float, default=12, help="address-space limit per case")
    p.add_argument("--mtx", default=None)
    p.add_argument("--kernels", default=",".join(KERNELS))
    p.add_argument("--out", default="stress.jsonl")
    p.add_argument("--case", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.case:
        spec, kernel, b = json.loads(a.case)
        print(json.dumps(run_case(spec, kernel, b)))
        return
    import schurilu
    backends = ["cpp", "python"] if schurilu.backend.compiled_available() else ["python"]
    specs = ladder(a.max_n)
    if a.mtx:
        specs += [dict(kind="mtx", path=f, name=os.path.basename(f))
                  for f in sorted(glob.glob(os.path.join(a.mtx, "*.mtx")), key=os.path.getsize)]
    with open(a.out, "a") as out:
        for spec in specs:
            label = spec.get("name") or f"{spec['kind']}({spec['n']})"
            for kernel in a.kernels.split(","):
                if kernel in ("gemslr", "fsai0", "ilutp", "arms") and _size(spec) > a.slow_max_n:
                    continue
                for b in backends:
                    t0 = time.perf_counter()
                    try:
                        proc = subprocess.run([sys.executable, __file__, "--case", json.dumps([spec, kernel, b])],
                                              capture_output=True, text=True, timeout=a.timeout,
                                              preexec_fn=_limit(a.mem_gib))
                        if proc.returncode == 0:
                            rec = json.loads(proc.stdout.strip().splitlines()[-1])
                        else:
                            tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
                            rec = dict(status="error" if proc.returncode > 0 else f"signal {-proc.returncode}",
                                       message=tail[:200])
                    except subprocess.TimeoutExpired:
                        rec = dict(status="timeout")
                    rec.update(case=label, kernel=kernel, backend=b, wall=time.perf_counter() - t0)
                    rec.setdefault("status", "ok")
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    print(f"{label:22s} {kernel:11s} {b:6s} {rec['status']:8s} "
                          f"setup {rec.get('setup', 0):8.3f}s its {str(rec.get('its')):>5s} "
                          f"peak {rec.get('peak_mib', 0):7.0f} MiB {rec.get('message', '')}", flush=True)
                    if b == "cpp" and (_size(spec) > a.python_max_n or rec["status"] == "timeout"):
                        break  # skip the Python backend: too large, or C++ already timed out


if __name__ == "__main__":
    main()
