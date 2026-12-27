"""Fair timing of sparse solvers on one matrix. Copy this file and edit cases().

    python bench.py --matrix path/to/matrix.mtx --seed 100 --out tune.json
    python bench.py --matrix path/to/matrix.mtx --only "scipy cg" "schurilu pcg + ilu0" --out final.json

The first line tunes on one right-hand side, the second times the winners on another.

Every method gets the same matrix, right-hand sides, starting guess, thread budget and
target for ||b - A x|| / ||b||, which is recomputed here for every run. Each method is
first tried in a process of its own, so one that hangs or runs out of memory fails alone.
Then the methods run one at a time in a new random order each round. The fastest and the
slowest run of each are dropped, and the JSON file keeps them all.
"""
import argparse
import datetime
import gc
import importlib.metadata as metadata
import inspect
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
import warnings


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--matrix", required=True,
                   help="Matrix Market file, or poisson:N, convdiff:N, anisotropic:N")
    p.add_argument("--rhs", type=int, default=1, help="number of right-hand sides (default 1)")
    p.add_argument("--rhs-from", choices=["random", "solution"], default="random",
                   help="random: b is random. solution: b = A x with a random x")
    p.add_argument("--threads", type=int, default=1, help="CPU threads for every method")
    p.add_argument("--blas-threads", type=int, default=1,
                   help="OpenBLAS threads for NumPy and SciPy (default 1, often the fastest).\n"
                        "With --threads N, also try N and keep the faster result of each method")
    p.add_argument("--target", type=float, default=1e-8, help="true relative residual to reach")
    p.add_argument("--maxiter", type=int, default=20000, help="iteration limit for every method")
    p.add_argument("--time-limit", type=float, default=60,
                   help="seconds for the first try of a method (default 60)")
    p.add_argument("--repeats", type=int, default=7, help="timed runs per method, at least 5")
    p.add_argument("--seed", type=int, default=0,
                   help="seed of the timed right-hand side (default 0). Tune with another one")
    p.add_argument("--checks", type=int, default=2,
                   help="more right-hand sides, seeds seed+1 and so on, solved once without timing")
    p.add_argument("--only", nargs="+", help="run only the cases with these names")
    p.add_argument("--out", required=True, help="JSON file for the settings and every single run")
    p.add_argument("--try-one", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.repeats < 5:
        p.error("--repeats must be at least 5: the fastest and the slowest run are dropped")
    if min(args.rhs, args.threads, args.blas_threads, args.maxiter) < 1:
        p.error("counts must be positive")
    return args


ARGS = arguments()
# The BLAS libraries read these once, so they are set before NumPy is imported.
THREAD_VARIABLES = {"OMP_NUM_THREADS": ARGS.threads, "MKL_NUM_THREADS": ARGS.threads,
                    "VECLIB_MAXIMUM_THREADS": ARGS.threads,
                    "OPENBLAS_NUM_THREADS": ARGS.blas_threads}
os.environ.update({name: str(count) for name, count in THREAD_VARIABLES.items()})

import numpy as np  # noqa: E402
import scipy.io  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

import schurilu as si  # noqa: E402
from schurilu.utils import fd3d, rlap2d  # noqa: E402

try:
    import torch
    import schurilu.parallel as sip
    torch.set_num_threads(ARGS.threads)
except ImportError:
    torch = sip = None

RTOL = "rtol" if "rtol" in inspect.signature(spla.cg).parameters else "tol"


# ---- Methods: edit this part ----------------------------------------------------------

def scipy_krylov(solver, **options):
    """A SciPy solver, one right-hand side after another."""
    def solve(A, M, B, X0, tol, maxiter, count):
        X, failed = np.empty_like(B), 0
        for j in range(B.shape[1]):
            extra = dict(options)
            if solver is spla.gmres:
                # maxiter counts restart cycles here, and the callback every iteration.
                extra.update(maxiter=-(-maxiter // options["restart"]))
                if count:
                    extra.update(callback=count, callback_type="pr_norm")
            else:
                extra.update(maxiter=maxiter, callback=count)
            X[:, j], info = solver(A, B[:, j], x0=X0[:, j], M=M, atol=0, **{RTOL: tol}, **extra)
            failed += info != 0
        return X, failed
    return solve


def schurilu_krylov(solver, **options):
    """A SchurILU solver, all right-hand sides in one call."""
    def solve(A, M, B, X0, tol, maxiter, count):
        X, info = solver(A, B, x0=X0, M=M, tol=tol, maxiter=maxiter, callback=count, **options)
        return X.reshape(B.shape), np.count_nonzero(info)
    return solve


def direct(A, M, B, X0, tol, maxiter, count):
    return M.solve(B), 0


def reordered(A, factor, solve, order="rcm"):
    """The case for A[p][:, p]. Computing p counts as setup."""
    def setup():
        p = si.reorder(A, order)
        PA = si.permute(A, p)
        return p, PA, factor(PA)

    def solve_reordered(A, M, B, X0, tol, maxiter, count):
        p, PA, M = M
        Y, failed = solve(PA, M, B[p], X0[p], tol, maxiter, count)
        X = np.empty_like(Y)
        X[p] = Y
        return X, failed
    return setup, solve_reordered


def on_threads(A, solve):
    """The case with products on several threads and no preconditioner."""
    return lambda: sip.SpMV(A), lambda A, product, *args: solve(product, None, *args)


def operator(M):
    """A SuperLU factorization as a preconditioner for SciPy."""
    found = spla.LinearOperator(M.shape, M.solve, dtype=np.float64)
    found.factor = M
    return found


def cases(A, symmetric):
    """name -> (setup, solve). setup() returns the preconditioner, solve() uses it.

    This is a start. Add the grids of the "Tune" section of SKILL.md for every library.
    """
    Acsc = A.tocsc()  # the format SuperLU wants, so that no method pays for a conversion
    symmetric_mode = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0 if symmetric else 0.1,
                          options=dict(SymmetricMode=True))
    bicgstab = scipy_krylov(spla.bicgstab)
    gmres = scipy_krylov(spla.gmres, restart=30)

    def spilu():
        return operator(spla.spilu(Acsc, drop_tol=1e-2, fill_factor=5, **symmetric_mode))

    found = {"scipy splu": (lambda: spla.splu(Acsc), direct),
             "scipy splu, symmetric mode": (lambda: spla.splu(Acsc, **symmetric_mode), direct)}
    if symmetric:  # with a positive diagonal, but perhaps not positive definite
        cg, pcg = scipy_krylov(spla.cg), schurilu_krylov(si.pcg)
        found.update({
            "scipy cg": (lambda: None, cg),
            "scipy cg + Jacobi": (lambda: sp.diags(1 / A.diagonal()), cg),
            "scipy bicgstab + spilu": (spilu, bicgstab),  # spilu is not symmetric, so not CG
            "schurilu pcg + ilu0": (lambda: si.ilu0(A), pcg),
            "schurilu pcg + iluk(1)": (lambda: si.iluk(A, lfil=1), pcg),
            "schurilu pcg + iluk(1), rcm": reordered(A, lambda R: si.iluk(R, lfil=1), pcg),
            "schurilu pcg + fsai0": (lambda: si.fsai0(A), pcg),
        })
        if sip and ARGS.threads > 1:
            found["parallel pcg"] = on_threads(A, pcg)
            found["parallel pcg + ilu0"] = (lambda: sip.ilu0(A), pcg)
    else:
        fgmres = schurilu_krylov(si.fgmres, restart=30)
        diagonal = np.where(A.diagonal() == 0, 1, A.diagonal())
        found.update({
            "scipy gmres": (lambda: None, gmres),
            "scipy gmres + Jacobi": (lambda: sp.diags(1 / diagonal), gmres),
            "scipy gmres + spilu": (spilu, gmres),
            "scipy bicgstab": (lambda: None, bicgstab),
            "scipy bicgstab + Jacobi": (lambda: sp.diags(1 / diagonal), bicgstab),
            "scipy bicgstab + spilu": (spilu, bicgstab),
            "schurilu fgmres + ilu0": (lambda: si.ilu0(A), fgmres),
            "schurilu fgmres + iluk(1)": (lambda: si.iluk(A, lfil=1), fgmres),
            "schurilu fgmres + ilut": (lambda: si.ilut(A, droptol=1e-2, lfil=10), fgmres),
            "schurilu fgmres + ilut, rcm": reordered(
                A, lambda R: si.ilut(R, droptol=1e-2, lfil=10), fgmres),
        })
        if sip and ARGS.threads > 1:
            found["parallel fgmres"] = on_threads(A, fgmres)
            found["parallel fgmres + ilut"] = (lambda: sip.ilut(A, droptol=1e-2, lfil=10), fgmres)
    return found


# ---- Measurement: leave this part alone -----------------------------------------------

def load(spec):
    kind, _, size = spec.partition(":")
    if kind in ("poisson", "convdiff", "anisotropic") and size.isdigit():
        n = int(size)
        if kind == "anisotropic":
            A = rlap2d(n, n, 0.01, np.pi / 6)
        else:
            A = fd3d(n, n, n)
            if kind == "convdiff":  # upwind convection along (1, 0.7, 0.4)
                D, I = sp.diags([np.ones(n), -np.ones(n - 1)], [0, -1]), sp.identity(n)
                A = (A + sp.kron(sp.kron(D, I), I) + 0.7 * sp.kron(sp.kron(I, D), I)
                     + 0.4 * sp.kron(sp.kron(I, I), D))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            A = scipy.io.mmread(spec)
    A = sp.csr_matrix(A)
    if A.dtype.kind == "c":
        sys.exit("This script is written for real matrices")
    A = A.astype(np.float64)
    A.sum_duplicates()
    A.sort_indices()
    return A


def problem(A, seed):
    """Random right-hand sides and a random start scaled so that ||A x0|| = ||b||."""
    rng = np.random.default_rng(seed)
    shape = (A.shape[0], ARGS.rhs)
    B = rng.standard_normal(shape)
    if ARGS.rhs_from == "solution":
        B = A @ B
    X0 = rng.standard_normal(shape)
    X0 *= np.linalg.norm(B, axis=0) / np.linalg.norm(A @ X0, axis=0)
    return B, X0


def residual(A, X, B):
    """Largest true relative residual over the columns; NaN counts as infinite."""
    with np.errstate(all="ignore"):
        r = np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)
    return float(np.max(np.where(np.isfinite(r), r, np.inf)))


def sync():
    """Wait for the GPU if a case uses one; CUDA calls return before the work is done."""
    loaded = sys.modules
    if "torch" in loaded and loaded["torch"].cuda.is_initialized():
        loaded["torch"].cuda.synchronize()
    if "cupy" in loaded:
        loaded["cupy"].cuda.Device().synchronize()


def fill(M, A):
    """Entries stored by the preconditioner per entry of A, None if unknown."""
    M = M[2] if isinstance(M, tuple) else M
    M = getattr(M, "factor", M)
    if M is None or (sip and isinstance(M, sip.SpMV)):
        return 0.0
    try:
        return si.factor_nnz(M) / A.nnz
    except Exception:
        nnz = getattr(M, "nnz", None)
        return None if nnz is None else nnz / A.nnz


def calibrate(A, B, X0, setup, solve):
    """Untimed. Find a tolerance with which the TRUE residual meets the target."""
    tol = ARGS.target
    for _ in range(8):
        M = setup()
        steps = []
        X, failed = solve(A, M, B, X0, tol, ARGS.maxiter, lambda *_: steps.append(0))
        r = residual(A, X, B)
        result = {"tol": tol, "iterations": len(steps), "residual": r, "fill": fill(M, A)}
        if r <= ARGS.target:
            return result
        if failed:
            break
        tol *= max(0.1, min(0.5, 0.5 * ARGS.target / r))
    return {**result, "error": f"stopped at a true residual of {r:.1e}"}


def first_try(name):
    """Run calibrate() for one method in a new process and stop it after the time limit."""
    command = [sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--try-one", name]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=ARGS.time_limit)
        return json.loads(done.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"error": f"over {ARGS.time_limit:g} s"}
    except (IndexError, ValueError):
        reason = (done.stderr.strip().splitlines() or ["no message"])[-1]
        return {"error": f"stopped with exit code {done.returncode}: {reason}"}


def timed(A, B, X0, setup, solve, tol):
    gc.collect()
    time.sleep(0.2)  # idle threads of the previous method spin for a moment
    gc.disable()
    try:
        sync()
        start = time.perf_counter()
        M = setup()
        sync()
        middle = time.perf_counter()
        X, _ = solve(A, M, B, X0, tol, ARGS.maxiter, None)
        sync()
        end = time.perf_counter()
    finally:
        gc.enable()
    return {"setup": middle - start, "solve": end - middle, "total": end - start,
            "residual": residual(A, X, B)}


def summary(runs):
    """Mean of the runs left after dropping the fastest and the slowest total."""
    kept = sorted(runs, key=lambda run: run["total"])[1:-1]
    result = {part: statistics.mean(run[part] for run in kept) for part in ("setup", "solve", "total")}
    result["median"] = statistics.median(run["total"] for run in runs)
    result["spread"] = (kept[-1]["total"] - kept[0]["total"]) / result["median"]
    result["residual"] = max(run["residual"] for run in runs)
    return result


def busy_cores():
    """CPU cores that other programs keep busy now, None where this is not known."""
    try:
        def times():
            values = [int(v) for v in open("/proc/stat").readline().split()[1:9]]
            return sum(values), values[3] + values[4]
        (total, idle), _, (total1, idle1) = times(), time.sleep(1), times()
        return round(os.cpu_count() * (1 - (idle1 - idle) / (total1 - total)), 2)
    except (OSError, ValueError, ZeroDivisionError):
        return None


def environment():
    cpu = platform.processor()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
        elif sys.platform.startswith("linux"):
            cpu = next(line.split(":")[1] for line in open("/proc/cpuinfo") if "model name" in line)
    except (OSError, StopIteration, subprocess.SubprocessError):
        pass
    versions = {}
    for package in ("schurilu", "numpy", "scipy", "torch", "cupy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    record = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "command": sys.argv, "system": platform.platform(), "cpu": cpu.strip(),
              "logical_cpus": os.cpu_count(), "python": platform.python_version(),
              "versions": versions, "schurilu_backend": si.get_backend(),
              "threads": {name: os.environ[name] for name in THREAD_VARIABLES}}
    if torch:
        record["threads"]["torch"] = torch.get_num_threads()
        if torch.cuda.is_initialized():
            record["gpu"] = torch.cuda.get_device_name()
    record["busy_cores_before"] = busy_cores()
    return record


def main():
    A = load(ARGS.matrix)
    symmetric = abs(A - A.T).max() <= 1e-12 * abs(A).max() and A.diagonal().min() > 0
    methods = cases(A, symmetric)
    if ARGS.try_one:
        try:
            result = calibrate(A, *problem(A, ARGS.seed), *methods[ARGS.try_one])
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print("\n" + json.dumps(result))
        return
    if ARGS.only:
        methods = {name: methods[name] for name in ARGS.only}

    # Holding a local port makes a second benchmark on this machine stop at once.
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 47653))
    except OSError:
        sys.exit("Another benchmark is running. Run one at a time: they compete for memory and cores.")
    env = environment()
    if (env["busy_cores_before"] or 0) > 0.3:
        print(f"WARNING: other programs keep {env['busy_cores_before']} cores busy. Stop them and "
              "start again, or the times mean little.", file=sys.stderr)

    B, X0 = problem(A, ARGS.seed)
    report = {"environment": env, "settings": vars(ARGS), "n": A.shape[0], "nnz": int(A.nnz),
              "symmetric": bool(symmetric), "start_residual": residual(A, X0, B), "methods": {}}
    print(f"{ARGS.matrix}: n={A.shape[0]} nnz={A.nnz} rhs={ARGS.rhs} threads={ARGS.threads} "
          f"blas_threads={ARGS.blas_threads} "
          f"target={ARGS.target:g}")

    def save():
        with open(ARGS.out, "w") as file:
            json.dump(report, file, indent=1)

    running = {}
    for number, (name, method) in enumerate(methods.items(), 1):
        print(f"first try {number}/{len(methods)}: {name}", file=sys.stderr, flush=True)
        entry = report["methods"][name] = {**first_try(name), "runs": []}
        if "error" not in entry:
            running[name] = method
    for name, method in running.items():  # warm up
        timed(A, B, X0, *method, report["methods"][name]["tol"])

    order = random.Random(0)
    for number in range(1, ARGS.repeats + 1):
        print(f"round {number}/{ARGS.repeats}", file=sys.stderr, flush=True)
        names = list(running)
        order.shuffle(names)
        for name in names:
            entry = report["methods"][name]
            entry["runs"].append(timed(A, B, X0, *running[name], entry["tol"]))
        save()

    for name, (setup, solve) in running.items():  # does it work for other right-hand sides?
        entry = report["methods"][name]
        entry.update(summary(entry["runs"]))
        entry["checks"] = []
        for seed in range(ARGS.seed + 1, ARGS.seed + 1 + ARGS.checks):
            other_b, other_x0 = problem(A, seed)
            steps, limit = [], min(ARGS.maxiter, 10 * entry["iterations"] + 100)
            X, _ = solve(A, setup(), other_b, other_x0, entry["tol"], limit,
                         lambda *_: steps.append(0))
            entry["checks"].append({"seed": seed, "iterations": len(steps),
                                    "residual": residual(A, X, other_b)})

    save()
    show(report)


def show(report):
    """Print a Markdown table, the fastest method first, and what needs attention."""
    methods = report["methods"]
    done = sorted((name for name in methods if "total" in methods[name]),
                  key=lambda name: methods[name]["total"])
    width = max(map(len, methods))
    print(f"\n| {'method':{width}} | setup s | solve s | total s |  median | spread | iters "
          f"| residual | fill |\n|{'-' * (width + 2)}|{'--------:|' * 3}{'--------:|'}"
          "-------:|------:|---------:|-----:|")
    notes = [f"{name} failed: {e['error']}" for name, e in methods.items() if "error" in e]
    for name in done:
        e = methods[name]
        iterations = str(e["iterations"] or "-")
        size = "?" if e["fill"] is None else f"{e['fill']:.1f}"
        print(f"| {name:{width}} | {e['setup']:7.4f} | {e['solve']:7.4f} | {e['total']:7.4f} "
              f"| {e['median']:7.4f} | {e['spread']:6.0%} | {iterations:>5} | {e['residual']:8.1e} "
              f"| {size:>4} |")
        if e["spread"] > 0.2:
            notes.append(f"{name}: runs differ by {e['spread']:.0%}. Find the cause (rule 16).")
        notes += [f"{name}: seed {check['seed']} only reached {check['residual']:.1e}"
                  for check in e["checks"] if check["residual"] > ARGS.target]
    if ARGS.rhs > 1:
        notes.append("SciPy iterations are added up over the right-hand sides.")
    print(f"\n{ARGS.repeats} runs each, fastest and slowest dropped, mean of the rest. "
          f"All runs are in {ARGS.out}.")
    for note in notes:
        print(f"- {note}")


if __name__ == "__main__":
    main()
